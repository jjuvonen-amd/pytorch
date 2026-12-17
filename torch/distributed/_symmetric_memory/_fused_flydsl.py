# mypy: allow-untyped-defs
"""FlyDSL kernels for symm_mem::fused_all_gather_matmul and fused_matmul_reduce_scatter on ROCm gfx950 (AsyncTP).

Opt-in: the ops' wrappers (__init__.py) call all_gather_matmul / matmul_reduce_scatter only with
TORCH_SYMM_MEM_ENABLE_FLYDSL_ASYNC_TP set, and only for calls ag_supported() / rs_supported() admit (bf16, the
gather / scatter dim first in memory, "sum", the kernels' tile multiples, TP 2/4/8); anything else takes the
wrapper's next branch. This module imports only torch: FlyDSL, triton and the kernels (_fused_flydsl_kernels.py,
built on torch's vendored FlyDSL GEMM) are imported on the first admitted call.

Every rank of a group must make the same call (shapes, A and B layouts, env vars, the FlyDSL and triton installs): the
route and the state are chosen from each rank's own arguments and environment. Ranks that differ do not compute a wrong
result: they fail with an error from check_group_agrees() (a store timeout, or different states) or at the barrier's
timeout.

All-gather + matmul (_AGState): one state per (K, N, TP, B layout, rows per rank, group, device, tile), running one
kernel (agmm_gfx950): the first KC blocks
(rounded up to a multiple of 8) only pull the peers' shards into the gathered A chunk by chunk and then exit; every
other block computes one tile, peer tiles waiting on their chunk flag. One call, all on the current stream: stage the
shard into half ((epoch + 1) & 1) of the symmetric buffer and into this rank's rows of the gathered A, flush (one L2
write-back per XCD, which the peers' reads of the staged half need), the symmetric-memory barrier (every rank's
staging is in, and every peer is done reading this half from two calls ago), bump the device epoch, the fused kernel.

A state is built at its first call: a collective rendezvous and a FlyDSL compile (which also runs the kernel once, with
no copy blocks and the flags far past any target), so it must not be under CUDA graph capture (later calls may be: all
state lives on the device). The ranks agree again once the state is built (check_group_agrees), so a rank whose build
failed makes its peers raise rather than wait in the barrier. The gathered A is written on every call, return_A or not.
A chunk flag still missing after wait_ms() fails the launch with a [FATAL] line instead of hanging; the barrier is
bounded by the group's store timeout (barrier_ms()). Both traps act alike on ROCm: with core dumps off torch raises at
the next sync, with them on the HIP runtime aborts the process. A state takes no lock: every call on it must come from
one thread at a time and in the same order on every rank, as the stock path's shared per-group workspace requires.

Matmul + reduce-scatter (_RSState): one state per (K, N, TP, B layout, rows, group, device), running one kernel
(rsmm_gfx950): the first R blocks (rounded up to a multiple of 8) only reduce; every other block computes one tile
of this rank's partial into its symmetric staging buffer in reduce-scatter order and signals the chunk's owner. The
order is 2D: G row groups x C column slabs make G * C steps, a step covering one row group and one column slab of EVERY
chunk (every owner's link is busy from the first step, and a step's rows of A stay in the Infinity Cache for the slabs
that share them); the owner's reducers sum a step's block of every source's staging once that step's tiles from every
source are in. One call, all on the current stream: the symmetric-memory barrier (every peer is done reading this
rank's staging from the previous call), bump the device epoch, the kernel. The staging buffer is M x N bf16 per
state. Its first call compiles and runs the kernel once with no reducers and every counter add into local scratch;
the rest is as for the all-gather: the ranks agree again once the state is built, a step counter still short after
wait_ms() fails the launch, and the barrier is bounded by the group's store timeout (barrier_ms()).

fp8 (fused_all_gather_scaled_matmul / fused_scaled_matmul_reduce_scatter, admitted by ag_scaled_supported() /
rs_scaled_supported()): float8_e4m3fn A and B with row-wise or tensor-wise scales (no swizzle, no bias, bf16 output).
The same kernels on fp8 operands (see _fused_flydsl_kernels.py), with A's scales as one fp32 per row of A and B's as
one per column; a tensor-wise scale is broadcast to that vector. The all-gather gathers A's row scales with A (a rank's
tensor-wise scale may differ from its peers'), so states are per dtype; tiles are 128 deep, K % 128 as for bf16.

Tiles: both kernels run the 256x256 tile, except a narrow all-gather at small M (see TILE_ENV and _ag_tile), which runs
128x256: a different state (the tile is in its key) with the same kernel body and the same per-element accumulation over
K; the tile order is recomputed for the tile grid.
"""

from __future__ import annotations

import collections
import functools
import os

import torch
import torch.distributed.distributed_c10d as c10d


WORLDS = (2, 4, 8)
# Above this N per rank the stock path is faster (its copy hides behind its own matmul).
AG_MAX_N = 20480
TIMEOUT_ENV = "TORCH_SYMM_MEM_FLYDSL_TIMEOUT_MS"
CHUNK_ROWS = 256  # rows per flagged chunk of the gathered A: one tile row of 256x256, two of 128x256
SLOT = 32  # int32 stride between flags, so each flag has its own 128-byte line
STAGE_BLOCK = 4096
# Workgroups go round-robin over the XCDs (8 per XCD on gfx950), so every XCD's L2 gets a flush; a CU mask that left
# an XCD out would leave its staged lines unflushed.
FLUSH_PROGRAMS = 64
# (K, N / TP, TP) -> copy blocks where the best measured at M 65536 (Llama 3.1 8B / 70B) is not KC_DEFAULT.
KC = {
    (8192, 2560, 4): 15,
    (8192, 2048, 4): 15,
    (8192, 14336, 2): 6,
    (4096, 14336, 2): 6,
}
KC_DEFAULT = {8: 28, 4: 12, 2: 8}
# _rs_meta admits exactly M (the scatter dim) % (8 * RS_UNIT_ROWS) == 0: M of 2048 / 4096 / 8192 at TP 8 / 4 / 2, so a
# chunk (M / TP) is a multiple of 256 / 1024 / 4096 rows (the shapes the kernel is validated on).
RS_UNIT_ROWS = {8: 256, 4: 512, 2: 1024}
# The reduce-scatter's step grid: RS_G row groups x RS_C column slabs (RS_C_WIDE for an N of RS_WIDE_N or more), fitted
# down to divisors of the call's tile rows / columns that make every step a multiple of 8 tiles. Measured at TP 8, M 65536.
RS_G = 8
RS_C = 4
RS_C_WIDE = 16
RS_WIDE_N = 16384
# (K, N, TP) -> reducer blocks, measured per shape at M 65536 (Llama 3.1), where the best is not R_DEFAULT. At TP 8,
# calls whose GEMM is at least as long as their reduction (down / gate-up, K large for their N) want few reducers, as
# every reducer is a CU the GEMM does not have; o / qkv (K small) are bound by the reduction and take R_DEFAULT. TP 4
# and 2 do not follow it: their 70B o and qkv-dgrad entries and (14336, 8192, 4) are 16, above R_DEFAULT's 12 / 8.
R = {
    (3584, 8192, 8): 16,
    (7168, 8192, 8): 16,
    (6656, 16384, 8): 16,
    (13312, 16384, 8): 16,
    (3584, 4096, 8): 16,
    (2048, 8192, 4): 16,
    (7168, 8192, 4): 8,
    (2560, 8192, 4): 16,
    (14336, 8192, 4): 16,
    (4096, 8192, 2): 16,
    (5120, 8192, 2): 16,
}
R_DEFAULT = {8: 28, 4: 12, 2: 8}

# Tile (block_m x block_n) of the all-gather kernel's GEMM (512 threads at both). At small M a narrow-N all-gather is transfer
# bound, and the 256 rows of the last arriving chunk are a whole 256x256 tile's time of exposed tail: the half-height tile
# halves it (measured at TP 8, M 8192 / 16384, N <= 1792: 3-10% faster, and at TP 4, M 8192, N up to 3584 per rank:
# 3.5-5.8% faster; at a wider N it is GEMM bound, and forcing 128x256 (TILE_ENV) is 2-46% slower: TP 8, M 8192 / 16384).
# The reduce-scatter gains nothing from it, so it always runs the default tile.
# TORCH_SYMM_MEM_FLYDSL_TILE: "auto" (default), or one of TILES to force it for the all-gather. Read on every call; the
# tile is part of the state's key.
TILE_ENV = "TORCH_SYMM_MEM_FLYDSL_TILE"
TILES = ("256x256", "128x256")  # the first is the default
# "auto" takes AUTO_TILE for an all-gather of at most AUTO_MAX_LM rows per rank and a global N (N per rank x TP) of at most
# AUTO_MAX_N.
AUTO_TILE = "128x256"
AUTO_MAX_LM = 2048
AUTO_MAX_N = 14336
_AGREE = f"TORCH_SYMM_MEM_ENABLE_FLYDSL_ASYNC_TP, {TILE_ENV}, TORCH_DISABLE_NATIVE_JIT, the FlyDSL and triton installs"

_states: dict = {}
_states_built: collections.Counter = collections.Counter()


@functools.cache
def _available(device_index: int) -> bool:
    from torch._native import flydsl_utils as fu
    from torch.utils._triton import has_triton

    return (
        fu.runtime_available()
        and fu._version_is_ok()
        and has_triton()
        and fu._is_supported_arch(device_index, ("gfx950",))
    )


def _flat(t, dim):
    """t with `dim` moved first, as a 2D [rows, last dim] view; None for the last dim, an empty t, or a layout that
    would need a copy (the micro-pipeline pass restrides its operands so that it doesn't)."""
    if t.dim() < 2 or not 0 <= dim < t.dim() - 1 or 0 in t.shape:
        return None
    x = t.movedim(dim, 0)
    return x.view(-1, x.shape[-1]) if x.is_contiguous() else None


def _b_transposed(B):
    """True for W.t() (column-major), False for row-major, None for anything else."""
    if B.stride() == (1, B.shape[0]):
        return True
    if B.stride() == (B.shape[1], 1):
        return False
    return None


FP8 = torch.float8_e4m3fn
# fp8 tiles are 128 deep and the half-tile-interleaved kernel takes K tiles in pairs.
FP8_MIN_K = 256


def _operands_ok(a, B, dtype=torch.bfloat16):
    """dtype, 2D, on one device, K matching, N > 0 (a is _flat's view, so 2D and contiguous). Pointers are not read:
    they can differ between ranks (the ops align their operands instead, see _aligned())."""
    return (
        a.dtype == dtype
        and B.dtype == dtype
        and B.device == a.device
        and B.dim() == 2
        and B.shape[0] == a.shape[1]
        and B.shape[1] > 0
    )


def _fits(rows, cols, esize=2):
    from torch._native import flydsl_utils as fu

    return fu._fits_int32_buffer_span(rows, cols, esize)


def _aligned(t):
    """t, or a copy with the same strides at a 16-byte aligned address (the kernels' vector loads)."""
    return t if t.data_ptr() % 16 == 0 else t.clone(memory_format=torch.preserve_format)


def _ag_fits(lm, k, n, world, esize=2):
    """Whether the kernel takes a [lm, K] shard per rank times a [K, N] B."""
    # Tile rows: the XCD-interleaved order needs whole groups of 32 and tiles in 8s.
    tm = lm * world // 256
    if lm % 256 or n % 256 or k % 128 or tm % 32 or tm * (n // 256) % 8:
        return False
    # The gathered A and the output are addressed per tile; B's buffer offsets (one descriptor over K x N) and
    # _stage3's int32 offsets into the shard are still 32-bit.
    return _fits(k, n, esize) and _fits(lm, k, esize)


def _ag_tile(lm, n, world):
    """The tile of an all-gather the default tile admits, which every tile of TILES then admits too: a 128-row tile
    doubles the tile rows, so the group-of-32, multiple-of-8 and whole-chunk conditions still hold. TILE_ENV forces one;
    "auto" takes AUTO_TILE for the calls described at AUTO_*, else the default."""
    want = os.environ.get(TILE_ENV, "auto")
    if want != "auto":
        if want not in TILES:
            raise ValueError(f"{TILE_ENV}={want!r}: expected auto or one of {TILES}")
    elif lm <= AUTO_MAX_LM and n * world <= AUTO_MAX_N:
        want = AUTO_TILE
    else:
        want = TILES[0]
    return want


def _ag_meta(A_shard, Bs, gather_dim, world, dtype=torch.bfloat16):
    """(K, N, B transposed, i) of the kernel's GEMM if it takes this call, else None. With several Bs (the
    micro-pipeline pass sends q / k / v and w1 / w3 together) the kernel multiplies the widest one it admits, Bs[i],
    and torch.mm the gathered A by the others. Reads only metadata."""
    a = _flat(A_shard, gather_dim)
    if a is None or not Bs or world not in WORLDS:
        return None
    if not all(_operands_ok(a, B, dtype) for B in Bs):
        return None
    # AG_MAX_N was measured against the stock op, which hides its copy behind every matmul of the call, so it bounds the
    # call's total N (2026-11-17, TP 2 gate-up 14336 x 2 at M 16384: stock 4796 us, FlyDSL on one B + torch.mm 5815 us).
    if sum(B.shape[1] for B in Bs) > AG_MAX_N:
        return None
    (lm, k), lays = a.shape, [_b_transposed(B) for B in Bs]
    ok = [
        i
        for i, B in enumerate(Bs)
        if lays[i] is not None and _ag_fits(lm, k, B.shape[1], world, dtype.itemsize)
    ]
    if not ok:
        return None
    i = max(ok, key=lambda i: Bs[i].shape[1])
    return k, Bs[i].shape[1], lays[i], i


def ag_supported(
    A_shard: torch.Tensor,
    Bs: list[torch.Tensor],
    gather_dim: int,
    group_name: c10d.GroupName,
) -> bool:
    """Whether all_gather_matmul takes this call, from this rank's arguments and environment (see the module doc)."""
    if A_shard.device.type != "cuda" or not _available(A_shard.device.index):
        return False
    world = c10d._resolve_process_group(group_name).size()
    return _ag_meta(A_shard, Bs, gather_dim, world) is not None


def _rs_config(k, n, world):
    """(G, C, R) of a reduce-scatter state: the step grid and the reducer blocks."""
    return (
        RS_G,
        RS_C_WIDE if n >= RS_WIDE_N else RS_C,
        R.get((k, n, world), R_DEFAULT[world]),
    )


def _rs_meta(A, B, reduce_op, scatter_dim, world, dtype=torch.bfloat16):
    """(K, N, B transposed) if the fused matmul + reduce-scatter kernel takes this call, else None. Reads only
    metadata."""
    a = _flat(A, scatter_dim)
    if (
        a is None
        or reduce_op != "sum"
        or world not in WORLDS
        or not _operands_ok(a, B, dtype)
    ):
        return None
    b_t = _b_transposed(B)
    (m, k), n = a.shape, B.shape[1]
    br = RS_UNIT_ROWS[world]
    # Tiles per unit of a chunk: the XCD-interleaved order takes them in groups of 8 g.
    g = br // 256 * (n // 256)
    # The flattened rows split into the ranks' chunks only where the scatter dim does.
    if b_t is None or A.shape[scatter_dim] % world or (m // world) % br:
        return None
    if n % 256 or k % 128 or (m // 256) * (n // 256) % (8 * g):
        return None
    # A and the staging are addressed per tile. B's buffer offsets (one descriptor over K x N) are 32-bit, and so is the
    # reducers' element offset into a chunk (rs_boff, M / TP x N elements) at every TP; at TP 8 a chunk is also read
    # through one buffer descriptor, 4 GiB at most.
    if not (_fits(k, n, dtype.itemsize) and _fits(m // world, n)):
        return None
    # TP 8: N % 1024, the shapes the kernel is validated on; others stay on the stock path.
    if world == 8 and world * g % 32:
        return None
    return k, n, b_t


def rs_supported(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> bool:
    """Whether matmul_reduce_scatter takes this call, from this rank's arguments and environment (see module doc)."""
    if A.device.type != "cuda" or not _available(A.device.index):
        return False
    world = c10d._resolve_process_group(group_name).size()
    return _rs_meta(A, B, reduce_op, scatter_dim, world) is not None


def _scaling_ok(scaling_a, swizzle_a, scaling_b, swizzle_b, biases, out_dtypes) -> bool:
    """Row-wise or tensor-wise on both operands (any mix), no swizzle, no bias, bf16 output."""
    from torch.nn.functional import ScalingType, SwizzleType

    kinds = (ScalingType.RowWise.value, ScalingType.TensorWise.value)
    return (
        scaling_a in kinds
        and scaling_b in kinds
        and swizzle_a == swizzle_b == SwizzleType.NO_SWIZZLE.value
        and all(b is None for b in biases)
        and all(dt == torch.bfloat16 for dt in out_dtypes)
    )


def _row_scales(scale, t, dim, rows, world, rank):
    """`scale` of t (flattened with `dim` first, as _flat) as fp32 [rows] for this rank's rows, or None. Accepts a
    tensor-wise scale (one element), a row-wise one over t's rows, and (all-gather: world > 1) a row-wise one over the
    gathered rows; returns None for anything else."""
    if scale.dtype != torch.float32 or scale.device != t.device:
        return None
    if scale.numel() == 1:
        return scale.reshape(1).expand(rows).contiguous()
    if scale.shape[-1] != 1:
        return None
    if scale.numel() == rows and scale.dim() == t.dim():
        return scale.movedim(dim, 0).reshape(-1).contiguous()
    if world > 1 and scale.numel() == rows * world and scale.dim() == t.dim():
        return scale.movedim(dim, 0).reshape(world, -1)[rank].contiguous()
    return None


def _col_scales(scale, n, device):
    """B's scale as fp32 [n] (tensor-wise: one element; row-wise: n elements along one dim, e.g. [1, n]), or None."""
    if scale.dtype != torch.float32 or scale.device != device:
        return None
    if scale.numel() == 1:
        return scale.reshape(1).expand(n).contiguous()
    if scale.numel() == n and max(scale.shape) == n:
        return scale.reshape(n).contiguous()
    return None


def ag_scaled_supported(
    A_shard,
    Bs,
    A_scale,
    scaling_a,
    swizzle_a,
    B_scales,
    scaling_b,
    swizzle_b,
    gather_dim,
    group_name,
    biases,
    out_dtypes,
) -> bool:
    """Whether all_gather_scaled_matmul takes this call (fp8, see the module doc)."""
    if A_shard.device.type != "cuda" or not _available(A_shard.device.index):
        return False
    if not _scaling_ok(scaling_a, swizzle_a, scaling_b, swizzle_b, biases, out_dtypes):
        return False
    group = c10d._resolve_process_group(group_name)
    meta = _ag_meta(A_shard, Bs, gather_dim, group.size(), FP8)
    # One B: the kernel's (several Bs would each need their own scaled torch.mm of the gathered A).
    if meta is None or len(Bs) != 1 or meta[0] < FP8_MIN_K:
        return False
    rows = A_shard.numel() // A_shard.shape[-1]
    return (
        _row_scales(A_scale, A_shard, gather_dim, rows, group.size(), group.rank())
        is not None
        and _col_scales(B_scales[0], Bs[0].shape[1], A_shard.device) is not None
    )


def rs_scaled_supported(
    A,
    B,
    A_scale,
    scaling_a,
    swizzle_a,
    B_scale,
    scaling_b,
    swizzle_b,
    reduce_op,
    scatter_dim,
    group_name,
    bias,
    out_dtype,
) -> bool:
    """Whether matmul_reduce_scatter_scaled takes this call (fp8, see the module doc)."""
    if A.device.type != "cuda" or not _available(A.device.index):
        return False
    if not _scaling_ok(scaling_a, swizzle_a, scaling_b, swizzle_b, [bias], [out_dtype]):
        return False
    world = c10d._resolve_process_group(group_name).size()
    meta = _rs_meta(A, B, reduce_op, scatter_dim, world, FP8)
    if meta is None or meta[0] < FP8_MIN_K:
        return False
    rows = A.numel() // A.shape[-1]
    return (
        _row_scales(A_scale, A, scatter_dim, rows, 1, 0) is not None
        and _col_scales(B_scale, B.shape[1], A.device) is not None
    )


def wait_ms() -> int:
    """TORCH_SYMM_MEM_FLYDSL_TIMEOUT_MS, read once per state before its rendezvous: how long (default 60000 ms) a fused
    kernel's tile / reducer waits for a peer before it prints a [FATAL] line and traps; 0 disables it (the kernels get
    2^31 - 1 ms). It bounds the in-kernel waits only; the barrier takes barrier_ms() (traps: see the module doc)."""
    raw = os.environ.get(TIMEOUT_ENV, "60000")
    try:
        ms = int(raw)
    except ValueError:
        ms = -1
    if not 0 <= ms < 2**31:
        raise ValueError(
            f"{TIMEOUT_ENV}={raw!r}: expected milliseconds in [0, 2^31), 0 for no timeout"
        )
    return ms


def barrier_ms(group) -> int:
    """The barrier's timeout: the group's store timeout, as check_group_agrees waits (0 = none). Peers may be late for
    ordinary reasons; only a rank on another route or state never arrives (each state has its own signal pad)."""
    # pyrefly: ignore [missing-attribute]
    ms = int(c10d._get_process_group_store(group).timeout.total_seconds() * 1000)
    return min(max(ms, 0), 2**31 - 1)


def check_group_agrees(op, group, what):
    """Wait (the group store's timeout) until every rank of `group` has reached the same point of building the same
    state: before its rendezvous (a rank that took another branch never arrives, and the rendezvous would leave this one
    waiting with no hint why) and once it is built (a rank whose build failed never arrives, and the barrier would)."""
    store = c10d._get_process_group_store(group)
    n = _states_built[group.group_name]
    _states_built[group.group_name] += 1
    keys = [f"symm_mem_flydsl/{n}/{r}" for r in range(group.size())]
    store.set(keys[group.rank()], what)
    try:
        store.wait(keys)
    except RuntimeError as e:  # DistStoreError on timeout
        raise RuntimeError(
            f"{op} (FlyDSL): not every rank of group {group.group_name} got as far as {what}: one took another branch "
            f"or failed to build the state. The FlyDSL branch must be enabled alike on every rank ({_AGREE})"
        ) from e
    seen = {store.get(k).decode() for k in keys}
    if seen != {what}:
        raise RuntimeError(
            f"{op} (FlyDSL): the ranks of group {group.group_name} are building different states: {sorted(seen)}"
        )


def _control_block(ms):
    """The fused kernels' int32 control block: [epoch, timeout reporters, timeout ms (2^31 - 1 for none), unused]."""
    return torch.tensor(
        [0, 0, ms if ms > 0 else 2**31 - 1, 0], dtype=torch.int32, device="cuda"
    )


def _order_streams(st):
    """Order this call on state `st` (current device) after the state's previous call: a state's epoch and staging
    assume in-order calls (one state on two unordered streams hangs the AG and corrupts the RS); different states are
    independent. Under CUDA graph capture nothing is waited on: torch.cuda.graph synchronizes before capture, and a
    capturing stream may not wait on uncaptured work, so within one capture keep a state's calls on one stream. Nor
    is a replay ordered against eager calls: don't replay a graph while eager calls (or another replay) on the same
    state may run."""
    cur = torch.cuda.current_stream()
    if (
        st.stream is not None
        and st.stream != cur
        and not torch.cuda.is_current_stream_capturing()
    ):
        cur.wait_stream(st.stream)
    st.stream = cur


def _rendezvous(buf, group_name):
    """symm_mem.rendezvous(buf), checked to cover the whole allocation: the kernels read the peers' buffers at
    buffer_ptrs_dev and ignore the handle's offset."""
    import torch.distributed._symmetric_memory as symm_mem

    hdl = symm_mem.rendezvous(buf, group_name)
    if hdl.offset != 0:
        raise RuntimeError(
            "FlyDSL fused AsyncTP kernels read peers via buffer_ptrs_dev and require a whole-allocation "
            f"symmetric-memory handle (offset 0), got offset {hdl.offset}"
        )
    return hdl


def _group_m(tpr):
    # The tile order starts XCD x on order positions [x * GROUP_M, (x + 1) * GROUP_M): this rank's own rows, which
    # wait for no chunk, only if 8 * GROUP_M <= tpr (tile rows per rank); else whole XCDs start on peer rows and stall
    # on the copy. Smaller groups reuse B less, so take the largest that fits.
    return next((g for g in (4, 2, 1) if 8 * g <= tpr), 1)


class _AGState:
    def __init__(self, m, k, n, b_t, kc, group, b, tile, fp8=False):
        import flydsl.compiler as flyc

        import torch.distributed._symmetric_memory as symm_mem
        from torch.distributed._symmetric_memory import _fused_flydsl_kernels as K

        rank, world = group.rank(), group.size()
        self.K, self.m, self.k, self.n, self.kc, self.fp8 = K, m, k, n, kc, fp8
        self.dtype = FP8 if fp8 else torch.bfloat16
        es = self.dtype.itemsize
        bm = int(tile.split("x")[0])
        self.rank, self.world, self.group = rank, world, group
        self.ms, self.bar_ms = wait_ms(), barrier_ms(group)
        self.lm = lm = m // world
        self.shard, self.nch = lm * k * es // 4, lm // CHUNK_ROWS
        self.shard_b, self.ch_b = lm * k * es, CHUNK_ROWS * k * es
        # A staged half: the shard, then (fp8) its rows' fp32 scales.
        self.sc_b = lm * 4 if fp8 else 0
        self.half_b = self.shard_b + self.sc_b
        what = f"fused_all_gather_matmul M {m} K {k} N {n} B transposed {b_t} tile {tile} dtype {self.dtype}"
        check_group_agrees("fused_all_gather_matmul", group, what)
        self.buf = symm_mem.empty(
            2 * self.half_b // 4, dtype=torch.int32, device=torch.device("cuda")
        )
        self.hdl = _rendezvous(self.buf, group.group_name)
        self.flags = torch.zeros(
            world * self.nch * SLOT, dtype=torch.int32, device="cuda"
        )
        self.ep = _control_block(self.ms)
        self.sink = torch.zeros(1, dtype=torch.int32, device="cuda")
        self.mult = kc // (world - 1)
        self.prm = K.gemm_param(m, n, k, b_t, _group_m(lm // bm), bm, fp8)
        self.stream = None
        # bf16 passes a placeholder for the unused scale vectors.
        self.no_scale = torch.ones(1, dtype=torch.float32, device="cuda")
        # Compiling also runs the kernel once: with kc 0 (no copy blocks) on flags far past any target.
        never = torch.full_like(self.flags, 1 << 30)
        a0 = torch.zeros(m, k, dtype=torch.bfloat16, device="cuda").to(self.dtype)
        c = torch.empty(m, n, dtype=torch.bfloat16, device="cuda")
        sa0 = torch.ones(m if fp8 else 1, dtype=torch.float32, device="cuda")
        sb0 = torch.ones(n if fp8 else 1, dtype=torch.float32, device="cuda")
        s = torch.cuda.current_stream().cuda_stream
        self.gemm = flyc.compile(
            K.agmm_gfx950,
            K.arg(c),
            K.arg(a0),
            K.arg(b),
            K.arg(sa0),
            K.arg(sb0),
            never.data_ptr(),
            self.ep.data_ptr(),
            self.mult,
            SLOT * 4,
            rank,
            world,
            self.nch,
            self.hdl.buffer_ptrs_dev,
            a0.data_ptr(),
            0,
            self.shard_b,
            self.ch_b,
            self.half_b,
            sa0.data_ptr(),
            self.sc_b,
            self.prm,
            s,
        )
        torch.cuda.synchronize()
        check_group_agrees("fused_all_gather_matmul", group, what + " built")

    def __call__(self, a_shard, b, a_scale=None, b_scale=None):
        """a_scale: fp32 [rows per rank] for this rank's rows, b_scale: fp32 [N] (fp8 only). Returns the gathered A,
        A @ b and (fp8) the gathered row scales."""
        # _bump advances the epoch for good (every wait target is a multiple of it) and runs after the barrier, right
        # before the launch, so only the launch itself can raise after it; a raise before it leaves the epoch as it was.
        K = self.K
        gat = torch.empty(self.m, self.k, dtype=self.dtype, device="cuda")
        c = torch.empty(self.m, self.n, dtype=torch.bfloat16, device="cuda")
        src = a_shard.view(torch.int32)
        own = gat.view(torch.int32).view(-1)[self.rank * self.shard :]
        half = self.half_b // 4
        K._stage3[(-(-self.shard // STAGE_BLOCK),)](
            src,
            self.buf,
            own,
            self.ep,
            self.shard,
            half,
            BUFS=2,
            BLOCK=STAGE_BLOCK,
        )
        gsa = self.no_scale
        if self.fp8:
            gsa = torch.empty(self.m, dtype=torch.float32, device="cuda")
            K._stage3[(-(-self.lm // STAGE_BLOCK),)](
                a_scale.view(torch.int32),
                self.buf[self.shard_b // 4 :],
                gsa.view(torch.int32)[self.rank * self.lm :],
                self.ep,
                self.lm,
                half,
                BUFS=2,
                BLOCK=STAGE_BLOCK,
            )
        K._flush[(FLUSH_PROGRAMS,)](self.sink, num_warps=1)
        self.hdl.barrier(channel=0, timeout_ms=self.bar_ms)
        K._bump[(1,)](self.ep, num_warps=1)
        self.gemm(
            c,
            gat,
            b,
            gsa,
            b_scale if self.fp8 else self.no_scale,
            self.flags.data_ptr(),
            self.ep.data_ptr(),
            self.mult,
            SLOT * 4,
            self.rank,
            self.world,
            self.nch,
            self.hdl.buffer_ptrs_dev,
            gat.data_ptr(),
            self.kc,
            self.shard_b,
            self.ch_b,
            self.half_b,
            gsa.data_ptr(),
            self.sc_b,
            self.prm,
            torch.cuda.current_stream().cuda_stream,
        )
        return gat, c


def _ag_2d(a, b, k, n, b_t, group, a_scale=None, b_scale=None):
    """The gathered A [M, K] and A @ b [M, N] for a contiguous, aligned 2D shard a (fp8: scaled by a_scale, this
    rank's fp32 row scales, and b_scale, fp32 [N])."""
    world, lm = group.size(), a.shape[0]
    fp8 = a.dtype == FP8
    tile = _ag_tile(lm, n, world)
    skey = ("ag", k, n, world, b_t, lm, group.group_name, a.device.index, tile, fp8)
    with torch.cuda.device(a.device):
        st = _states.get(skey)
        # A group destroyed and re-created under the same name: the state's handles belong to the old one.
        if st is None or st.group is not group:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"fused_all_gather_matmul (FlyDSL): the first call at (K {k}, N {n}, TP {world}, rows {lm}) is "
                    "under CUDA graph capture; it compiles and rendezvouses, so make one eager call first"
                )
            kc = KC.get((k, n, world), KC_DEFAULT[world])
            st = _states[skey] = _AGState(
                lm * world, k, n, b_t, kc, group, b, tile, fp8
            )
        _order_streams(st)
        gat, c = st(a, b, a_scale, b_scale)
    return gat, c


def all_gather_matmul(
    A_shard: torch.Tensor,
    Bs: list[torch.Tensor],
    gather_dim: int,
    group_name: c10d.GroupName,
    *,
    return_A: bool = True,
) -> tuple[torch.Tensor | None, list[torch.Tensor]]:
    """symm_mem::fused_all_gather_matmul for a call ag_supported() admits, with the Meta kernel's output strides."""
    group = c10d._resolve_process_group(group_name)
    k, n, b_t, i = _ag_meta(A_shard, Bs, gather_dim, group.size())
    # As _fused_all_gather_matmul_impl: gather dim first, flattened to 2D; unflatten reverts it on the gathered rows.
    lead = [group.size(), *A_shard.movedim(gather_dim, 0).shape[:-1]]

    def unflatten(t):
        return t.view(*lead, -1).flatten(0, 1).movedim(0, gather_dim)

    a = _aligned(_flat(A_shard, gather_dim))
    gat, c = _ag_2d(a, _aligned(Bs[i]), k, n, b_t, group)
    outs = [c if j == i else torch.mm(gat, b) for j, b in enumerate(Bs)]
    return (unflatten(gat) if return_A else None), [unflatten(o) for o in outs]


def all_gather_scaled_matmul(A_shard, Bs, A_scale, B_scales, gather_dim, group_name):
    """symm_mem::fused_all_gather_scaled_matmul for a call ag_scaled_supported() admits: the gathered A and [A @ B]."""
    group = c10d._resolve_process_group(group_name)
    k, n, b_t, _ = _ag_meta(A_shard, Bs, gather_dim, group.size(), FP8)
    lead = [group.size(), *A_shard.movedim(gather_dim, 0).shape[:-1]]

    def unflatten(t):
        return t.view(*lead, -1).flatten(0, 1).movedim(0, gather_dim)

    a = _aligned(_flat(A_shard, gather_dim))
    sa = _row_scales(
        A_scale, A_shard, gather_dim, a.shape[0], group.size(), group.rank()
    )
    sb = _col_scales(B_scales[0], n, A_shard.device)
    gat, c = _ag_2d(a, _aligned(Bs[0]), k, n, b_t, group, sa, sb)
    return unflatten(gat), [unflatten(c)]


class _RSState:
    def __init__(self, m, k, n, b_t, r, grid, group, a0, b, fp8=False):
        import flydsl.compiler as flyc

        import torch.distributed._symmetric_memory as symm_mem
        from torch.distributed._symmetric_memory import _fused_flydsl_kernels as K

        rank, world = group.rank(), group.size()
        self.K, self.m, self.k, self.n, self.r, self.fp8 = K, m, k, n, r, fp8
        self.rank, self.world, self.group = rank, world, group
        self.ms, self.bar_ms = wait_ms(), barrier_ms(group)
        self.lm = m // world
        nm, npn = self.lm // 256, n // 256

        # The requested (G, C) fitted down to divisors of the tile rows per chunk and the tile columns that make a step
        # (world * tile rows per group * tile columns per slab tiles) a multiple of 8. The slab counts to try are the
        # divisors of the tile columns in 2..C, widest first (up to 16 if there is none); C = 1 only for one tile column.
        # `fit` is non-empty for every call _rs_meta admits.
        def _cols(npn, cap):
            cs = [c for c in range(min(cap, npn), 1, -1) if npn % c == 0]
            return cs or [c for c in range(min(16, npn), 1, -1) if npn % c == 0] or [1]

        fit = [
            (g_, c_)
            for g_ in range(min(grid[0], nm), 0, -1)
            for c_ in _cols(npn, grid[1])
            if nm % g_ == 0
            and npn % c_ == 0
            and world * (nm // g_) * (npn // c_) % 8 == 0
        ]
        # nb = G * C steps (step t = g * C + c), rpb = tile columns per column slab.
        self.nb, self.rpb = fit[0][0] * fit[0][1], npn // fit[0][1]
        what = f"fused_matmul_reduce_scatter M {m} K {k} N {n} B transposed {b_t} fp8 {fp8}"
        check_group_agrees("fused_matmul_reduce_scatter", group, what)
        self.buf = symm_mem.empty(
            m * n + self.nb * 32 * 2,
            dtype=torch.bfloat16,
            device=torch.device("cuda"),
        )
        self.hdl = _rendezvous(self.buf, group.group_name)
        self.stage = self.buf[: m * n].view(m, n)
        self.cnt = self.buf[m * n :].view(torch.int32)
        self.cnt.zero_()  # peers add only after this call's barrier, which this rank reaches after the zeroing
        self.cnt_off = m * n * 2
        self.ep = _control_block(self.ms)
        self.prm = K.gemm_param(m, n, k, b_t, fp8=fp8)
        self.stream = None
        # bf16 passes a placeholder for the unused scale vectors.
        self.no_scale = torch.ones(1, dtype=torch.float32, device="cuda")
        sa0 = torch.ones(m if fp8 else 1, dtype=torch.float32, device="cuda")
        sb0 = torch.ones(n if fp8 else 1, dtype=torch.float32, device="cuda")
        # Compiling also runs the kernel once with no reducers and every peer entry on this rank's own staging, counter
        # offset 0: counter adds land on staging words every call rewrites.
        table = torch.full(
            (world,), self.stage.data_ptr(), dtype=torch.int64, device="cuda"
        )
        s = torch.cuda.current_stream().cuda_stream
        self.gemm = flyc.compile(
            K.rsmm_gfx950,
            K.arg(self.stage),
            K.arg(a0),
            K.arg(b),
            K.arg(sa0),
            K.arg(sb0),
            table.data_ptr(),
            0,
            self.ep.data_ptr(),
            self.stage.data_ptr(),
            rank,
            world,
            0,
            self.nb,
            self.rpb,
            self.lm,
            self.prm,
            s,
        )
        torch.cuda.synchronize()
        check_group_agrees("fused_matmul_reduce_scatter", group, what + " built")

    def __call__(self, a, b, a_scale=None, b_scale=None):
        # _bump advances the epoch for good (every wait target is a multiple of it) and runs after the barrier, right
        # before the launch, so only the launch itself can raise after it; a raise before it leaves the epoch as it was.
        out = torch.empty(self.lm, self.n, dtype=torch.bfloat16, device="cuda")
        self.hdl.barrier(channel=0, timeout_ms=self.bar_ms)
        self.K._bump[(1,)](self.ep, num_warps=1)
        self.gemm(
            self.stage,
            a,
            b,
            a_scale if self.fp8 else self.no_scale,
            b_scale if self.fp8 else self.no_scale,
            self.hdl.buffer_ptrs_dev,
            self.cnt_off,
            self.ep.data_ptr(),
            out.data_ptr(),
            self.rank,
            self.world,
            self.r,
            self.nb,
            self.rpb,
            self.lm,
            self.prm,
            torch.cuda.current_stream().cuda_stream,
        )
        return out


def _rs_2d(a, b, k, n, b_t, group, a_scale=None, b_scale=None):
    """This rank's chunk [M / TP, N] of the sum over ranks of a @ b, for a contiguous, aligned 2D a (fp8: scaled by
    a_scale, fp32 [M], and b_scale, fp32 [N])."""
    world, m = group.size(), a.shape[0]
    fp8 = a.dtype == FP8
    g, c, r = _rs_config(k, n, world)
    skey = ("rs", k, n, world, b_t, m // world, group.group_name, a.device.index, fp8)
    with torch.cuda.device(a.device):
        st = _states.get(skey)
        # A group destroyed and re-created under the same name: the state's handles belong to the old one.
        if st is None or st.group is not group:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"fused_matmul_reduce_scatter (FlyDSL): the first call at (K {k}, N {n}, TP {world}, rows "
                    f"{m // world}) is under CUDA graph capture; it compiles and rendezvouses, so make one eager "
                    "call first"
                )
            st = _RSState(m, k, n, b_t, r, (g, c), group, a, b, fp8)
            _states[skey] = st
        _order_streams(st)
        out = st(a, b, a_scale, b_scale)
    return out


def matmul_reduce_scatter(
    A: torch.Tensor,
    B: torch.Tensor,
    reduce_op: str,
    scatter_dim: int,
    group_name: c10d.GroupName,
) -> torch.Tensor:
    """symm_mem::fused_matmul_reduce_scatter for a call rs_supported() admits, with the Meta kernel's output strides."""
    group = c10d._resolve_process_group(group_name)
    k, n, b_t = _rs_meta(A, B, reduce_op, scatter_dim, group.size())
    # As _fused_matmul_reduce_scatter_impl: scatter dim first, flattened to 2D; this rank's rows are its share of it.
    lead = list(A.movedim(scatter_dim, 0).shape[:-1])
    lead[0] //= group.size()
    out = _rs_2d(_aligned(_flat(A, scatter_dim)), _aligned(B), k, n, b_t, group)
    # Contiguous like the Meta kernel's output: a copy only for a batch scattered on a dim after the first.
    return out.view(*lead, -1).movedim(0, scatter_dim).contiguous()


def matmul_reduce_scatter_scaled(
    A, B, A_scale, B_scale, reduce_op, scatter_dim, group_name
) -> torch.Tensor:
    """symm_mem::fused_scaled_matmul_reduce_scatter for a call rs_scaled_supported() admits."""
    group = c10d._resolve_process_group(group_name)
    k, n, b_t = _rs_meta(A, B, reduce_op, scatter_dim, group.size(), FP8)
    lead = list(A.movedim(scatter_dim, 0).shape[:-1])
    lead[0] //= group.size()
    a = _aligned(_flat(A, scatter_dim))
    sa = _row_scales(A_scale, A, scatter_dim, a.shape[0], 1, 0)
    sb = _col_scales(B_scale, n, A.device)
    out = _rs_2d(a, _aligned(B), k, n, b_t, group, sa, sb)
    return out.view(*lead, -1).movedim(0, scatter_dim).contiguous()
