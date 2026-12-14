"""FP64 kinetic virial for the three-column resident pressure drive."""

import cupy as cp
import numpy as np


# Copy the 3x3 cell for pivoted LU in the same FP64 kernel that converts
# kinetic units. Conditional graph bodies must not contain cudaMemcpyDefault.
prepare_drive = cp.ElementwiseKernel(
    "float64 raw, float64 box, float64 conversion",
    "float64 kinetic, float64 lu",
    "kinetic = raw * conversion; lu = box;",
    "pydyn_prepare_pressure_drive",
)


# Each warp computes the nine distinct dot products over a contiguous
# partition. Preserve the ordered FMAs inside it and add completed partials
# in increasing order. Do not symmetrize p.T @ velocity before rounding.
_kernel = cp.RawKernel(r"""
extern "C" __global__ void kinetic_virial(
    const double* p, const double* v, double* out, int n, int span) {
    const int part = threadIdx.x / 32, entry = threadIdx.x % 32;
    const int begin = part * span, end = min(begin + span, n);
    const int parts = blockDim.x / 32;
    extern __shared__ double partial[];
    double value = 0.;
    // Stage 32 rows per warp. Reuse the same storage for partials once
    // every warp has finished reading its tile.
    double* tile = partial + part * 192;
    for (int base = begin; base < end; base += 32) {
        #pragma unroll
        for (int k = entry; k < 96; k+=32) {
            int j = 3*base+k;
            tile[k] = j < 3*end ? p[j] : 0.;
            tile[96+k] = j < 3*end ? v[j] : 0.;
        }
        __syncwarp();
        if (entry < 9) {
            #pragma unroll
            for (int j = 0; j < 32; ++j)
                if (base+j < end)
                    value = __fma_rn(tile[3*j + entry/3], tile[96+3*j + entry%3], value);
        }
        __syncwarp();
    }
    if (parts == 1) {
        if (entry < 9) out[entry] = value;
        return;
    }
    __syncthreads();
    if (entry < 9) partial[9*part + entry] = value;
    __syncthreads();
    if (part == 0 && entry < 9) {
        double total = partial[entry];
        for (int k = 1; k < parts; ++k)
            total = __dadd_rn(total, partial[9*k + entry]);
        out[entry] = total;
    }
}
""", "kinetic_virial", options=("--fmad=false",))


def kinetic(p, velocity, out, parts):
    n = len(p)
    span = 2 * ((n + 2 * parts - 1) // (2 * parts))
    _kernel((1,), (32 * parts,), (p, velocity, out, np.int32(n), np.int32(span)),
            shared_mem=192 * parts * 8)


def _probes(blas, n):
    """Supply scratch operands only while both active BLAS references agree."""
    # Independent local probes leave trajectory RNGs and live arrays untouched.
    rng = np.random.default_rng(1729)
    out = cp.empty((3, 3), dtype=cp.float64)
    expected = cp.empty_like(out)
    for case in range(4):
        x = rng.standard_normal((n, 3))
        y = rng.standard_normal((n, 3))
        if case == 1:
            y = x / rng.uniform(.1, 10., (n, 1))
        elif case >= 2:
            x = np.ldexp(x, rng.integers(-24, 25, size=x.shape))
        p, v = cp.asarray(x), cp.asarray(y)
        blas.kinetic(p.data.ptr, v.data.ptr, expected.data.ptr, n,
                     cp.cuda.get_current_stream().ptr)
        if not cp.array_equal(expected.view(cp.uint64), (p.T @ v).view(cp.uint64)):
            yield None
            return
        yield p, v, expected, out


def select(blas, n):
    """Check both active BLAS paths on scratch inputs before graph capture."""
    if not 64 <= n <= 9216:
        return None
    # Different CUDA versions, architectures and row counts can select
    # different reductions. These are candidates, never unconditional rules.
    choices = [1, 5]
    for probe in _probes(blas, n):
        if probe is None:
            return None
        p, v, expected, out = probe
        for parts in tuple(choices):
            kinetic(p, v, out, parts)
            if not cp.array_equal(expected.view(cp.uint64), out.view(cp.uint64)):
                choices.remove(parts)
        if not choices:
            return None
    return choices[0] if len(choices) == 1 else None


def verified_workspace(blas, n):
    """Keep large split-K GEMM allocations out of the captured pressure drive."""
    if n <= 9216 or not hasattr(blas, "kinetic_workspace"):
        return None
    try:
        workspace = cp.empty(4 * 1024 * 1024, dtype=cp.uint8)
        for probe in _probes(blas, n):
            if probe is None:
                return None
            p, v, expected, out = probe
            blas.kinetic_workspace(p.data.ptr, v.data.ptr, out.data.ptr, n,
                                   cp.cuda.get_current_stream().ptr,
                                   workspace.data.ptr, workspace.nbytes)
            if not cp.array_equal(expected.view(cp.uint64), out.view(cp.uint64)):
                return None
        return workspace
    except cp.cuda.memory.OutOfMemoryError:
        return None
