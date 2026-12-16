"""Variable-cell displacement checks for the native PyDyn neighbor service."""

import cupy as cp


# One packet per call. The first 9 doubles are an owned copy of the tested
# cell. The host still makes all validity, cell-policy and rebuild decisions.
# Compute the same squared motion as _native_neighbor_kernels.displacement,
# including the fixed rebuild-time windings and the FP64 summation order.
_SOURCE = r"""
__device__ inline void set_flag(double* dst) {
    atomicExch(reinterpret_cast<unsigned long long*>(dst),
               (unsigned long long)__double_as_longlong(1.));
}

__device__ inline void maximum(double* dst, double value) {
    // Full warps, including zeroes for inactive atoms. Nonnegative binary64
    // values have the same order as their unsigned bits.
    for (int stride = 16; stride; stride >>= 1)
        value = fmax(value, __shfl_down_sync(0xffffffff, value, stride));
    if ((threadIdx.x & 31) == 0)
        atomicMax(reinterpret_cast<unsigned long long*>(dst),
                  (unsigned long long)__double_as_longlong(value));
}

extern "C" __global__ void resident_motion(
    long long n, const double* r, const double* h, const double* validated,
    const double* ref, const double* ref_h, const long long* winding,
    double* packet) {
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 9) {
        packet[i] = h[i];
        if (!isfinite(h[i])) set_flag(packet + 9);
        if (h[i] != validated[i]) set_flag(packet + 10);
    }
    double distance2 = 0.;
    double square[3] = {};
    if (i < n) {
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(r[3*i+k])) set_flag(packet + 9);
            if (winding) {
                double d = r[3*i+k] - ref[3*i+k];
                for (int a = 0; a < 3; ++a)
                    d -= (double)winding[3*i+a] * (h[3*a+k] - ref_h[3*a+k]);
                square[k] = d*d;
                distance2 += square[k];
            }
        }
    }
    if (winding) {
        maximum(packet + 11, distance2);
#ifdef FIXED_BOUNDS
        // The original corner test uses slot 11. When both boxes are
        // identical the Torch reduction permits three summation orders.
        const double y = (square[1]+square[2])+square[0];
        const double z = (square[2]+square[0])+square[1];
        maximum(packet + 12, fmin(distance2, fmin(y,z)));
        maximum(packet + 13, fmax(distance2, fmax(y,z)));
#endif
        return;
    }
#ifdef AFFINE_BOUNDS
    // Speculate only the diagonal product. The host verifies all nine
    // entries of the actual solve before consuming either bound.
    for (int k = 0; k < 3; ++k) {
        const double scale = h[4*k] * (1. / ref_h[4*k]);
        if (i == 0) packet[13+k] = scale;
        if (i < n) {
            const double delta = r[3*i+k] - ref[3*i+k] * scale;
            square[k] = delta*delta;
        }
    }
    const double a = square[0], b = square[1], c = square[2];
    const double x = (a+b)+c, y = (b+c)+a, z = (c+a)+b;
    maximum(packet + 11, fmax(x, fmax(y,z)));
    maximum(packet + 12, fmin(x, fmin(y,z)));
#endif
}
"""


def motion_kernel(*, affine=False, fixed=False):
    options = ("--fmad=false",) + (("-DAFFINE_BOUNDS",) if affine else ())
    if fixed:
        options += ("-DFIXED_BOUNDS",)
    return cp.RawKernel(_SOURCE, "resident_motion", options=options)
