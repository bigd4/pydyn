"""Variable-cell HotPP neighbor checks, independent of the inference backend."""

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
extern "C" __global__ void hotpp_motion(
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
    if (i < n) {
        for (int k = 0; k < 3; ++k) {
            if (!isfinite(r[3*i+k])) set_flag(packet + 9);
            if (winding) {
                double d = r[3*i+k] - ref[3*i+k];
                for (int a = 0; a < 3; ++a)
                    d -= (double)winding[3*i+a] * (h[3*a+k] - ref_h[3*a+k]);
                distance2 += d*d;
            }
        }
    }
    if (!winding) return;
    // Full warps, including zeroes for inactive atoms. Squared distances
    // are nonnegative, so their unsigned binary64 bits have the same order.
    for (int stride = 16; stride; stride >>= 1)
        distance2 = fmax(distance2, __shfl_down_sync(0xffffffff, distance2, stride));
    if ((threadIdx.x & 31) == 0)
        atomicMax(reinterpret_cast<unsigned long long*>(packet + 11),
                  (unsigned long long)__double_as_longlong(distance2));
}
"""


def motion_kernel():
    return cp.RawKernel(_SOURCE, "hotpp_motion", options=("--fmad=false",))
