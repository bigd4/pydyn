"""Checks at the existing native state, geometry and publication boundaries."""

import cupy as cp


_SOURCE = r"""
using I = long long;

extern "C" __global__ void resident_state(I n, const double* p, const double* m, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = k < 3*n && !isfinite(p[k]) ? 1 : 0;
    if (k < n) {
        if (!isfinite(m[k])) bits |= 2;
        if (!(m[k] > 0.)) bits |= 4;
    }
    if (bits) atomicOr(flag, bits);
}

extern "C" __global__ void resident_geometry(I n, const double* r, const double* h,
    const double* sr, const double* sh, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    if ((k < 3*n && (sr ? r[k] != sr[k] : !isfinite(r[k]))) ||
        (k < 9 && (sh ? h[k] != sh[k] : !isfinite(h[k])))) atomicOr(flag, 1);
}

// The physical packet can borrow a component-major array. Always publish
// owned atom-major totals and an exact geometry snapshot on the same stream.
extern "C" __global__ void resident_publish(I n, const double* f, I row, I col,
    const double* v, double* total_f, double* total_v, const double* r, const double* h,
    double* sr, double* sh, int* flag) {
    const I k = (I)blockIdx.x*blockDim.x + threadIdx.x;
    int bits = 0;
    if (k < 3*n) {
        const double value = f[(k/3)*row + (k%3)*col];
        total_f[k] = value;
        sr[k] = r[k];
        if (!isfinite(value)) bits |= 2;
    }
    if (k < 9) {
        total_v[k] = v[k];
        sh[k] = h[k];
        if (!isfinite(v[k])) bits |= 4;
    }
    if (bits) atomicOr(flag, bits);
}
"""


def check_kernels():
    return {name: cp.RawKernel(_SOURCE, "resident_" + name, options=("--fmad=false",))
            for name in ("state", "geometry")}


def physical_kernels():
    kernels = check_kernels()
    kernels["publish"] = cp.RawKernel(_SOURCE, "resident_publish", options=("--fmad=false",))
    return {"resident_" + name: kernel for name, kernel in kernels.items()}
