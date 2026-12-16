"""Warp-cooperative unit-stencil search for fully periodic PyDyn cells."""

import cupy as cp
import numpy as np


# The 27 bins fit in one warp. They need not be distinct: for small cells
# different stencil positions visit the same bin with different image shifts.
# Each row follows the same z/y/x and stable bin order as _cell_list.search.
_SOURCE = r'''
using I = long long;
constexpr unsigned full = 0xffffffffu;

extern "C" __global__ void search_rows(
    int n, const double* r, const double* h, const I* wind, const int* atom_bins,
    int nx, int ny, int nz, const I* starts, const int* contents, double cutoff2,
    int capacity, unsigned* saved, I* counts, unsigned long long* summary,
    const I* rows, int* src, int* dst, I* images) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (i >= n) return;
    const int lane = threadIdx.x & 31;
    const I first = rows ? rows[i] : 0;
    if (rows && counts[i] <= capacity) {
        for (int k = lane; k < counts[i]; k += 32) {
            // Only the local stencil shifts are ternary. Reconstruct the
            // unbounded winding corrections in signed 64-bit arithmetic.
            const unsigned code = saved[i * capacity + k];
            const int j = code >> 6;
            const I e = first + k;
            src[e] = i;
            dst[e] = j;
            for (int a=0; a<3; ++a) {
                const I shift = (I)((code >> (2*a)) & 3u) - 1;
                images[3*e+a] = shift + wind[3*i+a] - wind[3*j+a];
            }
        }
        return;
    }

    const int dims[3] = {nx, ny, nz};
    int b[3], image[3];
    int stencil = lane < 27 ? lane : 0;
    for (int k=0; k<3; ++k) {
        const int q = atom_bins[3*i+k] + stencil%3 - 1;
        stencil /= 3;
        image[k] = (q >= dims[k]) - (q < 0);
        b[k] = q - image[k]*dims[k];
    }
    const int bin = b[0] + nx*(b[1] + ny*b[2]);
    const int lo = (int)starts[bin], hi = (int)starts[bin+1];
    double delta[3];
    for (int k=0; k<3; ++k)
        delta[k] = (image[0]*h[k] + image[1]*h[3+k]) + image[2]*h[6+k];

    int count = 0;
    for (int slot=0; slot<27; ++slot) {
        const int begin = __shfl_sync(full, lo, slot);
        const int end = __shfl_sync(full, hi, slot);
        const int x = __shfl_sync(full, image[0], slot);
        const int y = __shfl_sync(full, image[1], slot);
        const int z = __shfl_sync(full, image[2], slot);
        double shift[3];
        for (int k=0; k<3; ++k) shift[k] = __shfl_sync(full, delta[k], slot);
        for (int base=begin; base<end; base+=32) {
            const bool live = base+lane < end;
            const int j = live ? contents[base+lane] : i;
            double v[3];
            for (int k=0; k<3; ++k)
                v[k] = (r[3*j+k] - r[3*i+k]) + shift[k];
            const bool keep = live && (i != j || x || y || z)
                && (v[0]*v[0] + v[1]*v[1]) + v[2]*v[2] < cutoff2;
            const unsigned mask = __ballot_sync(full, keep);
            if (keep) {
                const int index = count + __popc(mask & ((1u << lane) - 1));
                if (rows) {
                    const I e = first + index;
                    src[e] = i;
                    dst[e] = j;
                    images[3*e]   = (I)x + wind[3*i]   - wind[3*j];
                    images[3*e+1] = (I)y + wind[3*i+1] - wind[3*j+1];
                    images[3*e+2] = (I)z + wind[3*i+2] - wind[3*j+2];
                } else if (index < capacity) {
                    saved[i*capacity+index] = ((unsigned)j << 6) |
                        ((z+1) << 4) | ((y+1) << 2) | (x+1);
                }
            }
            count += __popc(mask);
        }
    }
    if (!rows && lane == 0) {
        counts[i] = count;
        atomicAdd(summary, (unsigned long long)count);
        atomicMax(summary+1, (unsigned long long)count);
    }
}
'''

search_rows = cp.RawKernel(_SOURCE, "search_rows", options=("--fmad=false",))


def supported(n, bins, reaches, pbc):
    # At this scratch limit even the largest atom ID fits in 26 bits.
    return (0 < n <= (64 * 1024 * 1024) // (96 * 4) and np.all(pbc)
            and np.all(reaches == 1) and int(np.prod(bins)) <= n)


def build(wrapped, box, wind, atom_bins, bins, starts, contents, radius):
    """Count and fill contiguous rows on the current stream, without sorting."""
    n = len(wrapped)
    capacity = 96 if n >= 128 else 0
    saved = cp.empty(n * capacity, dtype=cp.uint32)
    counts = cp.empty(n, dtype=cp.int64)
    summary = cp.zeros(2, dtype=cp.int64)
    inputs = (np.int32(n), wrapped, box, wind, atom_bins, *map(np.int32, bins),
              starts, contents, np.float64(radius * radius), np.int32(capacity),
              saved, counts, summary)
    grid = ((n + 3) // 4,)
    null = np.uint64(0)
    search_rows(grid, (128,), (*inputs, null, null, null, null))
    rows = cp.empty(n + 1, dtype=cp.int64)
    rows[:1].fill(0)
    cp.cumsum(counts, out=rows[1:])
    total, maximum = cp.asnumpy(summary).tolist()
    i = cp.empty(total, dtype=cp.int32)
    j = cp.empty(total, dtype=cp.int32)
    images = cp.empty((total, 3), dtype=cp.int64)
    if total:
        search_rows(grid, (128,), (*inputs, rows, i, j, images))
    return i, j, images, maximum, wind
