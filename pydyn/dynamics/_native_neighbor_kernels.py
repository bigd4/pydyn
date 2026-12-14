"""Reuse validated search kernels in the optional C++ host controller."""
import cupy as cp
from ..neighbors import _cell_list, _cell_prepare, _candidate_sort, _pair_rows

_DISPLACEMENT = cp.RawKernel(r'''
extern "C" __global__ void displacement(const double* r,const double* ref,
 const long long* winding,const double* h,const double* ref_h,double threshold,
 long long n,unsigned int* flag) {
 long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n)return;
 double distance2=0.;
 for(int k=0;k<3;++k) {
  double d=r[3*i+k]-ref[3*i+k];
  for(int a=0;a<3;++a)d-=(double)winding[3*i+a]*(h[3*a+k]-ref_h[3*a+k]);
  distance2+=d*d;
 }
 if(distance2>=threshold)atomicOr(flag,1u);
}''', 'displacement', options=('--fmad=false',))


def kernel_packet():
    from ..neighbors._warp_search import search_rows
    owners = dict(search=_cell_list._SEARCH, capture=_cell_list._CAPTURE,
                  search_rows_u32=search_rows,
                  overflow=_cell_list._OVERFLOW, pack_capture=_cell_list._PACK_CAPTURE,
                  wind=_cell_prepare._wind, wind_stats=_cell_prepare._wind_stats, bins=_cell_prepare._bins,
                  row_sort=_candidate_sort._ROW_SORT, select=_pair_rows._SELECT,
                  pack=_pair_rows._PACK, pad=_pair_rows._PAD, displacement=_DISPLACEMENT)
    return {name: kernel.kernel.ptr for name, kernel in owners.items()}, owners
