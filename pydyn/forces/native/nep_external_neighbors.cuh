// SPDX-License-Identifier: GPL-3.0-or-later
// Convert PyDyn's full directed CSR/image offsets to GPUMD NEP's SoA planes.
#pragma once

// One word per candidate, transposed so consecutive centers read consecutive
// words. A reserved code keeps full int64 CSR access for unusual windings.
constexpr unsigned PYDYN_WIDE_IMAGE = 0xffffffffu;
__global__ void pydyn_transpose_candidates(
  int n, const int* neighbors, const long long* rows, const long long* images, unsigned* topology) {
  const int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  int slot = i;
  for (long long e=rows[i]; e<rows[i+1]; ++e, slot+=n) {
    const long long x=images[3*e], y=images[3*e+1], z=images[3*e+2];
    unsigned code=PYDYN_WIDE_IMAGE;
    if (x>=-7 && x<=7 && y>=-7 && y<=7 && z>=-7 && z<=7)
      code=unsigned(neighbors[e]) | (unsigned(x+7)<<20) |
           (unsigned(y+7)<<24) | (unsigned(z+7)<<28);
    topology[slot]=code;
  }
}

template<bool integer_images, bool packed = false>
__global__ void pydyn_pack_neighbors(
  int n, int capacity, NEP::ParaMB params, const int* types,
  const double* positions, const int* neighbors, const long long* rows,
  const double* offsets, const long long* images, const double* cell,
  int* nr, int* jr, int* na, int* ja, float* vectors, const unsigned* topology, bool shared) {
  int i = blockIdx.x*blockDim.x + threadIdx.x;
  if (i >= n) return;
  int radial = 0, angular = 0, stride = n*capacity;
  int index = i;
  for (long long e=rows[i]; e<rows[i+1]; ++e, index+=n) {
    const unsigned code = packed ? topology[index] : PYDYN_WIDE_IMAGE;
    const int j = code==PYDYN_WIDE_IMAGE ? neighbors[e] : int(code & 0xfffffu);
    double offset[3];
    if (integer_images) {
      // Convert the original signed shifts with the live FP64 cell. Do not
      // reuse Cartesian offsets or a previous step's physical neighbor mask.
      double shift[3];
      for (int k=0; k<3; ++k)
        shift[k] = code==PYDYN_WIDE_IMAGE ? (double)images[3*e+k]
                   : (double)(int((code >> (20+4*k)) & 15u)-7);
      for (int k=0; k<3; ++k)
        offset[k] = __dadd_rn(__dadd_rn(__dmul_rn(shift[0],cell[k]),
          __dmul_rn(shift[1],cell[3+k])),__dmul_rn(shift[2],cell[6+k]));
    } else {
      for (int k=0; k<3; ++k) offset[k] = offsets[3*e+k];
    }
    float x = (positions[3*j]-positions[3*i]) + offset[0];
    float y = (positions[3*j+1]-positions[3*i+1]) + offset[1];
    float z = (positions[3*j+2]-positions[3*i+2]) + offset[2];
    float d2 = x*x+y*y+z*z;
    float rr = (params.rc_radial[types[i]]+params.rc_radial[types[j]])*.5f;
    float ra = (params.rc_angular[types[i]]+params.rc_angular[types[j]])*.5f;
    if (d2 < rr*rr) {
      int slot = i + n*radial++;
      jr[slot]=j; vectors[slot]=x; vectors[stride+slot]=y; vectors[2*stride+slot]=z;
    }
    if (!shared && d2 < ra*ra) {
      int slot = i + n*angular++;
      ja[slot]=j; vectors[3*stride+slot]=x; vectors[4*stride+slot]=y; vectors[5*stride+slot]=z;
    }
  }
  nr[i]=radial;
  if (!shared) na[i]=angular;
}
