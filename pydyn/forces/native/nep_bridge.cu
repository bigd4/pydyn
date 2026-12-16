// SPDX-License-Identifier: GPL-3.0-or-later
// Thin device-memory bridge to GPUMD; built against an external source snapshot.
#include <cstring>
#include <stdexcept>
#include <string>
#include "force/nep.cuh"
#include "nep_device_box.cuh"
#include "nep_external_neighbors.cuh"

namespace {
thread_local std::string last_error;
struct Engine {
  int n;
  NEP nep;
  Box box;
  GPU_Vector<Box> device_box;
  GPU_Vector<NEP::ExpandedBox> device_expanded;
  GPU_Vector<int> box_control;
  GPU_Vector<int> types;
  GPU_Vector<double> positions, energy, forces, virial;
  Engine(const char* path, int count) : n(count), nep(path, count),
    device_box(1), device_expanded(1), box_control(5), types(count),
    positions(3*count), energy(count), forces(3*count), virial(9*count) {
    nep.N1 = 0;
    nep.N2 = count;
    const auto& params=nep.pydyn_parameters();
    nep.pydyn_shared_planes=params.num_types>0;
    for (int t=0; t<params.num_types; ++t)
      if (params.rc_radial[t]!=params.rc_angular[t]) nep.pydyn_shared_planes=false;
  }
};
__global__ void pack(int n, const double* r, double* out, Box argument) {
  const Box& box = argument.pydyn_device_box ? *argument.pydyn_device_box : argument;
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double x = r[3*i], y = r[3*i+1], z = r[3*i+2];
  double a = box.cpu_h[9]*x + box.cpu_h[10]*y + box.cpu_h[11]*z;
  double b = box.cpu_h[12]*x + box.cpu_h[13]*y + box.cpu_h[14]*z;
  double c = box.cpu_h[15]*x + box.cpu_h[16]*y + box.cpu_h[17]*z;
  a = box.pbc_x ? floor(a) : 0;
  b = box.pbc_y ? floor(b) : 0;
  c = box.pbc_z ? floor(c) : 0;
  out[i] = x - box.cpu_h[0]*a - box.cpu_h[1]*b - box.cpu_h[2]*c;
  out[n+i] = y - box.cpu_h[3]*a - box.cpu_h[4]*b - box.cpu_h[5]*c;
  out[2*n+i] = z - box.cpu_h[6]*a - box.cpu_h[7]*b - box.cpu_h[8]*c;
}
template<bool integer_images, bool packed = false>
void compute_external(Engine& e, const double* positions, const int* neighbors,
  const long long* rows, const double* offsets, const long long* images,
  const double* cell, int capacity,
  unsigned* topology = nullptr, bool refresh = false) {
  if (capacity<1 || (long long)e.n*capacity > INT_MAX/6)
    throw std::runtime_error("External NEP neighbor capacity exceeds int32 plane indexing");
  auto& data = e.nep.small_box_data;
  const bool shared = e.nep.pydyn_shared_planes;
  if (e.nep.pydyn_external_capacity < capacity || data.NN_radial.size() != e.n) {
    data.NN_radial.resize(e.n);
    data.NL_radial.resize(e.n*capacity);
    if (!shared) {
      data.NN_angular.resize(e.n);
      data.NL_angular.resize(e.n*capacity);
    }
    data.r12.resize((shared ? 3 : 6)*e.n*capacity);
    e.nep.pydyn_external_capacity = capacity;
  }
  if (packed && refresh)
    pydyn_transpose_candidates<<<(e.n+127)/128,128>>>(e.n,neighbors,rows,images,topology);
  pydyn_pack_neighbors<integer_images, packed><<<(e.n+127)/128,128>>>(e.n, e.nep.pydyn_external_capacity,
    e.nep.pydyn_parameters(), e.types.data(), positions, neighbors, rows, offsets, images, cell,
    data.NN_radial.data(), data.NL_radial.data(), shared ? nullptr : data.NN_angular.data(),
    shared ? nullptr : data.NL_angular.data(), data.r12.data(), topology, shared);
  e.energy.fill(0.0); e.forces.fill(0.0); e.virial.fill(0.0);
  e.nep.pydyn_compute_external(e.box,e.types,e.positions,e.energy,e.forces,e.virial);
  CHECK(cudaGetLastError());
}
}
extern "C" {
// Versioned pointer contract for the optional resident host executor.
int pydyn_nep_candidates_abi_version() { return 1; }
int pydyn_nep_topology_abi_version() { return 1; }
const char* pydyn_nep_error() { return last_error.c_str(); }
void* pydyn_nep_create(const char* path, int n) {
  try { return new Engine(path, n); }
  catch (const std::exception& e) { last_error = e.what(); return nullptr; }
}
void pydyn_nep_destroy(void* ptr) { delete static_cast<Engine*>(ptr); }
int pydyn_nep_configure_types(void* ptr, const int* types) {
  try { static_cast<Engine*>(ptr)->types.copy_from_host(types); return 0; }
  catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int pydyn_nep_compute_external(void* ptr, const double* positions, const int* neighbors,
  const long long* rows, const double* offsets, int capacity) {
  try {
    compute_external<false>(*static_cast<Engine*>(ptr), positions, neighbors,
                            rows, offsets, nullptr, nullptr, capacity);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int pydyn_nep_compute_candidates(void* ptr, const double* positions, const int* neighbors,
  const long long* rows, const long long* images, const double* cell, int capacity) {
  try {
    compute_external<true>(*static_cast<Engine*>(ptr), positions, neighbors,
                           rows, nullptr, images, cell, capacity);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// Internal, trajectory-owned topology. Storage is n*capacity 32-bit words.
// The caller supplies a freshly checked CSR and signals each rebuild.
int pydyn_nep_compute_resident_candidates(void* ptr, const double* positions, const int* neighbors,
  const long long* rows, const long long* images, const double* cell, int capacity,
  int* topology, int refresh) {
  try {
    auto& e=*static_cast<Engine*>(ptr);
    if (!topology || e.n>(1<<20)) throw std::runtime_error("Invalid NEP candidate topology");
    compute_external<true, true>(e,positions,neighbors,rows,nullptr,images,cell,capacity,
                                      reinterpret_cast<unsigned*>(topology),refresh!=0);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int pydyn_nep_configure_cell(void* ptr, const double* cell, const int* pbc) {
  try {
    auto& e = *static_cast<Engine*>(ptr);
    e.box.pydyn_device_box = nullptr;
    e.box.pydyn_rebuild = true;
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j)
      e.box.cpu_h[3*i+j] = cell[3*j+i];
    e.box.pbc_x=pbc[0]; e.box.pbc_y=pbc[1]; e.box.pbc_z=pbc[2];
    e.box.get_inverse();
    e.box.set_is_orthogonal();
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
// cell is a CUDA FP64 pointer; only species/PBC configuration is host-side.
int pydyn_nep_configure_device_cell(void* ptr, const double* cell, const int* pbc,
                                    const int* types) {
  try {
    auto& e = *static_cast<Engine*>(ptr);
    pydyn_update_device_box<<<1,1>>>(cell, pbc[0], pbc[1], pbc[2], e.nep.rc,
      e.nep.pydyn_bin_width(), e.device_box.data(), e.device_expanded.data(), e.box_control.data());
    CHECK(cudaGetLastError());
    int control[5];
    e.box_control.copy_to_host(control);
    if (control[0] == 1) throw std::runtime_error("NEP requires a finite right-handed nonsingular cell");
    if (control[0] == 2) throw std::runtime_error("GPUMD small-box thickness restriction exceeded");
    if (control[0]) throw std::runtime_error("NEP box exceeds supported neighbor grid dimensions");
    e.box.pydyn_device_box = e.device_box.data();
    e.box.pydyn_expanded_box = e.device_expanded.data();
    e.box.pydyn_small = control[1];
    e.box.pydyn_rebuild = true;
    for (int i=0; i<3; ++i) e.box.pydyn_bins[i] = control[i+2];
    if (types) e.types.copy_from_host(types);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
int pydyn_nep_configure(void* ptr, const double* cell, const int* pbc, const int* types) {
  int status = pydyn_nep_configure_cell(ptr, cell, pbc);
  if (status) return status;
  try {
    static_cast<Engine*>(ptr)->types.copy_from_host(types);
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
void* pydyn_nep_buffer(void* ptr, int which) {
  auto& e = *static_cast<Engine*>(ptr);
  if (which==0) return e.energy.data();
  if (which==1) return e.forces.data();
  return e.virial.data();
}
int pydyn_nep_compute(void* ptr, const double* r) {
  try {
    auto& e = *static_cast<Engine*>(ptr);
    if (e.nep.pydyn_external_capacity) {
      e.nep.small_box_data.NN_radial.resize(0);
      e.nep.small_box_data.NN_angular.resize(0);
      e.nep.pydyn_external_capacity = 0;
    }
    pack<<<(e.n+127)/128,128>>>(e.n,r,e.positions.data(),e.box);
    e.energy.fill(0.0); e.forces.fill(0.0); e.virial.fill(0.0);
    e.nep.compute(e.box,e.types,e.positions,e.energy,e.forces,e.virial);
    e.box.pydyn_rebuild = false;
    CHECK(cudaGetLastError());
    return 0;
  } catch (const std::exception& e) { last_error=e.what(); return -1; }
}
}
