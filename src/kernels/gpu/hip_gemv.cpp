// M6.1: host-callable entry. Compiled by hipcc (nvcc-style) on the GPU build
// line. Kept OUT of the CMake CPU build until M6.2 wires the backend selector
// (the CPU build has no HIP toolchain and must stay buildable without ROCm).
#include "kernels/gpu/hip_gemv.hpp"

// hip_gemv is defined in the header under __HIPCC__; this TU exists so the
// kernel compiles as a separate object and future fused kernels (hip_moe_*)
// can hang off the same build rule.