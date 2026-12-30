# engine/vulkan/CMakeLists.txt - Strata's Vulkan engine (plan 2026-11-20, the ROCm-free AMD path).
#
# The structure mirrors engine/metal/CMakeLists.txt: its own CMake project (like sycl/, never part of the
# CUDA / HIP / SYCL / Metal builds), the shared host translation units from ../src compiled UNCHANGED with a
# compat layer that gives them the CUDA runtime names on a Vulkan device runtime, and the device work as
# SPIR-V compiled from GLSL at build time.  What differs, on purpose:
#
#   * NO AMD proprietary (ROCm / amdgpu-pro) dependency, ever.  The build links libvulkan (the SDK or the
#     distro loader) and nothing else device-specific; the runtime talks to the card through the DRM render
#     node /dev/dri/renderD* only.  Nothing here may open /dev/kfd, dlopen a ROCm library, or link one: the
#     no_kfd_libs ctest (tools/check_no_rocm_libs.py) reads the shipped binaries' NEEDED list, and the
#     run-time check straces a launch.  The backend exists BECAUSE of this: a container that passes
#     /dev/kfd exposes the whole node's memory to every AMD container (KFD is not namespaced by the cgroup-v1
#     device controller), while render nodes are per-card and isolated by it.
#   * No .cu device translation units: the device work is shaders/*.comp -> SPIR-V (shaders/CMakeLists.txt).
#     gemm.cu, kernels.cu and wmma_gemm.cu are CUDA/HIP-only and are NEVER added here.
#   * Linux + Mesa RADV only (the backend's scope).  Mac keeps Metal; Windows keeps HIP.
#
#   cmake -S engine/vulkan -B engine/vulkan/build-vulkan -G Ninja
#   ninja -C engine/vulkan/build-vulkan
#
# The shared tree guards Metal-specific branches on STRATA_GPU_METAL; the same edits that teach those guards
# about STRATA_GPU_VULKAN keep the CUDA / HIP / Metal builds byte-identical (they never define the new macro).
cmake_minimum_required(VERSION 3.20)
project(strata_vulkan LANGUAGES CXX C)
enable_testing()

get_filename_component(STRATA_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
include(${STRATA_ROOT}/cmake/strata_geometry.cmake)   # -DSTRATA_GEOMETRY=<name> (default flash_next, no flag added)

# Qwen4 .strata (Q4S) experts on the q4_lite build, as the CUDA / HIP / SYCL engines have them (STRATA_HAVE_Q4S): Strata's own
# Compact / Balanced / Ultra files, read by src/engine/q4s.cpp and shaders/q4s_*.comp with the shared host route (Q4sExpertSource,
# the Q4S CPU rows, layout v6, MTP.strata).  Every other build (Flash-Next and the other shapes) compiles what it did before.
# -DSTRATA_Q4S=OFF (strata_geometry.cmake's option) leaves it out of a q4_lite build.
if(STRATA_Q4S AND NOT STRATA_GEOMETRY_FILE AND STRATA_GEOMETRY STREQUAL "q4_lite")
  set(STRATA_HAVE_Q4S_BUILD ON)
  add_compile_definitions(STRATA_HAVE_Q4S=1)
  message(STATUS "Strata Vulkan: Qwen4 .strata (Q4S) expert route compiled in (STRATA_HAVE_Q4S)")
endif()

# The version comes from the repo's root CMakeLists (a copy drifts), all of it: 0.1.75.2, not 0.1.75 (Control compares
# engine versions, and 0.1.75 sorts before the 0.1.75.1 features).
if(NOT DEFINED STRATA_VERSION)
  file(READ "${STRATA_ROOT}/CMakeLists.txt" _strata_root_cmake)
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${STRATA_ROOT}/CMakeLists.txt")   # a new engine version there: configure again, or an old build folder keeps the old number
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+\\.[0-9]+\\.[0-9]+(\\.[0-9]+)?)" _strata_ver_match "${_strata_root_cmake}")
  if(NOT CMAKE_MATCH_1)
    message(FATAL_ERROR "could not read Strata's version from ../CMakeLists.txt")
  endif()
  set(STRATA_VERSION "${CMAKE_MATCH_1}")
endif()

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  message(FATAL_ERROR
    "engine/vulkan builds on Linux only (plan 2026-11-20: AMD RDNA on Mesa RADV).  macOS keeps engine/metal, "
    "Windows keeps the HIP build.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
# -fno-sized-deallocation, as the SYCL build does: host code compiled without it (a prebuilt library) emits
# only the unsized operator delete, and a std::exception_ptr thrown across that boundary aborts at startup.
string(APPEND CMAKE_CXX_FLAGS " -fno-sized-deallocation")
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Relwithdebinfo)
endif()
# HIP's Release optimization (-O3 -DNDEBUG), with symbols kept for profiling (-g does not change the code).  The CPU
# expert pool is ~13% faster than under the old "-O2 -g": 41.0 against 36.2 GB/s, DFlash2 82.4 against 77.3 tok/s
# (RX 9070 XT, Ryzen 7 7800X3D, IQ3_S, 256 tokens, 2026-12-07).
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG")
set(CMAKE_C_FLAGS_RELWITHDEBINFO "-O3 -g -DNDEBUG")

set(GGML_COMMON "${STRATA_ROOT}/include/strata/quant/strata-quant-common.h")   # like Metal: the generated quant header

# The configure check: a machine without the SDK or glslc stops HERE, with the install hint, not 200
# missing-header errors deep in a compile.  find_package(Vulkan) reads VULKAN_SDK / CMAKE_PREFIX_PATH.
# SDKs since 1.3.276 ship the loader in a nested lib/VulkanLoader/lib; teach the finder about it.  A system
# libvulkan (a distribution's package) is found the normal way and this branch never fires there.
if(NOT DEFINED VULKAN_SDK AND DEFINED ENV{VULKAN_SDK})
  set(VULKAN_SDK "$ENV{VULKAN_SDK}")
endif()
if(DEFINED VULKAN_SDK AND EXISTS "${VULKAN_SDK}/lib/VulkanLoader/lib/libvulkan.so")
  set(Vulkan_LIBRARY "${VULKAN_SDK}/lib/VulkanLoader/lib/libvulkan.so" CACHE FILEPATH "Vulkan loader")
endif()
find_package(Vulkan REQUIRED)
# The SDK's tools live in ${VULKAN_SDK}/bin (the installer's layout), which is not on PATH; the package's
# component hints may point there, but the bare find_program needs the directory spelled out.  A system
# glslc (a distro Vulkan package) is found the normal way and the HINTS never fire there.
find_program(GLSLC glslc REQUIRED HINTS "${VULKAN_SDK}/bin" "${VULKAN_SDK}/Bin")
find_program(SPIRV_DIS spirv-dis HINTS "${VULKAN_SDK}/bin" "${VULKAN_SDK}/Bin")   # optional: evidence dumps only
message(STATUS "Strata Vulkan backend: loader ${Vulkan_LIBRARIES}, headers ${Vulkan_INCLUDE_DIRS}, glslc ${GLSLC}")

option(STRATA_ENGINE_STUBS "Back the not-yet-ported engine seams with named aborts.  ON until they are ported." ON)

# ---- the shape a shader fixes at compile time ------------------------------------------------------------
# A few shaders fix the hidden size, the hyper-connection low rank and the expert width at compile time, as their HIP
# twins do (rdna_gr.cu derives the same numbers from kCompiledGeometry).  On a shape other than Flash-Next the
# numbers are read from the selected geometry header once, here, and glslc gets them as -DGEO_*; on Flash-Next
# nothing is added, so the commands and the SPIR-V are the ones the build had before shapes were selectable.
set(STRATA_VK_GEO_DEFS "")
if(_strata_geo_header)
  try_run(_vk_geo_run _vk_geo_compile
          SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/geo_probe.cpp"
          CMAKE_FLAGS "-DINCLUDE_DIRECTORIES=${CMAKE_BINARY_DIR}/strata_geometry;${STRATA_ROOT}/include"
          CXX_STANDARD 20
          COMPILE_OUTPUT_VARIABLE _vk_geo_cout
          RUN_OUTPUT_VARIABLE STRATA_VK_GEO_DEFS)
  if(NOT _vk_geo_compile OR NOT _vk_geo_run EQUAL 0)
    message(FATAL_ERROR "the geometry probe for the shaders did not build or run:\n${_vk_geo_cout}")
  endif()
  message(STATUS "Strata Vulkan shaders: geometry ${_strata_geo_label} (${STRATA_VK_GEO_DEFS})")
endif()

# ---- SPIR-V from GLSL at build time; the generated headers carry the bytes into the runtime ------------
add_subdirectory(shaders)

# ---- the device runtime (Metal's strata_gpu_metal equivalent) -----------------------------------------
add_library(strata_gpu_vulkan STATIC src/gpu/runtime.cpp)
# vulkan_compat FIRST (BEFORE), so the shared files' <cuda_runtime.h> finds the Vulkan mapping, as hip_compat
# is first on HIP and metal_compat on Metal.  The include/ copy of strata/gpu/runtime.hpp is this backend's
# own (the Metal one lives under metal/include and must stay Metal's).
target_include_directories(strata_gpu_vulkan BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_compat)
target_include_directories(strata_gpu_vulkan PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include
                           ${Vulkan_INCLUDE_DIRS})
target_compile_definitions(strata_gpu_vulkan PUBLIC STRATA_GPU_VULKAN=1)
target_link_libraries(strata_gpu_vulkan PUBLIC strata_shaders ${Vulkan_LIBRARIES} Threads::Threads ${CMAKE_DL_LIBS})
# the generated SPIR-V headers must exist before runtime.cpp compiles (an INTERFACE dependency does not
# order compiles on its own)
add_dependencies(strata_gpu_vulkan strata_shader_headers)

# strata-nemochonk on Vulkan (nemochonk/): the NemoChonk-Nano-95B-A7B engine, a program of its own
option(STRATA_VK_NEMOCHONK "Build strata-nemochonk, the NemoChonk engine on Vulkan" OFF)
if(STRATA_VK_NEMOCHONK)
  add_subdirectory(nemochonk)
endif()

find_package(Threads REQUIRED)

# ---- the quant layer (Metal's OWN-2N block, x86 tier on) ------------------------------------------------
# ON by default exactly as Metal since 0.1.63: the CPU expert rows and the requantizers run on Strata's own
# quant layer (src/quant, its x86 AVX2/AVX-512 tiers), bit-exact against ggml-cpu under the oracle test; no
# ggml in the build at all.  A later port may revisit; the first build checks (strata-device, the smoke
# dispatch) need nothing else.
option(STRATA_OWN_CPU_QUANT "CPU expert pool and requantizers on the Strata quant layer instead of ggml-cpu's type traits" ON)
if(NOT STRATA_OWN_CPU_QUANT)
  message(FATAL_ERROR "STRATA_OWN_CPU_QUANT=OFF needs ggml and the ported quant kernels; that is a combination this build does not support yet.  Build with the default (ON).")
endif()
set(STRATA_QUANT_ROOT ${STRATA_ROOT})
set(STRATA_CPU_X86 ON)
include(${STRATA_ROOT}/cmake/backends/quant.cmake)
strata_quant_layer()

# ---- the engine: the shared host sources, UNCHANGED (Metal's STRATA_METAL_HOST_SOURCES list, copied) ----
set(S ${STRATA_ROOT}/src)
set(STRATA_VULKAN_HOST_SOURCES
  ${S}/core/device.cu ${S}/core/pinned.cu ${S}/platform/memory.cpp ${S}/core/graph.cpp ${S}/core/weights.cpp ${S}/core/layout.cpp
  ${S}/core/layer.cpp ${S}/core/session.cpp ${S}/core/expert_source.cpp ${S}/core/remote_experts.cpp ${S}/core/expert_cache.cpp
  ${S}/core/native_head.cpp ${S}/core/native_dense.cpp ${S}/core/verify.cpp ${S}/core/mtp.cpp ${S}/core/dflash2.cpp
  ${S}/core/conversation_snapshot.cpp ${S}/core/conversation_state.cpp ${S}/core/conversation_memory.cpp
  ${S}/core/peer_experts.cpp ${S}/core/arch_defaults.cpp ${S}/core/nv_defaults.cpp ${S}/core/vmm.cpp ${S}/core/conversation_file.cpp
  ${S}/core/shared_kv_pool.cpp ${S}/core/cpu_moe_pool.cpp
  ${S}/kernels/ngram.cpp ${S}/ngram/ple_reader.cpp ${S}/platform/direct_file.cpp ${S}/platform/io_priority.cpp
  ${S}/prefill/prefill.cpp  ${S}/spec/suffix_drafter.cpp ${S}/spec/controller.cpp ${S}/spec/draft_policy.cpp ${S}/spec/draft_source.cpp ${S}/spec/pack_bpe_codec.cpp
  ${S}/kernels/cpu/pool.cpp ${S}/kernels/cpu/expert_layout.cpp ${S}/kernels/cpu/native_expert.cpp
  ${S}/kernels/cpu/hadamard.cpp ${S}/kernels/cpu/tq_cpu.cpp)

# ---- the CPU expert rows (a pool miss must not abort) ----------------------------------------------------
# The pool computes the rows the GPU cache does not hold, and the requantizers run on the CPU.  The main build
# gets them from strata_kernels_cpu (cmake/backends/cpu.cmake's strata_cpu_kernels + strata_cpu_native_experts),
# which this target cannot reuse: those macros hardcode their own library and would duplicate the pool sources
# this list already carries.  The same files, the same per-file ISA flags and the same AVX-VNNI probe are
# applied here; without them the first CPU-share expert aborts by name (e.g. kernels::cpu::q8k_quant_avx2).
if(STRATA_CPU_X86)
  list(APPEND STRATA_VULKAN_HOST_SOURCES
    ${S}/kernels/cpu/expert.cpp ${S}/kernels/cpu/q2_avx2.cpp ${S}/kernels/cpu/q2_avx1.cpp
    ${S}/kernels/cpu/iq_avx512.cpp ${S}/kernels/cpu/iq_avx2.cpp ${S}/kernels/cpu/iq_avx1.cpp
    ${S}/kernels/cpu/kq_avx512.cpp ${S}/kernels/cpu/kq_avx2.cpp ${S}/kernels/cpu/kq_dots_avx2.cpp ${S}/kernels/cpu/kq_avx1.cpp
    ${S}/kernels/cpu/nvfp4_avx512.cpp ${S}/kernels/cpu/nvfp4_avx2.cpp
    ${S}/kernels/cpu/tq_avx2.cpp ${S}/kernels/cpu/tq_avx512.cpp)
else()
  list(APPEND STRATA_VULKAN_HOST_SOURCES ${S}/kernels/cpu/portable.cpp)   # the unsupported() fallbacks
endif()

if(STRATA_WITH_LOOP_BUILD)   # q4_lite only: generate.cpp names the loop adapter's entry points; Vulkan has no loop adapter (Metal's choice)
  list(APPEND STRATA_VULKAN_HOST_SOURCES ${S}/kernels/loop_adapter_stub.cpp)
endif()
if(STRATA_HAVE_Q4S_BUILD)   # cmake/backends/cpu.cmake's Q4S block: the .strata reader, the Q4S CPU rows, zstd (the decoder only)
  list(APPEND STRATA_VULKAN_HOST_SOURCES ${S}/q4lite/q4_moe_cpu.cpp ${S}/q4lite/q4_moe_cpu_rdna23.cpp ${S}/q4lite/q4_file.cpp
       ${S}/artifact/strata_reader.cpp ${S}/kernels/cpu/q4s_cpu.cpp)
  if(STRATA_CPU_X86)
    list(APPEND STRATA_VULKAN_HOST_SOURCES ${S}/q4lite/q4_moe_cpu_rdna23_avx512.cpp ${S}/kernels/cpu/q4s_avx2.cpp)
  endif()
endif()
add_library(strata_vulkan_host STATIC ${STRATA_VULKAN_HOST_SOURCES})
if(STRATA_HAVE_Q4S_BUILD)
  # contraction off, as cpu.cmake: every multiply-add of the CPU rows is the one written (q4_moe_cpu.cpp's scalar expert, bit for bit)
  set_source_files_properties(${S}/q4lite/q4_moe_cpu.cpp ${S}/kernels/cpu/q4s_cpu.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  if(STRATA_CPU_X86)
    set_source_files_properties(${S}/q4lite/q4_moe_cpu_rdna23_avx512.cpp PROPERTIES
      COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512dq;-mavx512vl;-mavx512vnni;-mfma;-mf16c;-ffp-contract=off"
      COMPILE_DEFINITIONS "Q4LITE_HAVE_RDNA23_AVX512=1")
    set_property(SOURCE ${S}/q4lite/q4_moe_cpu_rdna23.cpp ${S}/q4lite/q4_moe_cpu.cpp APPEND PROPERTY
      COMPILE_DEFINITIONS Q4LITE_HAVE_RDNA23_AVX512=1)
    set_source_files_properties(${S}/kernels/cpu/q4s_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
  set(_strata_zstd_dir "${STRATA_ROOT}/third_party/zstd-dec")
  add_library(strata_vk_zstd_dec STATIC
    ${_strata_zstd_dir}/common/debug.c ${_strata_zstd_dir}/common/entropy_common.c ${_strata_zstd_dir}/common/error_private.c
    ${_strata_zstd_dir}/common/fse_decompress.c ${_strata_zstd_dir}/common/xxhash.c ${_strata_zstd_dir}/common/zstd_common.c
    ${_strata_zstd_dir}/decompress/huf_decompress.c ${_strata_zstd_dir}/decompress/zstd_ddict.c
    ${_strata_zstd_dir}/decompress/zstd_decompress.c ${_strata_zstd_dir}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_vk_zstd_dec PUBLIC ${_strata_zstd_dir} ${_strata_zstd_dir}/common ${_strata_zstd_dir}/decompress)
  target_compile_definitions(strata_vk_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  target_include_directories(strata_vulkan_host PUBLIC ${S}/q4lite)
  target_link_libraries(strata_vulkan_host PUBLIC strata_vk_zstd_dec)
endif()
set_source_files_properties(${S}/core/device.cu ${S}/core/pinned.cu PROPERTIES LANGUAGE CXX)

target_include_directories(strata_vulkan_host BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_compat)
target_include_directories(strata_vulkan_host PUBLIC ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/include
                           ${S}/core ${STRATA_ROOT}/third_party/ggml)
target_compile_definitions(strata_vulkan_host PUBLIC STRATA_NATIVE_EXPERTS=1 STRATA_HAVE_DFLASH2=1
                           STRATA_OWN_CPU_QUANT=1 STRATA_VERSION="${STRATA_VERSION}-vulkan")
target_compile_options(strata_vulkan_host PRIVATE -Wno-unused-parameter -Wno-deprecated-declarations)
target_link_libraries(strata_vulkan_host PUBLIC strata_gpu_vulkan strata_quant)

# the CPU kernel files' per-file ISA flags (only those files bet on the feature set; the pool and the probe run
# on any x86-64 and the engine picks a kernel at run time, cpu_avx512_ok)
if(STRATA_CPU_X86)
  if(MSVC)
    set_source_files_properties(${S}/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(${S}/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${S}/kernels/cpu/iq_avx512.cpp ${S}/kernels/cpu/nvfp4_avx512.cpp
                                ${S}/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    set_source_files_properties(${S}/kernels/cpu/iq_avx2.cpp ${S}/kernels/cpu/kq_avx2.cpp ${S}/kernels/cpu/kq_dots_avx2.cpp
                                ${S}/kernels/cpu/nvfp4_avx2.cpp ${S}/kernels/cpu/tq_avx2.cpp
                                PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(${S}/kernels/cpu/kq_avx1.cpp ${S}/kernels/cpu/q2_avx1.cpp
                                ${S}/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
  else()
    set_source_files_properties(${S}/kernels/cpu/expert.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
    set_source_files_properties(${S}/kernels/cpu/iq_avx512.cpp ${S}/kernels/cpu/nvfp4_avx512.cpp PROPERTIES
                                COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx512vpopcntdq;-mbmi2;-mf16c;-mfma")
    set_source_files_properties(${S}/kernels/cpu/kq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    set_source_files_properties(${S}/kernels/cpu/q2_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(${S}/kernels/cpu/iq_avx2.cpp ${S}/kernels/cpu/kq_avx2.cpp ${S}/kernels/cpu/kq_dots_avx2.cpp
                                ${S}/kernels/cpu/nvfp4_avx2.cpp ${S}/kernels/cpu/tq_avx2.cpp
                                PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(${S}/kernels/cpu/tq_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512vnni;-mavx512vbmi;-mavx2;-mfma;-mf16c")
    set_source_files_properties(${S}/kernels/cpu/kq_avx1.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    set_source_files_properties(${S}/kernels/cpu/q2_avx1.cpp ${S}/kernels/cpu/iq_avx1.cpp PROPERTIES COMPILE_OPTIONS
                                "-msse4.2;-mavx;-mno-avx2;-mno-fma;-mno-f16c")
  endif()
  # AVX-VNNI: the AVX-2 files' vpdpwssd/vpdpbusd copies, behind cpu_avxvnni_ok() (the probe is cpu.cmake's)
  include(CheckCXXSourceCompiles)
  if(MSVC)
    set(CMAKE_REQUIRED_FLAGS "/arch:AVX2")
  else()
    set(CMAKE_REQUIRED_FLAGS "-mavx2 -mfma -mf16c")
  endif()
  check_cxx_source_compiles([=[
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("avxvnni")))
#endif
static __m256i dots(__m256i a, __m256i b) { return _mm256_dpbusd_avx_epi32(_mm256_dpwssd_avx_epi32(a, a, b), a, b); }
int main() {
    volatile int x = 1;
    return _mm256_extract_epi32(dots(_mm256_set1_epi32(x), _mm256_set1_epi32(x)), 0) == 0;
}
]=] STRATA_HAVE_AVXVNNI_INTRINSICS)
  unset(CMAKE_REQUIRED_FLAGS)
  if(STRATA_HAVE_AVXVNNI_INTRINSICS)
    set(_strata_avxvnni STRATA_AVXVNNI=1)
  else()
    set(_strata_avxvnni STRATA_AVXVNNI=0)
  endif()
  set_property(SOURCE ${S}/kernels/cpu/q2_avx2.cpp ${S}/kernels/cpu/iq_avx2.cpp APPEND PROPERTY
               COMPILE_DEFINITIONS ${_strata_avxvnni})
  if(STRATA_ISA_FLOOR STREQUAL "avx")
    target_compile_definitions(strata_vulkan_host PRIVATE STRATA_ISA_FLOOR_AVX=1)
  elseif(STRATA_ISA_FLOOR STREQUAL "none")
    target_compile_definitions(strata_vulkan_host PRIVATE STRATA_ISA_FLOOR_NONE=1)
  endif()
endif()

# ---- the kernel library (Metal's src/engine/ split): the stub layer until the seams are ported -----------
# src/engine/*.cpp holds the stub machinery (missing.cpp) and the Vulkan dispatch of each
# engine entry point.  The named-abort set for every engine symbol the link still misses is generated by
# tools/gen_stubs.py from GNU ld's own error words (the loop lives in the TOOL, not the build, so a release
# tree without Python still builds from the committed snapshots src/engine/stubs_*.inc).
file(GLOB STRATA_VULKAN_ENGINE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/engine/*.cpp)

set(STRATA_STUB_INC "${CMAKE_CURRENT_BINARY_DIR}/generated/strata_missing_stubs.inc")
set(STRATA_STUB_NAMES_INC "${CMAKE_CURRENT_BINARY_DIR}/generated/strata_stub_names.inc")
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(GLOB STRATA_VULKAN_STUB_INCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/stubs_*.inc")
set(_stub_body "// Concatenated from engine/vulkan/src/engine/stubs_*.inc by CMake.\n")
set(_names_body "// Concatenated from engine/vulkan/src/engine/names_*.inc by CMake.\n")
file(GLOB STRATA_VULKAN_NAME_INCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/names_*.inc")
foreach(f ${STRATA_VULKAN_STUB_INCS})
  file(READ ${f} _stub_chunk)
  string(APPEND _stub_body "${_stub_chunk}\n")
endforeach()
foreach(f ${STRATA_VULKAN_NAME_INCS})
  file(READ ${f} _names_chunk)
  string(APPEND _names_body "${_names_chunk}\n")
endforeach()
file(WRITE ${STRATA_STUB_INC} "${_stub_body}")
file(WRITE ${STRATA_STUB_NAMES_INC} "${_names_body}")

add_library(strata_vulkan_kernels STATIC ${STRATA_VULKAN_ENGINE_SOURCES})
target_include_directories(strata_vulkan_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_BINARY_DIR}/generated
                           ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include ${STRATA_ROOT}/third_party/ggml)
target_compile_definitions(strata_vulkan_kernels PRIVATE STRATA_GGML_COMMON_DEFAULT="${GGML_COMMON}")
if(STRATA_ENGINE_STUBS)
  target_compile_definitions(strata_vulkan_kernels PRIVATE STRATA_ENGINE_STUBS=1)
endif()
target_link_libraries(strata_vulkan_kernels PUBLIC strata_vulkan_host)

# ---- the binaries (Metal's: `strata` is generate.cpp over the engine libraries) -------------------------
add_executable(strata ${S}/program/generate.cpp)
target_link_libraries(strata PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
set_target_properties(strata PROPERTIES
  BUILD_WITH_INSTALL_RPATH TRUE
  INSTALL_RPATH "$ORIGIN:$ORIGIN/lib:$ORIGIN/../lib:$ORIGIN/../lib64")

# strata-device: the device report and the arena selftest (the first device check).  The HIP/CUDA builds get it from
# cmake/strata_gpu_engine.cmake, which this standalone project does not share; the same two files here.
add_executable(strata-device ${S}/core/device_main.cpp)
target_include_directories(strata-device PRIVATE ${STRATA_ROOT}/include)
target_link_libraries(strata-device PRIVATE strata_vulkan_host strata_gpu_vulkan)

# ---- the tests ----------------------------------------------------------------------------------------
# Vulkan's own CPU tests (no device, no model, no render node - a machine with no GPU): the device-selection
# rules' table, the named-stub registry, the embedded shader set's static contract, the i-quant host policy.
foreach(t vulkan_selection_cpu_test vulkan_stub_cpu_test vulkan_shaders_cpu_test vk_iq_policy_test)
  add_executable(${t} tests/${t}.cpp)
  target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
  target_link_libraries(${t} PRIVATE strata_vulkan_kernels strata_vulkan_host)
  add_test(NAME ${t} COMMAND ${t})
endforeach()

# The device tests: they SKIP with code 77 where there is no render node, so ctest on a
# device-less runner stays green and a run on a real card (or in a container) turns them into the real gate.
add_executable(vk-smoke tests/vk_smoke.cpp)
target_include_directories(vk-smoke PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-smoke PRIVATE strata_vulkan_host strata_gpu_vulkan)
add_test(NAME vk_smoke COMMAND vk-smoke)
set_tests_properties(vk_smoke PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

add_executable(vulkan_runtime_test tests/vulkan_runtime_test.cpp)
target_include_directories(vulkan_runtime_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vulkan_runtime_test PRIVATE strata_vulkan_host strata_gpu_vulkan)
add_test(NAME vulkan_runtime_test COMMAND vulkan_runtime_test)
set_tests_properties(vulkan_runtime_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The weight-staging seams: the engine's own copy/fetch/cvec host functions on the device,
# the doorbell variants really waited on by a CPU poke after submit.  The engine link triple, as `strata`.
add_executable(vk-staging tests/vk_staging_test.cpp)
target_include_directories(vk-staging PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-staging PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_staging_test COMMAND vk-staging)
set_tests_properties(vk_staging_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The i-quant dots: shaders/iq_dots.comp against the stored CUDA digests of
# src/split/tools/qdot_golden.txt (inputs redrawn from the file's seeds), Q2_0 against a host transcription
# of iq_kernels.cu:90-108.  Bit-exactness is the gate; without a render node the test skips (77).
add_executable(vk-qdot tests/vk_qdot_test.cpp)
target_include_directories(vk-qdot PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-qdot PRIVATE strata_vulkan_host strata_gpu_vulkan)
add_test(NAME vk_qdot_test COMMAND vk-qdot)
set_tests_properties(vk_qdot_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The grouped expert path: engine/experts.cpp's native_expert_grouped - iq_gu, swiglu_q8_1 and
# iq_down - for every gate/up x down pair the flagship pack carries, against a host transcription of
# iq_kernels.cu's canonical path.  Gate/up and down bitwise, the SwiGLU/q8_1 stage measured block by block.
# Links the engine's kernel library (the host seam is the test's entry point), as vk-staging does.
add_executable(vk-grouped tests/vk_grouped_test.cpp)
target_include_directories(vk-grouped PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-grouped PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_grouped_test COMMAND vk-grouped)
set_tests_properties(vk_grouped_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# The token embedding: engine/embed.cpp's iq_embed_rows / iq_dequant_f32 / embed_type_supported
# for Q6_K and BF16, against a host transcription of iq_kernels.cu's dq_q6_k / dq_bf16, with the table in VRAM
# and in pinned host memory (NativeEmbed's two placements) and via an interior row pointer (gather_one).
add_executable(vk-embed tests/vk_embed_test.cpp)
target_include_directories(vk-embed PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-embed PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_embed_test COMMAND vk-embed)
set_tests_properties(vk_embed_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The dense GEMV: engine/mmvq.cpp's native_quantize_q8_1 and single-column native_mmvq
# for the pack's six dense/shared-expert formats - q8_1 blocks bit-exact, output rows bitwise against a host
# transcription of the same order, and the row inside the relative-L1 bound the CUDA parity test uses.
add_executable(vk-mmvq tests/vk_mmvq_test.cpp)
target_include_directories(vk-mmvq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-mmvq PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_mmvq_test COMMAND vk-mmvq)

# The scalar + RMS-norm pass: engine/elementwise.cpp against a host transcription of the CUDA
# kernels - scale/add/broadcast bitwise, silu in float64, and both of native_qsa.cu's block sizes.
add_executable(vk-elementwise tests/vk_elementwise_test.cpp)
target_include_directories(vk-elementwise PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-elementwise PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_elementwise_test COMMAND vk-elementwise)
set_tests_properties(vk_elementwise_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The rotations: engine/rope.cpp against host transcriptions - the table rotation bitwise, the
# analytic path bounded and then bitwise again with STRATA_ROPE_TABLE=1, plus the fused QSA k-norm + rotation.
add_executable(vk-rope tests/vk_rope_test.cpp)
target_include_directories(vk-rope PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-rope PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_rope_test COMMAND vk-rope)
set_tests_properties(vk_rope_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
set_tests_properties(vk_mmvq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

# The int8 KV cache: engine/kv_q8.cpp's append writer and gather reader, bitwise against
# a host transcription of kv_q8.cu; append and gather stay separate dispatches and are replayed through a graph
# (the chiplet-coherence trap), and the digest line is the cross-card comparison (run it on two cards).
add_executable(vk-kv tests/vk_kv_test.cpp)
target_include_directories(vk-kv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-kv PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_kv_test COMMAND vk-kv)
set_tests_properties(vk_kv_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The QSA decode chain: the sliding window, the indexer's double scores, the two output
# gates and the indexer's norm+rope+pooling append, against host transcriptions of their CUDA kernels.  The
# attention step is tested in this binary too.
add_executable(vk-qsa tests/vk_qsa_test.cpp)
target_include_directories(vk-qsa PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-qsa PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_qsa_test COMMAND vk-qsa)
set_tests_properties(vk_qsa_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The GDN gate: the three fused kernels (conv+L2, alpha/beta, state+norm) at the pack's geometry against
# host transcriptions, with a two-step state sequence.
add_executable(vk-gdn tests/vk_gdn_test.cpp)
target_include_directories(vk-gdn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-gdn PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_gdn_test COMMAND vk-gdn)
set_tests_properties(vk_gdn_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The hyper-connection gate: the unfused native chain (per-row norm, BF16 MMVF, down-siLU, pre-gated,
# post) at 2560/4/320.  The MMVF is judged bitwise against a float32 host simulation of its own order; the
# chain against gr_parity's float64 reference at its 1e-4 bound.
add_executable(vk-gr tests/vk_gr_test.cpp)
target_include_directories(vk-gr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-gr PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_gr_test COMMAND vk-gr)
set_tests_properties(vk_gr_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The PLE gate: the pinned postops (three per-stream norms, the signed-sqrt gate, the conv) at 2560/4/320, the
# block's plumbing and its legacy value projection, the history shift and the IQ4_NL table rows.
add_executable(vk-ple tests/vk_ple_test.cpp)
target_include_directories(vk-ple PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-ple PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_ple_test COMMAND vk-ple)
set_tests_properties(vk_ple_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The MoE gate: the 512/10 router (exact ids, including the all-equal tie case), the combine's two arithmetics,
# the shared expert's native composition (bitwise against the same seams) and the mapped doorbell.
add_executable(vk-moe tests/vk_moe_test.cpp)
target_include_directories(vk-moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-moe PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_moe_test COMMAND vk-moe)
set_tests_properties(vk_moe_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The sampler/head gate: the greedy pick's tie/NaN/-inf/penalty/bias rules and the head's Q5_K read.
add_executable(vk-sampler tests/vk_sampler_test.cpp)
target_include_directories(vk-sampler PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-sampler PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_sampler_test COMMAND vk-sampler)
set_tests_properties(vk_sampler_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The expert-cache hit gate: the two Q8_0 quantizers bitwise, the S2 rows against a float64 transcription at
# the real blob geometry, the device-count guard and the hit select/add bookkeeping.
# the DFlash2 drafter's kernels (src/engine/df2.cpp) against host transcriptions of kernels/cuda/dflash2.cu
add_executable(vk-df2 tests/vk_df2_test.cpp)
target_include_directories(vk-df2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-df2 PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_df2_test COMMAND vk-df2)
set_tests_properties(vk_df2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 600)

add_executable(vk-s2 tests/vk_s2_test.cpp)
target_include_directories(vk-s2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-s2 PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_s2_test COMMAND vk-s2)
set_tests_properties(vk_s2_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: the prompt chunk's conversions, copies, gathers and the Q2 blob dequantizer, each against
# its own host transcription; the two FP16 rules must be observably different.
add_executable(vk-prefill tests/vk_prefill_test.cpp)
target_include_directories(vk-prefill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-prefill PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_prefill_test COMMAND vk-prefill)
set_tests_properties(vk_prefill_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: the prompt GEMM seam (prefill::Gemm), per element against a float64 reference with the
# tile edges, the strides, beta and the policy answers.
add_executable(vk-gemm tests/vk_gemm_test.cpp)
target_include_directories(vk-gemm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-gemm PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_gemm_test COMMAND vk-gemm)
set_tests_properties(vk_gemm_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
# the same cases with the matrix-core FP16 product (pf_gemm_cm) switched off: pf_gemm on a card that has one
add_test(NAME vk_gemm_test_nocm COMMAND vk-gemm)
set_tests_properties(vk_gemm_test_nocm PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300 ENVIRONMENT "STRATA_VK_GEMM_CM=0")

# The prompt path: the batched hyper-connection (broadcast, per-stream norm, SiLU, gated mean, write).
add_executable(vk-pgr tests/vk_prefill_gr_test.cpp)
target_include_directories(vk-pgr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-pgr PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_prefill_gr_test COMMAND vk-pgr)
set_tests_properties(vk_prefill_gr_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: native GGUF blocks -> BF16 for the six dense formats, and Gemm::native on top of it.
add_executable(vk-dequant tests/vk_dequant_test.cpp)
target_include_directories(vk-dequant PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-dequant PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_dequant_test COMMAND vk-dequant)
set_tests_properties(vk_dequant_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: the GDN layer's chunk kernels (gates, conv, history, q/k L2).
add_executable(vk-pgdn tests/vk_prefill_gdn_test.cpp)
target_include_directories(vk-pgdn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-pgdn PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_prefill_gdn_test COMMAND vk-pgdn)
set_tests_properties(vk_prefill_gdn_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: an IQ pack's expert blocks to FP16 (the prompt's expert dequantizer), against llama.cpp's own formulas.
add_executable(vk-iqdeq tests/vk_iqdeq_test.cpp)
target_include_directories(vk-iqdeq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-iqdeq PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_iqdeq_test COMMAND vk-iqdeq)
set_tests_properties(vk_iqdeq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The prompt path: the prompt's selection (block scores + the weighted radix top-k).
add_executable(vk-qblock tests/vk_qblock_test.cpp)
target_include_directories(vk-qblock PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-qblock PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_qblock_test COMMAND vk-qblock)
set_tests_properties(vk_qblock_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The verify window's small kernels (bitwise copies and gathers).
add_executable(vk-vwsmall tests/vk_vwsmall_test.cpp)
target_include_directories(vk-vwsmall PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-vwsmall PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_vwsmall_test COMMAND vk-vwsmall)
set_tests_properties(vk_vwsmall_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The verify window's measurement tool (NOT a ctest case): does a shader read a live host write through the mapped import?  Its copy
# arm passes on both cards; its spin arm is inconclusive, so it is built and run by hand
# rather than registered - an inconclusive probe must not make the battery red or green.
add_executable(vk-hostmap tests/vk_hostmap_test.cpp)
target_include_directories(vk-hostmap PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-hostmap PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)

# strata-device --selftest exercises the arena on the device; like the HIP build's device selftest it is a
# REQUIRED test there, here it skips (77) without a render node so a device-less runner passes.
add_test(NAME vulkan_device_selftest COMMAND strata-device --selftest)
set_tests_properties(vulkan_device_selftest PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The cheapest check, GPU or no GPU: nothing SHIPPED may link or name a ROCm library. The executables are the
# shipped binaries; the static archives cannot carry NEEDED entries and are checked by their link products.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  add_test(NAME no_kfd_libs
    COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/tools/check_no_rocm_libs.py
            $<TARGET_FILE:strata> $<TARGET_FILE:strata-device> $<TARGET_FILE:vk-smoke>)
endif()

# The stub layer's regeneration loop, kept in the tool so the build stays python-free:
#   ninja -C build-vulkan strata 2> link.log        # the failing link IS the demand list
#   python3 engine/vulkan/tools/gen_stubs.py --link-log link.log --src-dir engine/vulkan
#   ninja -C build-vulkan strata                    # links against the regenerated set
# tools/ld_crosscheck.py (dev-time) proves the committed stub set covers exactly this binary's ld demand list.

# bench/: GPU timings at the engine's shapes (not tests; nothing checks a number)
add_executable(vk-bench-mmvq bench/vk_bench_mmvq.cpp)
target_include_directories(vk-bench-mmvq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-mmvq PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
# kv_stream_parity.cpp (the CUDA/HIP test, through vulkan_compat's cuda_runtime.h): streamed against resident K/V, bitwise
add_executable(vk-kv-stream ${STRATA_ROOT}/src/kernels/kv_stream_parity.cpp)
target_compile_definitions(vk-kv-stream PRIVATE KV_PARITY_NO_Q4=1)
target_include_directories(vk-kv-stream PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include ${CMAKE_CURRENT_SOURCE_DIR}/vulkan_compat)
target_link_libraries(vk-kv-stream PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_executable(vk-bench-gr bench/vk_bench_gr.cpp)
target_include_directories(vk-bench-gr PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-gr PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_executable(vk-bench-grmix bench/vk_bench_grmix.cpp)
target_include_directories(vk-bench-grmix PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-grmix PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_executable(vk-bench-experts bench/vk_bench_experts.cpp)
target_include_directories(vk-bench-experts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-experts PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
if(STRATA_HAVE_Q4S_BUILD)
  add_executable(vk-bench-q4s bench/vk_bench_q4s.cpp)
  target_include_directories(vk-bench-q4s PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
  target_link_libraries(vk-bench-q4s PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
endif()
add_executable(vk-bench-fused bench/vk_bench_fused.cpp)
target_include_directories(vk-bench-fused PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-fused PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_executable(vk-bench-copy bench/vk_bench_copy.cpp)
target_include_directories(vk-bench-copy PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-copy PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_executable(vk-bench-dispatch bench/vk_bench_dispatch.cpp)
target_include_directories(vk-bench-dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-bench-dispatch PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)

# The verify window's CPU/GPU hand-off (doorbell ring -> CPU raises a flag -> the GPU waits for it), eager and as a
# replayed graph: GPU-side waits in device-uncached memory, host callbacks otherwise.
# The prompt's int8 expert tiles (iq_mmq.comp) against the grouped kernels, within a bound (not bits).
add_executable(vk-mmq tests/vk_mmq_test.cpp)
target_include_directories(vk-mmq PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-mmq PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_mmq_test COMMAND vk-mmq)
set_tests_properties(vk_mmq_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
# the prompt path's fused experts (fused_native.cpp) against the host-grouped walk's kernels, bit for bit
add_executable(vk-fused tests/vk_fused_test.cpp)
target_include_directories(vk-fused PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-fused PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_fused_test COMMAND vk-fused)
set_tests_properties(vk_fused_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# The device's cooperative matrices (cm_probe.comp): the accumulator order the prompt kernels read, and exact products.
add_executable(vk-coopmat tests/vk_coopmat_test.cpp)
target_include_directories(vk-coopmat PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-coopmat PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_coopmat_test COMMAND vk-coopmat)
set_tests_properties(vk_coopmat_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)

add_executable(vk-handoff tests/vk_handoff_test.cpp)
target_include_directories(vk-handoff PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-handoff PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_handoff_test COMMAND vk-handoff)
set_tests_properties(vk_handoff_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)

# two cards in one process, as a layer split uses them (skips where fewer than two are visible)
add_executable(vk-multigpu tests/vk_multigpu_test.cpp)
target_include_directories(vk-multigpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${STRATA_ROOT}/include)
target_link_libraries(vk-multigpu PRIVATE strata_vulkan_kernels strata_vulkan_host strata_vulkan_kernels)
add_test(NAME vk_multigpu_test COMMAND vk-multigpu)
set_tests_properties(vk_multigpu_test PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
