# engine/vulkan/nemochonk/CMakeLists.txt - strata-nemochonk on Vulkan (ncvk): the NemoChonk-Nano-95B-A7B engine for AMD Radeon cards under
# Mesa RADV, a port of the SYCL engine (engine/src/nemochonk/sycl/ncsy).  Built when STRATA_VK_NEMOCHONK is ON; the `strata` binary and
# its runtime are not touched (this program links its own build of src/gpu/runtime.cpp, with the nc shaders registered and the 8- / 16-bit
# storage features on).
set(_nc_shaders nc_s8r nc_bf16m1 nc_grouped nc_fwht nc_multi nc_moe_prep nc_elem nc_norm nc_embed nc_gdp nc_dsa_attn nc_dsa_dec nc_dsa_idx nc_route nc_copy nc_multi2 nc_moe_vprep nc_mtp nc_vis_el nc_wait nc_cand)
set(_nc_gemv_codes 2 3 4 5 6 7 8 9 16 17)
set(_nc_gen "${CMAKE_CURRENT_BINARY_DIR}/generated")
set(_nc_common "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nc_common.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/shaders/nc_mm_fetch.glsl")
set(_nc_hdrs "")
function(_nc_shader oname src defs)
  set(spv "${_nc_gen}/${oname}.spv")
  set(hdr "${_nc_gen}/${oname}_spv.h")
  add_custom_command(
    OUTPUT ${spv} ${hdr}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${_nc_gen}"
    COMMAND ${GLSLC} ${defs} "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src}.comp" -O --target-env=vulkan1.2 -o "${spv}"
    COMMAND ${CMAKE_COMMAND} -DSPV=${spv} -DHDR=${hdr} -DNAME=${oname} -DSPIRVDIS=${SPIRV_DIS}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/../shaders/embed_spv.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/${src}.comp" ${_nc_common}
    COMMENT "glslc nemochonk/${src}.comp (${oname})"
    VERBATIM)
  set(_nc_hdrs ${_nc_hdrs} ${hdr} PARENT_SCOPE)
endfunction()
foreach(s ${_nc_shaders})
  _nc_shader(${s} ${s} "")
endforeach()
foreach(c ${_nc_gemv_codes})
  _nc_shader(nc_gemv_${c} nc_gemv "-DCODE=${c}")
endforeach()
# the matrix-core products of the prompt (nc_mm.comp): dense S8R / BF16, grouped experts E8P / S3_K / MXFP4
foreach(c 16 30)
  _nc_shader(nc_mm_d${c} nc_mm "-DWCODE=${c};-DGROUPED=0")
endforeach()
foreach(c 3 7 9)
  _nc_shader(nc_mm_g${c} nc_mm "-DWCODE=${c};-DGROUPED=1")
  _nc_shader(nc_mm_g${c}_r16 nc_mm "-DWCODE=${c};-DGROUPED=1;-DROWS_T=16")
  _nc_shader(nc_mm_g${c}_r32 nc_mm "-DWCODE=${c};-DGROUPED=1;-DROWS_T=32")
endforeach()
# the same on a card without float16 matrices, in FP16 dot2 (nc_mm_d2.comp, VK_VALVE_shader_mixed_float_dot_product: RDNA2)
foreach(c 16 30)
  _nc_shader(nc_mm_d2_d${c} nc_mm_d2 "-DWCODE=${c};-DGROUPED=0")
endforeach()
foreach(c 3 7 9)
  _nc_shader(nc_mm_d2_g${c} nc_mm_d2 "-DWCODE=${c};-DGROUPED=1")
endforeach()
# the decode step's trunk GEMVs (nc_gemv1.comp): S8R / BF16, R rows a subgroup
foreach(c 16 30)
  foreach(r 1 2 4)
    _nc_shader(nc_g1_${c}_r${r} nc_gemv1 "-DGCODE=${c};-DGR=${r}")
    _nc_shader(nc_g1f_${c}_r${r} nc_gemv1 "-DGCODE=${c};-DGR=${r};-DGFWHT=1")
    _nc_shader(nc_g1fr_${c}_r${r} nc_gemv1 "-DGCODE=${c};-DGR=${r};-DGFWHT=1;-DGRELU=1")
    # 4 steps of loads in flight a subgroup (RDNA2)
    _nc_shader(nc_g1_${c}_r${r}_u4 nc_gemv1 "-DGCODE=${c};-DGR=${r};-DGU=4")
    _nc_shader(nc_g1f_${c}_r${r}_u4 nc_gemv1 "-DGCODE=${c};-DGR=${r};-DGFWHT=1;-DGU=4")
    _nc_shader(nc_g1fr_${c}_r${r}_u4 nc_gemv1 "-DGCODE=${c};-DGR=${r};-DGFWHT=1;-DGRELU=1;-DGU=4")
  endforeach()
endforeach()
# the expert product with k split over the workgroup (w2)
_nc_shader(nc_multi2_ks nc_multi2 "-DKSPLIT=1")
# a verify window (speculative decoding): the trunk products over 2..8 rows, the GDP mixer with its history, the expert combine per token
foreach(c 16 30)
  foreach(m 2 3 4 5 6 7 8)
    _nc_shader(nc_g1m_${c}_m${m} nc_gemv1m "-DGCODE=${c};-DGM=${m}")
    foreach(r 2 4 8)
      _nc_shader(nc_g1m_${c}_m${m}_r${r} nc_gemv1m "-DGCODE=${c};-DGM=${m};-DGR=${r}")
    endforeach()
  endforeach()
endforeach()
_nc_shader(nc_gdp_h nc_gdp "-DGHIST=1")
_nc_shader(nc_g1rot nc_g1rot "")
_nc_shader(nc_g1rot_r nc_g1rot "-DGRELU=1")
_nc_shader(nc_norm_r nc_norm "-DNROWS=1")
_nc_shader(nc_dsa_dec_r nc_dsa_dec "-DROWS=1")
# the prompt's indexer scores, a key read once per 8 tokens
_nc_shader(nc_dsa_idx_t nc_dsa_idx "-DIDX_TILE=1")
# a verify window's experts grouped by expert: one slab read for up to 4 tokens
_nc_shader(nc_moe_vdedup nc_moe_vdedup "")
_nc_shader(nc_dsa_attn_h2 nc_dsa_attnh "-DHG=2")
_nc_shader(nc_dsa_attn_h4 nc_dsa_attnh "-DHG=4")
# the prompt attention and mixer on the matrix cores
_nc_shader(nc_dsa_attn_cm nc_dsa_attn_cm "")
_nc_shader(nc_dsa_idx_cm nc_dsa_idx_cm "")
_nc_shader(nc_dsa_topk nc_dsa_topk "")
_nc_shader(nc_gdp_wy1 nc_gdp_wy "-DSTAGE=1")
_nc_shader(nc_gdp_wy2 nc_gdp_wy "-DSTAGE=2")
_nc_shader(nc_multi2t nc_multi2t "")
_nc_shader(nc_multi2t_ks nc_multi2t "-DKSPLIT=1")
_nc_shader(nc_multi2t_n2 nc_multi2t "-DNTOK=2")
_nc_shader(nc_multi2t_ks_n2 nc_multi2t "-DKSPLIT=1;-DNTOK=2")
_nc_shader(nc_multi2t_n1 nc_multi2t "-DNTOK=1")
_nc_shader(nc_multi2t_ks_n1 nc_multi2t "-DKSPLIT=1;-DNTOK=1")
# a LOSSY verify window (NCVK_WIN_LOSSY=1 / --dmtp5-lossy): the S8R trunk products over 2..8 rows with int8 activations (dot4)
_nc_shader(nc_q8x nc_q8x "")
foreach(m 2 3 4 5 6 7 8)
  foreach(r 1 2 4)
    _nc_shader(nc_g1q_m${m}_r${r} nc_gemv1q "-DGM=${m};-DGR=${r}")
  endforeach()
endforeach()
# the picture encoder's attention, its scores in FP16 pairs on a card with VK_VALVE_shader_mixed_float_dot_product
_nc_shader(nc_vis_attn nc_vis_attn "-DD2=0")
_nc_shader(nc_vis_attn_d2 nc_vis_attn "-DD2=1")
add_custom_target(ncvk_shader_headers DEPENDS ${_nc_hdrs})

find_package(Threads REQUIRED)
# the runtime again, with the nc shaders in its registry
add_library(strata_gpu_vulkan_nc STATIC ${CMAKE_CURRENT_SOURCE_DIR}/../src/gpu/runtime.cpp)
target_include_directories(strata_gpu_vulkan_nc BEFORE PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../vulkan_compat)
target_include_directories(strata_gpu_vulkan_nc PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../include ${STRATA_ROOT}/include ${Vulkan_INCLUDE_DIRS})
target_include_directories(strata_gpu_vulkan_nc PRIVATE ${_nc_gen} ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_definitions(strata_gpu_vulkan_nc PUBLIC STRATA_GPU_VULKAN=1 STRATA_VK_NEMOCHONK=1)
target_link_libraries(strata_gpu_vulkan_nc PUBLIC strata_shaders ${Vulkan_LIBRARIES} Threads::Threads ${CMAKE_DL_LIBS})
add_dependencies(strata_gpu_vulkan_nc strata_shader_headers ncvk_shader_headers)

# the bundled zstd decoder (the pack manifest, Section 0, is a zstd frame)
set(_zd "${STRATA_ROOT}/third_party/zstd-dec")
add_library(ncvk_zstd STATIC
  ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
  ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
  ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
target_include_directories(ncvk_zstd PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
target_compile_definitions(ncvk_zstd PRIVATE ZSTD_DISABLE_ASM=1)

add_executable(strata-nemochonk ncvk_main.cpp ncvk_engine.cpp ncvk_moe.cpp ncvk_dma.cpp ncvk_kernels.cpp ncvk_serve.cpp ncvk_spec.cpp ncvk_spec_cmd.cpp ncvk_mtp.cpp ncvk_vision.cpp ncvk_vision_gpu.cpp
               ${STRATA_ROOT}/src/nemochonk/ncx/ncx_vision_cpu.cpp ${STRATA_ROOT}/src/nemochonk/ncx/ncx_vision_img.cpp
               ${STRATA_ROOT}/src/nemochonk/ncx/ncx_pack.cpp)
target_include_directories(strata-nemochonk PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${STRATA_ROOT}/src/nemochonk/ncx ${STRATA_ROOT}/third_party/stb)
target_link_libraries(strata-nemochonk PRIVATE strata_gpu_vulkan_nc ncvk_zstd)
set_target_properties(strata-nemochonk PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
# --version says the engine version of the repo (engine/CMakeLists.txt, read as STRATA_VERSION one folder up), as the strata program does
target_compile_definitions(strata-nemochonk PRIVATE NCVK_VERSION="${STRATA_VERSION}")
