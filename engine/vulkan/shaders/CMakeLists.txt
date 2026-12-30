# engine/vulkan/shaders/CMakeLists.txt - GLSL -> SPIR-V at build time, the bytes embedded in a header.
#
# Why build-time and not run-time (vkCreateShaderModule from text): glslc is a build dependency either way for
# the configure check, an offline build must not need a driver, and an error at build time is worth ten
# run-time failures in CI.  Upstream ggml-vulkan compiles at run time with a build-time fallback; Strata's
# rule: build-time only, the configure check fails with "install the Vulkan SDK (glslc)" otherwise.
#
# Each shader becomes generated/<name>_spv.h with one `alignas(16) static const unsigned char <name>_spv[]`
# array and `<name>_spv_len`.  The runtime reads the module's requiredSubgroupSize metadata by parsing the
# SPIR-V words directly (OpExecutionMode SubgroupSize), so no SPIRV-Tools linkage is needed at run time;
# spirv-dis, when present, is used only to dump human-readable SPIR-V into the evidence folder.
#
# Subgroup sizing: this SDK's glslc GLSL front-end CANNOT declare requiredSubgroupSize (verified:
# "no such layout identifier"), so the HOST pins it: vkCreateComputePipelines carries a
# VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT for the reduce-width-sensitive kernels.  RDNA1-3
# report min 32 / max 64; RDNA4 32/32 (upstream #34236).  The runtime refuses a pipeline whose pinned size
# the device cannot honour (it does NOT silently run with a different one - a reduce with the wrong width is
# exactly the "no warning" bug class), and every reduce kernel's workgroup size is 32, which caps any
# subgroup at 32 by the Vulkan model as well.
#
# Variant selection (dot product): the two GEMVs compile twice, once generic (scalar per-quant dot)
# and once with -DSTRATA_DOT4_HW=1 (one u32 load per four quants, exact packed dot via sign-extended byte
# products).  The runtime picks the variant AT PIPELINE CREATION from device ext/limit probing
# (VK_KHR_shader_integer_dot_product + VkPhysicalDeviceShaderIntegerDotProductProperties), never by a run-time
# branch, and records the choice in the device report.  A device without the extension gets the generic module -
# same numerics (the parity test pins them), different speed.
#
# The smoke set: poison fill, Q8_0 GEMV (the smoke test's GEMV kernel), Q8_1 GEMV,
# warp-subgroup reduce, sampler (shared-reduction variant, the LDS capacity test), moe-sum.
# Then the weight-staging copies: the i32 handoff copy with its unless / wait-doorbell
# flags, the f32 handoff copy with its or-zero flag, and the verify-window row copy.

set(STRATA_SHADER_SOURCES
  poison_fill.comp
  gemv_q8_0.comp
  gemv_q8_1.comp
  subgroup_reduce.comp
  sampler_shared.comp
  moe_sum.comp
  copy_i32_mapped.comp
  wait_spin.comp
  gpu_stamp.comp
  copy_f32_mapped.comp
  copy_rows_mapped.comp
  copy_indexed.comp
  fetch_blobs.comp
  cvec_apply.comp
  # the i-quant vec_dots, bit-exact against the golden digests (tests/vk_qdot_test.cpp)
  iq_dots.comp
  # native_expert_grouped's canonical path (gate/up rows, SwiGLU + q8_1, down rows)
  iq_gu.comp
  swiglu_q8_1.comp
  exp_args.comp
  rdna_gr.comp
  sampler_split.comp
  gr_q8.comp
  kv_stream.comp
  iq_down.comp
  iq_mmq.comp
  # the token embedding (Q6_K / BF16) - embed_rows_kernel + iq_dequant_f32
  embed_rows.comp
  # native_quantize_q8_1 (mode 0) + single-column native_mmvq (mode 1), the dense GEMV
  mmvq.comp
  # the scalar passes (scale/add/broadcast), silu in float64, the warp-per-row RMS norm, and the
  # two QSA norms (one module, 256/1024 accumulation chosen at run time)
  elementwise.comp
  silu.comp
  rms_norm.comp
  norm_qsa.comp
  # the rotations over the float64 table, the analytic native rotation, and the fused QSA k-norm
  rope_neox.comp
  native_rope.comp
  norm_rope.comp
  # the int8 KV cache's append writer and gather reader (one module, two modes)
  kv_q8.comp
  # the q4_0 KV blocks and the orthonormal Hadamard rotation around them
  kv_q4.comp
  fwht256.comp
  # the sliding window, the indexer's scores, the two output gates, and the indexer append
  window_ids.comp
  qsa_index.comp
  qsa_gate.comp
  qsa_topk.comp
  indexer_append.comp
  # the chunked decode attention and its chunk merge
  qsa_decode_attn.comp
  # the static ring table (kv_ring_restore is host-side copies)
  kv_ring_table.comp
  # the GDN layer's fused chain (conv+L2, alpha/beta, state step + output norm)
  fused_gdn_conv_l2.comp
  fused_gdn_ab.comp
  fused_gdn_step_norm.comp
  # the unfused hyper-connection (the BF16 GEMV's row, and the three native GR post-ops)
  bf16_gemv.comp
  gr_down_silu.comp
  gr_pre_gated.comp
  gr_post.comp
  # the PLE block's device half - the pinned postops, the history shift, the legacy value path and
  # the IQ4_NL table rows
  ple_gate.comp
  ple_broadcast.comp
  ple_conv.comp
  ple_history.comp
  ple_legacy.comp
  ple_iq4nl.comp
  # the MoE block - the 512/10 router, the shared expert's elementwise kernels, the combine, the
  # f32->bf16 bulk image and the handoff doorbell
  router_top.comp
  router_generic.comp
  router_generic_fast.comp
  shexp.comp
  moe_combine.comp
  bf16_bulk.comp
  gr_dequant_q8_0.comp
  doorbell.comp
  # the greedy pick (one block per token over the vocabulary)
  sampler_greedy.comp
  # the expert-cache hit path (S2 rows, the two Q8_0 quantizers) and its hit bookkeeping
  s2_expert.comp
  moe_hit.comp
  # the prompt chunk's conversions, copies, gathers and the Strata Q2 blob dequantizer
  pf_convert.comp
  # the fused prompt path's grouping of the routed rows by expert, on the GPU
  fused_group.comp
  # the prompt's batched projection (the GEMM seam)
  pf_gemm.comp
  pf_gemm_big.comp
  # the hyper-connection's batched kernels (broadcast, norm, silu, mix, write)
  pf_gr.comp
  # the prompt's MoE combine on 16-byte rows
  pf_comb4.comp
  # native GGUF blocks -> BF16 for the prompt's quantized-weight GEMMs
  pf_dequant.comp
  # the PLE's batched kernels (broadcast, conv+residual, history)
  pf_ple.comp
  # the GDN layer's chunk kernels (gates, conv, history, q/k L2) and the prompt's KV append
  pf_gdn.comp
  pf_kv_append.comp
  # the prompt's MoE (route, the three SwiGLU forms, combine/combine16/init/scatter)
  pf_moe.comp
  # the rest of the prompt's QSA layer (rms_rows, rope, rms_rope_rows, gate_attn)
  pf_qsa.comp
  # the prompt's expert path: an IQ pack's blocks to FP16 (six formats, the flat and gate/up shapes)
  pf_iq_dequant.comp
  # the prompt's selection: the block scores and the weighted radix top-k
  qsa_block.comp
  # the prompt's block scores as an FP32 tiled product (HIP's STRATA_SELECT_SIMT=2) and the tail block
  qsa_score_t.comp
  # the native decode chain: the fused hyper-connection read (down + up)
  fused_gr_read.comp
  # the verify window's small kernels (broadcast, row shift, strided rows, id map, patch, force, scatter)
  vw_small.comp
  mtp_small.comp
  df2_gemm.comp
  df2_small.comp
  df2_topk.comp
  df2_attn.comp
  df2_attn_f16.comp
  # the verify window's GDN kernels (the multi-token conv+L2 and the commit)
  vw_gdn.comp
  # the verify window's GDN recurrence (T tokens, state in registers, commit on n_keep)
  vw_gdn_step.comp
  # the verify window's top-token probability (one row a workgroup, CUDA's 32-lane tree)
  row_top_prob.comp
  # the verify window's non-finite logit scan (16 slices a row, an order-independent OR)
  logits_nonfinite.comp
  df2_tap.comp
  # a probe: does a shader read a live host write through the mapped import?  (the hand-off waits' question)
  hostmap_probe.comp
  cm_probe.comp
  # the prompt's QSA attention in one pass per (query, KV head): an online softmax over the query's own cells
  qsa_prompt_attn.comp
  # the same for fp16 pools, each K row read once a chunk (the scores split by dimension group)
  qsa_prompt_attn_f16.comp
  # the same on the FLOAT16 matrix cores (HIP's prompt_attn_wmma design, FLOAT32-level by split parts)
  qsa_prompt_attn_cm.comp
  # the same with its operands in registers (int8 pools, 8 or fewer heads a KV head); _r16: RDNA3's B operand order
  qsa_prompt_attn_r.comp
  # the same with one FLOAT16 image of q and p (HIP's PA_FAST), up to 16 heads a KV head; _rf16: RDNA3's operand order
  qsa_prompt_attn_rf.comp
  # the prompt's expert products on cooperative matrices (iq_mmq.comp's int8 tiles on the matrix cores)
  iq_mmq_cm.comp
  # the IQ3_S / IQ3_XXS / IQ2_S gate/up products in FLOAT16 on the matrix cores (HIP's native_h11p_kernel design)
  iq_mmq_h11.comp
  # the prompt's FP16 GEMM on the matrix cores (pf_gemm.comp's mode 1; 128 x 128 tile, pf_gemm_cm256 128 x 256, pf_gemm_cmg
  # / pf_hcd_cmg / pf_upmix_cmg: the loads overlapping the matrix steps)
  pf_gemm_cm.comp
  pf_gemm_red.comp
  # the hyper-connection read's up projection with gr_mix_r as its epilogue (HIP's gr_upmix): matrix cores / RDNA2 dot2
  pf_upmix_cm.comp
  pf_upmix_d2.comp
  # the prompt's GDN recurrence in chunks of 16 tokens on the FLOAT16 matrix cores (HIP's gfx12 chunked scan; gdn_chunk_prep: its T / P)
  gdn_chunk.comp
  # the GDN scan with its elementwise steps in registers (HIP's gdn_w12_scan_kernel) and the FLOAT16 conv + L2 before it
  gdn_w12.comp
  gdn_conv16.comp
)
# the Qwen4 .strata (Q4S) experts' kernels (src/engine/q4s.cpp): a q4_lite build with STRATA_HAVE_Q4S only
if(STRATA_HAVE_Q4S_BUILD)
  list(APPEND STRATA_SHADER_SOURCES q4s_gemv.comp q4s_act.comp q4s_mm.comp q4s_mm_d2.comp q4s_mm2.comp)
  set(q4s_mm_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q4s_mm_fetch.glsl")
  set(q4s_mm_d2_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q4s_mm_fetch.glsl")
endif()

# iq_dots includes the generated codebook table and the shared dot transcription; a change to either must
# rebuild the module.
set(iq_dots_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl")

# the GU / down expert rows and the SwiGLU + q8_1 pair (native_expert_grouped)
set(iq_gu_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/iq_rows_impl.glsl")
set(iq_down_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/iq_rows_impl.glsl")
set(iq_mmq_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/iq_mmq_decode.glsl")
set(iq_mmq_h11_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(iq_mmq_cm_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
    "${CMAKE_CURRENT_SOURCE_DIR}/iq_mmq_decode.glsl")
# the embedding dequantizers read the same codebooks
set(embed_rows_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl")
# the dense GEMV's dots are the shared transcription; its quantizer is the block writer the SwiGLU pass also uses
set(mmvq_DEP "${CMAKE_CURRENT_SOURCE_DIR}/iq_tables.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/iq_dots_impl.glsl"
              "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
# the fused SwiGLU producer now takes its block writer from the shared include
set(swiglu_q8_1_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl" "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
# the KV writers' scales are the same round-to-nearest-even conversion
set(kv_q8_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(qsa_prompt_attn_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(qsa_prompt_attn_f16_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(kv_q4_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(qsa_gate_DEP "${CMAKE_CURRENT_SOURCE_DIR}/fp64_exp.glsl")
set(indexer_append_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(silu_DEP "${CMAKE_CURRENT_SOURCE_DIR}/fp64_exp.glsl")
# two modules include a shared .glsl and must rebuild when it changes (a missing DEP leaves stale SPIR-V in place;
# vk-prefill caught exactly that: an f16_rne.glsl fix that did not reach pf_convert.spv)
set(pf_convert_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(pf_dequant_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(pf_upmix_cm_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(pf_upmix_d2_DEP "${CMAKE_CURRENT_SOURCE_DIR}/f16_rne.glsl")
set(s2_expert_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl")
set(df2_small_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl")
set(df2_topk_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl")
set(df2_attn_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl")
set(df2_attn_f16_DEP "${CMAKE_CURRENT_SOURCE_DIR}/q8_1_quant.glsl")

# The dot4 specialization of the two GEMVs: same source, -DSTRATA_DOT4_HW=1.
set(STRATA_DOT4_VARIANTS gemv_q8_0 gemv_q8_1 iq_gu iq_down iq_mmq mmvq iq_dots embed_rows df2_gemm)

set(STRATA_SHADER_GENERATED "")
foreach(src ${STRATA_SHADER_SOURCES})
  get_filename_component(base ${src} NAME_WE)
  set(spv "${CMAKE_CURRENT_BINARY_DIR}/generated/${base}.spv")
  set(hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/${base}_spv.h")
  if(DEFINED ${base}_DEP)
    set(depends DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src}" "${${base}_DEP}")
  else()
    set(depends DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${src}")
  endif()
  add_custom_command(
    OUTPUT ${spv} ${hdr}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND ${GLSLC} ${STRATA_VK_GEO_DEFS} "${CMAKE_CURRENT_SOURCE_DIR}/${src}" -O --target-env=vulkan1.2 -o "${spv}"
    COMMAND ${CMAKE_COMMAND}
      -DSPV=${spv} -DHDR=${hdr} -DNAME=${base} -DSPIRVDIS=${SPIRV_DIS}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spv.cmake"
    ${depends}
    COMMENT "glslc ${src}"
    VERBATIM)
  list(APPEND STRATA_SHADER_GENERATED ${hdr})
endforeach()
foreach(base ${STRATA_DOT4_VARIANTS})
  set(spv "${CMAKE_CURRENT_BINARY_DIR}/generated/${base}_dot4.spv")
  set(hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/${base}_dot4_spv.h")
  add_custom_command(
    OUTPUT ${spv} ${hdr}
    COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
    COMMAND ${GLSLC} ${STRATA_VK_GEO_DEFS} -DSTRATA_DOT4_HW=1 "${CMAKE_CURRENT_SOURCE_DIR}/${base}.comp" -O --target-env=vulkan1.2 -o "${spv}"
    COMMAND ${CMAKE_COMMAND}
      -DSPV=${spv} -DHDR=${hdr} -DNAME=${base}_dot4 -DSPIRVDIS=${SPIRV_DIS}
      -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spv.cmake"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${base}.comp" ${${base}_DEP}
    COMMENT "glslc ${base}.comp (dot4)"
    VERBATIM)
  list(APPEND STRATA_SHADER_GENERATED ${hdr})
endforeach()

# Builds of a source with a define of their own (name, source base, define), each also as its dot4 twin
# (name_dot4): mmvq_lds is mmvq.comp with the activations staged in shared memory (-DMMVQ_LDS=1).
# df2_gemm.comp's shapes (DF2_CFG, see the shader): the plain build is DF2_CFG 2 (Q4, 2 subgroups x 2 rows).
set(STRATA_DEFINE_VARIANTS "mmvq_lds\;mmvq\;-DMMVQ_LDS=1" "mmvq_multi\;mmvq\;-DMMVQ_MULTI=8" "mmvq_m1\;mmvq\;-DMMVQ_MULTI=1" "mmvq_m2\;mmvq\;-DMMVQ_MULTI=2" "mmvq_m4\;mmvq\;-DMMVQ_MULTI=4" "mmvq_m3\;mmvq\;-DMMVQ_MULTI=3" "mmvq_m5\;mmvq\;-DMMVQ_MULTI=5" "mmvq_m6\;mmvq\;-DMMVQ_MULTI=6" "df2_gemm_q4r1\;df2_gemm\;-DDF2_CFG=1"
    "df2_gemm_q8r1\;df2_gemm\;-DDF2_CFG=3" "df2_gemm_q8r2\;df2_gemm\;-DDF2_CFG=4" "df2_gemm_q8r4\;df2_gemm\;-DDF2_CFG=5" "iq_gu_ed\;iq_gu\;-DIQ_GU_ED=1" "iq_gu_gs\;iq_gu\;-DIQ_GU_GS=1" "iq_down_gs\;iq_down\;-DIQ_DOWN_GS=1" "gdn_chunk_prep\;gdn_chunk\;-DGDN_PREP=1" "gdn_chunk_prep16\;gdn_chunk\;-DGDN_PREP=2" "gdn_w12_16\;gdn_w12\;-DBL=16" "qsa_prompt_attn_r16\;qsa_prompt_attn_r\;-DBL=16" "qsa_prompt_attn_rf16\;qsa_prompt_attn_rf\;-DBL=16" "iq_down_f42\;iq_down\;-DIQ_FMT=42" "rdna_gr_up\;rdna_gr\;-DRDNA_GR_UP=1" "sampler_split_merge\;sampler_split\;-DSAMPLER_MERGE=1" "df2_small_m0\;df2_small\;-DDF2_SMALL_MODE=0" "df2_small_m1\;df2_small\;-DDF2_SMALL_MODE=1" "df2_small_m2\;df2_small\;-DDF2_SMALL_MODE=2" "df2_small_m3\;df2_small\;-DDF2_SMALL_MODE=3" "df2_small_m4\;df2_small\;-DDF2_SMALL_MODE=4" "df2_small_m5\;df2_small\;-DDF2_SMALL_MODE=5" "df2_small_m6\;df2_small\;-DDF2_SMALL_MODE=6" "df2_small_m7\;df2_small\;-DDF2_SMALL_MODE=7"
    "gr_q8_down_p1\;gr_q8\;-DGRQ8_CFG=1" "gr_q8_down_p2\;gr_q8\;-DGRQ8_CFG=2" "gr_q8_down_p4\;gr_q8\;-DGRQ8_CFG=4" "gr_q8_up_p1\;gr_q8\;-DGRQ8_CFG=17" "gr_q8_up_p2\;gr_q8\;-DGRQ8_CFG=18" "gr_q8_up_p4\;gr_q8\;-DGRQ8_CFG=20" "gr_q8_up_p8\;gr_q8\;-DGRQ8_CFG=24" "gr_q8_mid\;gr_q8\;-DGRQ8_CFG=40" "bf16_gemv_multi\;bf16_gemv\;-DBF16_MULTI=1" "kv_stream_reset\;kv_stream\;-DKV_MODE=0" "kv_stream_resolve\;kv_stream\;-DKV_MODE=1" "kv_stream_copy\;kv_stream\;-DKV_MODE=2" "wait_spin_atomic\;wait_spin\;-DWAIT_ATOMIC=1" "pf_gemm_cm256\;pf_gemm_cm\;-DCM_BN=256" "pf_gemm_cmg\;pf_gemm_cm\;-DCM_G=1" "pf_hcd_cmg\;pf_gemm_cm\;-DCM_G=2" "pf_upmix_cmg\;pf_upmix_cm\;-DUPM_BF=1" "iq_mmq_big\;iq_mmq\;-DMMQ_BIG=1" "pf_gemm_big_d2\;pf_gemm_big\;-DPGB_D2=1" "pf_hcd_cm\;pf_gemm_cm\;-DHCD=1" "pf_gemm_red_hcd\;pf_gemm_red\;-DHCD=1" "pf_gr_w4\;pf_gr\;-DGRW4=1"
    "iq_mmq_h11_f7\;iq_mmq_h11\;-DH11_FMT=7" "iq_mmq_h11_f8\;iq_mmq_h11\;-DH11_FMT=8" "iq_mmq_h11_f10\;iq_mmq_h11\;-DH11_FMT=10" "iq_mmq_h11_f11\;iq_mmq_h11\;-DH11_FMT=11" "iq_mmq_h11_f12\;iq_mmq_h11\;-DH11_FMT=12" "iq_mmq_h11_f13\;iq_mmq_h11\;-DH11_FMT=13" "iq_mmq_h11_f14\;iq_mmq_h11\;-DH11_FMT=14" "iq_mmq_h11_f16\;iq_mmq_h11\;-DH11_FMT=16" "iq_mmq_h11_f17\;iq_mmq_h11\;-DH11_FMT=17" "iq_mmq_h11_f18\;iq_mmq_h11\;-DH11_FMT=18" "iq_mmq_h11_f19\;iq_mmq_h11\;-DH11_FMT=19" "iq_mmq_h11_f20\;iq_mmq_h11\;-DH11_FMT=20" "iq_mmq_h11_f21\;iq_mmq_h11\;-DH11_FMT=21" "iq_mmq_h11_f22\;iq_mmq_h11\;-DH11_FMT=22" "iq_mmq_h11_f23\;iq_mmq_h11\;-DH11_FMT=23" "iq_mmq_h11_f29\;iq_mmq_h11\;-DH11_FMT=29" "iq_mmq_h11_f42\;iq_mmq_h11\;-DH11_FMT=42"
    "iq_mmq_h11_p18\;iq_mmq_h11\;-DH11_PFMT=18" "iq_mmq_h11_p20\;iq_mmq_h11\;-DH11_PFMT=20" "iq_mmq_h11_p21\;iq_mmq_h11\;-DH11_PFMT=21" "iq_mmq_h11_p22\;iq_mmq_h11\;-DH11_PFMT=22" "iq_mmq_h11_p23\;iq_mmq_h11\;-DH11_PFMT=23" "iq_mmq_h11_p42\;iq_mmq_h11\;-DH11_PFMT=42")
if(STRATA_HAVE_Q4S_BUILD)   # q4s_gemv.comp's down rows, q4s_act.comp's FWHT-128
  list(APPEND STRATA_DEFINE_VARIANTS "q4s_gemv_dn\;q4s_gemv\;-DQ4S_DN=1" "q4s_fwht\;q4s_act\;-DQ4S_FWHT=1" "q4s_act_t\;q4s_act\;-DQ4S_ACT_TILES=1" "q4s_mm_dn\;q4s_mm\;-DQ4S_DN=1"
       "q4s_mm_d2_dn\;q4s_mm_d2\;-DQ4S_DN=1" "q4s_mm2_dn\;q4s_mm2\;-DQ4S_DN=1"
       "q4s_mm2f\;q4s_mm2\;-DQ4S_FOLD=1" "q4s_mm2f_dn\;q4s_mm2\;-DQ4S_CFG=3")
endif()
foreach(entry ${STRATA_DEFINE_VARIANTS})
  list(GET entry 0 vname)
  list(GET entry 1 vsrc)
  list(GET entry 2 vdef)
  foreach(dot4 0 1)
    if(dot4 AND vname MATCHES "^iq_mmq_h11_[fp]")   # (the FLOAT16 matrix-core modules have no dot4 twin)
      continue()
    endif()
    if(dot4)
      set(oname "${vname}_dot4")
      set(xdef -DSTRATA_DOT4_HW=1 ${vdef})
    else()
      set(oname "${vname}")
      set(xdef ${vdef})
    endif()
    set(spv "${CMAKE_CURRENT_BINARY_DIR}/generated/${oname}.spv")
    set(hdr "${CMAKE_CURRENT_BINARY_DIR}/generated/${oname}_spv.h")
    add_custom_command(
      OUTPUT ${spv} ${hdr}
      COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
      COMMAND ${GLSLC} ${STRATA_VK_GEO_DEFS} ${xdef} "${CMAKE_CURRENT_SOURCE_DIR}/${vsrc}.comp" -O --target-env=vulkan1.2 -o "${spv}"
      COMMAND ${CMAKE_COMMAND}
        -DSPV=${spv} -DHDR=${hdr} -DNAME=${oname} -DSPIRVDIS=${SPIRV_DIS}
        -P "${CMAKE_CURRENT_SOURCE_DIR}/embed_spv.cmake"
      DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/${vsrc}.comp" ${${vsrc}_DEP}
      COMMENT "glslc ${vsrc}.comp (${oname})"
      VERBATIM)
    list(APPEND STRATA_SHADER_GENERATED ${hdr})
  endforeach()
endforeach()

# The SPIR-V dump (evidence): run by hand, not by the build (CI runners without spirv-dis stay green).
add_custom_target(strata_shader_dis
  COMMAND ${CMAKE_COMMAND} -E echo "spirv-dis dumps land in ${CMAKE_CURRENT_BINARY_DIR}/generated/"
  COMMAND sh -c "for f in ${CMAKE_CURRENT_BINARY_DIR}/generated/*.spv; do ${SPIRV_DIS} $$f > $$f.txt || true; done"
  DEPENDS ${STRATA_SHADER_GENERATED}
  VERBATIM)

add_library(strata_shaders INTERFACE)
target_include_directories(strata_shaders INTERFACE ${CMAKE_CURRENT_BINARY_DIR}/generated)
add_custom_target(strata_shader_headers DEPENDS ${STRATA_SHADER_GENERATED})
add_dependencies(strata_shaders strata_shader_headers)
foreach(hdr ${STRATA_SHADER_GENERATED})
  set_source_files_properties(${hdr} PROPERTIES GENERATED TRUE)
endforeach()
