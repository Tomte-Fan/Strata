// engine/vulkan/tests/vulkan_shaders_cpu_test.cpp - the embedded shader set's static contract (runs with no GPU:
// no driver needed).  Pins WHICH modules are embedded (names, families, dot4 twins, subgroup pins, workgroup
// sizes parsed out of the SPIR-V itself) and that the registry surface is safe to query BEFORE init - the
// state strata-device is in when it prints a device report on a machine with no device.
//
// The modules' full validation is spirv-val at build time (shaders/CMakeLists.txt); this test does not
// re-validate SPIR-V, it pins the CONTRACT the runtime and the kernel headers were written against, so a
// shader edit that changes a workgroup size or renames a family fails here, not on a real card.
#include <cstdio>
#include <cstring>
#include <string>

#include "strata/gpu/vulkan.hpp"

using namespace strata::gpu::vulkan;

static int g_fail = 0;
#define CHECK(cond)                                                             \
    do {                                                                        \
        if (!(cond)) {                                                          \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);         \
            ++g_fail;                                                           \
        }                                                                       \
    } while (0)

// One OpExecutionMode walk, mirroring declared_subgroup_size's parse: returns the module's LocalSize xyz.
// OpExecutionMode is {wordcount|opcode, entry-point <id>, mode literal, operands...} - the execution MODEL
// (GLCompute) is spelled on OpEntryPoint, not here; LocalSize carries the three x/y/z literals (wc 6).
static bool local_size(const unsigned char* spv, uint32_t bytes, uint32_t xyz[3]) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(spv);
    const size_t n = bytes / 4;
    for (size_t i = 5; i + 1 <= n;) {
        const uint32_t wc = w[i] >> 16, op = w[i] & 0xFFFFu;
        if (wc == 0 || i + wc > n) return false;
        if (op == 16 /*OpExecutionMode*/ && wc >= 6 && w[i + 2] == 17 /*LocalSize*/) {
            xyz[0] = w[i + 3];
            xyz[1] = w[i + 4];
            xyz[2] = w[i + 5];
            return true;
        }
        i += wc;
    }
    return false;
}

struct Expected { const char* name; const char* base; bool dot4; uint32_t pin; uint32_t local; };
// The shader set, in registry order (kShaders in runtime.cpp).  A new kernel must appear HERE too -
// that pairing is the point: shaders/ and the runtime's registry may not drift apart unnoticed.
static const Expected kExpected[] = {
    {"poison_fill", "poison_fill", false, 0, 256},
    {"gemv_q8_0", "gemv_q8_0", false, 32, 32},
    {"gemv_q8_0_dot4", "gemv_q8_0", true, 32, 32},
    {"gemv_q8_1", "gemv_q8_1", false, 32, 32},
    {"gemv_q8_1_dot4", "gemv_q8_1", true, 32, 32},
    {"subgroup_reduce", "subgroup_reduce", false, 32, 32},
    {"sampler_shared", "sampler_shared", false, 0, 64},
    {"moe_sum", "moe_sum", false, 0, 64},
    {"copy_i32_mapped", "copy_i32_mapped", false, 0, 128},
    {"copy_f32_mapped", "copy_f32_mapped", false, 0, 256},
    {"copy_rows_mapped", "copy_rows_mapped", false, 0, 128},
    {"copy_indexed", "copy_indexed", false, 0, 256},
    {"fetch_blobs", "fetch_blobs", false, 0, 256},
    {"cvec_apply", "cvec_apply", false, 32, 256},
    {"iq_dots", "iq_dots", false, 0, 256},
    {"iq_gu", "iq_gu", false, 32, 256},
    {"swiglu_q8_1", "swiglu_q8_1", false, 32, 256},
    {"exp_args", "exp_args", false, 0, 1},
#if defined(STRATA_HAVE_Q4S)   // the q4_lite build's Qwen4 .strata (Q4S) modules, where kShaders registers them
    {"q4s_gemv", "q4s_gemv", false, 32, 256},
    {"q4s_gemv_dn", "q4s_gemv_dn", false, 32, 256},
    {"q4s_act", "q4s_act", false, 32, 256},
    {"q4s_fwht", "q4s_fwht", false, 32, 256},
    {"q4s_act_t", "q4s_act_t", false, 32, 256},
    {"q4s_mm", "q4s_mm", false, 32, 256},
    {"q4s_mm_dn", "q4s_mm_dn", false, 32, 256},
    {"q4s_mm_d2", "q4s_mm_d2", false, 32, 256},
    {"q4s_mm_d2_dn", "q4s_mm_d2_dn", false, 32, 256},
    {"q4s_mm2", "q4s_mm2", false, 32, 256},
    {"q4s_mm2_dn", "q4s_mm2_dn", false, 32, 256},
    {"q4s_mm2f", "q4s_mm2f", false, 32, 256},
    {"q4s_mm2f_dn", "q4s_mm2f_dn", false, 32, 256},
#endif
    {"rdna_gr", "rdna_gr", false, 32, 256},
    {"rdna_gr_up", "rdna_gr_up", false, 32, 256},
    {"iq_gu_ed", "iq_gu_ed", false, 32, 256},
    {"iq_gu_gs", "iq_gu_gs", false, 32, 256},
    {"iq_down_f42", "iq_down_f42", false, 32, 256},
    {"iq_down_gs", "iq_down_gs", false, 32, 256},
    {"iq_down", "iq_down", false, 32, 256},
    {"iq_mmq", "iq_mmq", false, 0, 256},
    {"iq_mmq_big", "iq_mmq_big", false, 0, 128},
    {"embed_rows", "embed_rows", false, 0, 32},
    {"mmvq", "mmvq", false, 32, 256},
    {"mmvq_lds", "mmvq_lds", false, 32, 256},
    {"mmvq_multi", "mmvq_multi", false, 32, 256},
    {"mmvq_m1", "mmvq_m1", false, 32, 256},
    {"mmvq_m2", "mmvq_m2", false, 32, 256},
    {"mmvq_m4", "mmvq_m4", false, 32, 256},
    {"mmvq_m3", "mmvq_m3", false, 32, 256},
    {"mmvq_m5", "mmvq_m5", false, 32, 256},
    {"mmvq_m6", "mmvq_m6", false, 32, 256},
    {"elementwise", "elementwise", false, 0, 256},
    {"silu", "silu", false, 0, 256},
    {"rms_norm", "rms_norm", false, 32, 256},
    {"norm_qsa", "norm_qsa", false, 32, 1024},
    {"rope_neox", "rope_neox", false, 0, 128},
    {"native_rope", "native_rope", false, 0, 128},
    {"norm_rope", "norm_rope", false, 32, 256},
    {"kv_q8", "kv_q8", false, 0, 256},
    {"kv_q4", "kv_q4", false, 32, 256},
    {"fwht256", "fwht256", false, 32, 32},
    {"window_ids", "window_ids", false, 0, 256},
    {"qsa_index", "qsa_index", false, 32, 128},
    {"qsa_gate", "qsa_gate", false, 0, 256},
    {"qsa_topk", "qsa_topk", false, 0, 256},
    {"indexer_append", "indexer_append", false, 32, 256},
    {"qsa_decode_attn", "qsa_decode_attn", false, 32, 256},
    {"kv_ring_table", "kv_ring_table", false, 0, 256},
    {"fused_gdn_conv_l2", "fused_gdn_conv_l2", false, 32, 128},
    {"fused_gdn_ab", "fused_gdn_ab", false, 32, 256},
    {"fused_gdn_step_norm", "fused_gdn_step_norm", false, 32, 512},
    {"bf16_gemv", "bf16_gemv", false, 32, 256},
    {"gr_down_silu", "gr_down_silu", false, 0, 256},
    {"gr_pre_gated", "gr_pre_gated", false, 0, 256},
    {"gr_post", "gr_post", false, 0, 256},
    {"ple_gate", "ple_gate", false, 32, 512},
    {"ple_broadcast", "ple_broadcast", false, 0, 256},
    {"ple_conv", "ple_conv", false, 0, 256},
    {"ple_history", "ple_history", false, 0, 256},
    {"ple_legacy", "ple_legacy", false, 0, 256},
    {"ple_iq4nl", "ple_iq4nl", false, 0, 256},
    {"router_top", "router_top", false, 32, 256},
    {"router_generic", "router_generic", false, 0, 256},
    {"router_generic_fast", "router_generic_fast", false, 32, 256},
    {"shexp", "shexp", false, 0, 256},
    {"moe_combine", "moe_combine", false, 0, 256},
    {"bf16_bulk", "bf16_bulk", false, 0, 256},
    {"gr_dequant_q8_0", "gr_dequant_q8_0", false, 0, 256},
    {"doorbell", "doorbell", false, 0, 256},
    {"sampler_greedy", "sampler_greedy", false, 32, 1024},
    {"sampler_split", "sampler_split", false, 32, 128},
    {"sampler_split_merge", "sampler_split_merge", false, 32, 32},
    {"gr_q8", "gr_q8", false, 32, 256},
    {"gr_q8_down_p1", "gr_q8_down_p1", false, 32, 256},
    {"gr_q8_down_p2", "gr_q8_down_p2", false, 32, 256},
    {"gr_q8_down_p4", "gr_q8_down_p4", false, 32, 256},
    {"gr_q8_up_p1", "gr_q8_up_p1", false, 32, 256},
    {"gr_q8_up_p2", "gr_q8_up_p2", false, 32, 256},
    {"gr_q8_up_p4", "gr_q8_up_p4", false, 32, 256},
    {"gr_q8_up_p8", "gr_q8_up_p8", false, 32, 256},
    {"gr_q8_mid", "gr_q8_mid", false, 32, 256},
    {"bf16_gemv_multi", "bf16_gemv_multi", false, 32, 256},
    {"kv_stream", "kv_stream", false, 32, 256},
    {"kv_stream_reset", "kv_stream_reset", false, 32, 256},
    {"kv_stream_resolve", "kv_stream_resolve", false, 32, 1024},
    {"kv_stream_copy", "kv_stream_copy", false, 32, 128},
    {"s2_expert", "s2_expert", false, 32, 256},
    {"moe_hit", "moe_hit", false, 0, 256},
    {"pf_convert", "pf_convert", false, 0, 256},
    {"fused_group", "fused_group", false, 0, 256},
    {"pf_gemm", "pf_gemm", false, 0, 256},
    {"pf_gemm_big", "pf_gemm_big", false, 32, 256},
    {"pf_gemm_big_d2", "pf_gemm_big_d2", false, 32, 256},
    {"pf_gr", "pf_gr", false, 32, 256},
    {"pf_gr_w4", "pf_gr", false, 32, 256},
    {"pf_comb4", "pf_comb4", false, 0, 256},
    {"pf_dequant", "pf_dequant", false, 0, 256},
    {"pf_ple", "pf_ple", false, 0, 256},
    {"pf_gdn", "pf_gdn", false, 32, 128},
    {"pf_kv_append", "pf_kv_append", false, 32, 256},
    {"pf_moe", "pf_moe", false, 32, 256},
    {"pf_qsa", "pf_qsa", false, 32, 256},
    {"pf_iq_dequant", "pf_iq_dequant", false, 0, 32},
    {"qsa_block", "qsa_block", false, 32, 256},
    {"qsa_score_t", "qsa_score_t", false, 32, 256},
    {"fused_gr_read", "fused_gr_read", false, 32, 256},
    {"vw_small", "vw_small", false, 0, 256},
    {"mtp_small", "mtp_small", false, 0, 256},
    {"df2_gemm", "df2_gemm", false, 32, 64},
    {"df2_gemm_q4r1", "df2_gemm_q4r1", false, 32, 32},
    {"df2_gemm_q8r1", "df2_gemm_q8r1", false, 32, 128},
    {"df2_gemm_q8r2", "df2_gemm_q8r2", false, 32, 256},
    {"df2_gemm_q8r4", "df2_gemm_q8r4", false, 32, 128},
    {"df2_small", "df2_small", false, 32, 256},
    {"df2_small_m0", "df2_small_m0", false, 32, 256},
    {"df2_small_m1", "df2_small_m1", false, 32, 256},
    {"df2_small_m2", "df2_small_m2", false, 32, 256},
    {"df2_small_m3", "df2_small_m3", false, 32, 256},
    {"df2_small_m4", "df2_small_m4", false, 32, 256},
    {"df2_small_m5", "df2_small_m5", false, 32, 256},
    {"df2_small_m6", "df2_small_m6", false, 32, 256},
    {"df2_small_m7", "df2_small_m7", false, 32, 256},
    {"df2_topk", "df2_topk", false, 32, 256},
    {"df2_attn", "df2_attn", false, 32, 128},
    {"df2_attn_f16", "df2_attn_f16", false, 32, 128},
    {"vw_gdn", "vw_gdn", false, 32, 128},
    {"vw_gdn_step", "vw_gdn_step", false, 32, 512},
    {"row_top_prob", "row_top_prob", false, 32, 1024},
    {"logits_nonfinite", "logits_nonfinite", false, 0, 256},
    {"df2_tap", "df2_tap", false, 0, 256},
    {"hostmap_probe", "hostmap_probe", false, 0, 1},
    {"wait_spin", "wait_spin", false, 0, 1},
    {"wait_spin_atomic", "wait_spin_atomic", false, 0, 1},
    {"gpu_stamp", "gpu_stamp", false, 0, 1},
    {"iq_gu_dot4", "iq_gu", true, 32, 256},
    {"iq_down_dot4", "iq_down", true, 32, 256},
    {"iq_mmq_dot4", "iq_mmq", true, 0, 256},
    {"iq_mmq_big_dot4", "iq_mmq_big", true, 0, 128},
    {"mmvq_dot4", "mmvq", true, 32, 256},
    {"mmvq_lds_dot4", "mmvq_lds", true, 32, 256},
    {"mmvq_multi_dot4", "mmvq_multi", true, 32, 256},
    {"mmvq_m1_dot4", "mmvq_m1", true, 32, 256},
    {"mmvq_m2_dot4", "mmvq_m2", true, 32, 256},
    {"mmvq_m4_dot4", "mmvq_m4", true, 32, 256},
    {"mmvq_m3_dot4", "mmvq_m3", true, 32, 256},
    {"mmvq_m5_dot4", "mmvq_m5", true, 32, 256},
    {"mmvq_m6_dot4", "mmvq_m6", true, 32, 256},
    {"iq_dots_dot4", "iq_dots", true, 0, 256},
    {"embed_rows_dot4", "embed_rows", true, 0, 32},
    {"df2_gemm_dot4", "df2_gemm", true, 32, 64},
    {"df2_gemm_q4r1_dot4", "df2_gemm_q4r1", true, 32, 32},
    {"df2_gemm_q8r1_dot4", "df2_gemm_q8r1", true, 32, 128},
    {"df2_gemm_q8r2_dot4", "df2_gemm_q8r2", true, 32, 256},
    {"df2_gemm_q8r4_dot4", "df2_gemm_q8r4", true, 32, 128},
    {"iq_gu_ed_dot4", "iq_gu_ed", true, 32, 256},
    {"iq_gu_gs_dot4", "iq_gu_gs", true, 32, 256},
    {"iq_down_f42_dot4", "iq_down_f42", true, 32, 256},
    {"iq_down_gs_dot4", "iq_down_gs", true, 32, 256},
    {"cm_probe", "cm_probe", false, 32, 32},
    {"qsa_prompt_attn", "qsa_prompt_attn", false, 32, 256},
    {"qsa_prompt_attn_f16", "qsa_prompt_attn_f16", false, 32, 256},
    {"qsa_prompt_attn_cm", "qsa_prompt_attn_cm", false, 32, 256},
    {"iq_mmq_cm", "iq_mmq_cm", false, 32, 256},
    {"iq_mmq_h11", "iq_mmq_h11", false, 32, 256},
    {"iq_mmq_h11_f10", "iq_mmq_h11_f10", false, 32, 256},
    {"iq_mmq_h11_f11", "iq_mmq_h11_f11", false, 32, 256},
    {"iq_mmq_h11_f12", "iq_mmq_h11_f12", false, 32, 256},
    {"iq_mmq_h11_f13", "iq_mmq_h11_f13", false, 32, 256},
    {"iq_mmq_h11_f14", "iq_mmq_h11_f14", false, 32, 256},
    {"iq_mmq_h11_f16", "iq_mmq_h11_f16", false, 32, 256},
    {"iq_mmq_h11_f17", "iq_mmq_h11_f17", false, 32, 256},
    {"iq_mmq_h11_f18", "iq_mmq_h11_f18", false, 32, 256},
    {"iq_mmq_h11_f19", "iq_mmq_h11_f19", false, 32, 256},
    {"iq_mmq_h11_f20", "iq_mmq_h11_f20", false, 32, 256},
    {"iq_mmq_h11_f21", "iq_mmq_h11_f21", false, 32, 256},
    {"iq_mmq_h11_f22", "iq_mmq_h11_f22", false, 32, 256},
    {"iq_mmq_h11_f23", "iq_mmq_h11_f23", false, 32, 256},
    {"iq_mmq_h11_f29", "iq_mmq_h11_f29", false, 32, 256},
    {"iq_mmq_h11_f42", "iq_mmq_h11_f42", false, 32, 256},
    {"iq_mmq_h11_p18", "iq_mmq_h11_p18", false, 32, 256},
    {"iq_mmq_h11_p20", "iq_mmq_h11_p20", false, 32, 256},
    {"iq_mmq_h11_p21", "iq_mmq_h11_p21", false, 32, 256},
    {"iq_mmq_h11_p22", "iq_mmq_h11_p22", false, 32, 256},
    {"iq_mmq_h11_p23", "iq_mmq_h11_p23", false, 32, 256},
    {"iq_mmq_h11_p42", "iq_mmq_h11_p42", false, 32, 256},
    {"gdn_chunk", "gdn_chunk", false, 32, 256},
    {"gdn_chunk_prep", "gdn_chunk", false, 32, 128},
    {"gdn_chunk_prep16", "gdn_chunk", false, 32, 128},
    {"gdn_w12", "gdn_w12", false, 32, 256},
    {"gdn_w12_16", "gdn_w12", false, 32, 256},
    {"gdn_conv16", "gdn_conv16", false, 32, 128},
    {"qsa_prompt_attn_r", "qsa_prompt_attn_r", false, 32, 128},
    {"qsa_prompt_attn_r16", "qsa_prompt_attn_r", false, 32, 128},
    {"qsa_prompt_attn_rf", "qsa_prompt_attn_rf", false, 32, 128},
    {"qsa_prompt_attn_rf16", "qsa_prompt_attn_rf", false, 32, 128},
    {"pf_gemm_cm", "pf_gemm_cm", false, 32, 256},
    {"pf_gemm_cm256", "pf_gemm_cm256", false, 32, 256},
    {"pf_gemm_cmg", "pf_gemm_cmg", false, 32, 256},
    {"pf_hcd_cmg", "pf_hcd_cmg", false, 32, 256},
    {"pf_upmix_cmg", "pf_upmix_cmg", false, 32, 256},
    {"pf_upmix_cm", "pf_upmix_cm", false, 32, 256},
    {"pf_upmix_d2", "pf_upmix_d2", false, 32, 256},
    {"pf_hcd_cm", "pf_gemm_cm", false, 32, 256},
    {"pf_gemm_red_hcd", "pf_gemm_red", false, 0, 256},
    {"pf_gemm_red", "pf_gemm_red", false, 0, 256},
};

int main() {
    const int n = shader_count();
    CHECK(n == static_cast<int>(sizeof kExpected / sizeof kExpected[0]));
    for (int i = 0; i < n && i < static_cast<int>(sizeof kExpected / sizeof kExpected[0]); ++i) {
        const ShaderEntryInfo& s = shader_info(i);
        const Expected& e = kExpected[i];
        if (std::strcmp(s.name, e.name) != 0) {
            std::printf("FAIL shader %d is \"%s\", expected \"%s\"\n", i, s.name, e.name);
            ++g_fail;
        }
        CHECK(std::strcmp(s.base, e.base) == 0);
        CHECK(s.dot4_variant == e.dot4);
        CHECK(s.pin_subgroup_size == e.pin);
        // bytes and the module itself: real SPIR-V, word aligned, sane version
        CHECK(s.spv != nullptr && s.bytes >= 20 && (s.bytes % 4u) == 0);
        const uint32_t* w = reinterpret_cast<const uint32_t*>(s.spv);
        CHECK(w && s.bytes >= 20 && w[0] == 0x07230203u);                       // SPIR-V magic
        CHECK(w && s.bytes >= 20 && (w[1] >> 16) <= 1u);                        // SPIR-V major version <= 1
        // glslc's GLSL front-end cannot spell requiredSubgroupSize on this SDK (verified 1.4.363), so no
        // embedded module declares one: the pin lives host-side.  If a future spirv-as module declares one,
        // this check forces the host-side entry and the module to be compared on purpose, not by accident.
        CHECK(declared_subgroup_size(s.spv, s.bytes) == 0);
        // the workgroup size, read from the module's own OpExecutionMode, must match the registry's
        uint32_t xyz[3] = {0, 0, 0};
        CHECK(local_size(s.spv, s.bytes, xyz));
        CHECK(xyz[0] == e.local && xyz[1] == 1 && xyz[2] == 1);
        // shader_info is a stable reference into a static cache (the device report reads it repeatedly)
        CHECK(std::strcmp(shader_info(i).name, s.name) == 0);
    }

    // ---- the registry surface is safe BEFORE init (nothing created, everything queryable) --------------------
    CHECK(pipeline_count() == 6);
    static const char* const kFamilies[] = {"poison_fill", "gemv_q8_0", "gemv_q8_1", "subgroup_reduce",
                                            "sampler_shared", "moe_sum"};
    for (const char* f : kFamilies) {
        const PipelineInfo* p = pipeline_by_name(f);
        CHECK(p != nullptr);
        if (p) {
            CHECK(p->created == false);            // no init happened in this process
            CHECK(std::strcmp(p->name, f) == 0);
        }
    }
    CHECK(pipeline_by_name("no_such_kernel") == nullptr);
    std::string err;
    CHECK(pipeline_for("subgroup_reduce", err) == nullptr && !err.empty());   // refuses, with a reason
    CHECK(pipeline_module(1, err) == nullptr && !err.empty());
    CHECK(pipeline_module(9999, err) == nullptr && !err.empty());
    CHECK(device_has_hw_dot4() == false);
    CHECK(std::strlen(device_render_node()) == 0);
    CHECK(std::strlen(device_vendor_name()) == 0);
    const Stats st = stats();
    CHECK(st.dispatches == 0 && st.submits == 0 && st.copies == 0 && st.host_syncs == 0 && st.graph_replays == 0);

    // the dot4 twins pair up: every dot4 variant shares its base with exactly one generic entry
    for (int i = 0; i < n; ++i) {
        if (!shader_info(i).dot4_variant) continue;
        int twins = 0;
        for (int j = 0; j < n; ++j)
            if (std::strcmp(shader_info(j).base, shader_info(i).base) == 0) ++twins;
        CHECK(twins == 2);
    }

    if (g_fail) {
        std::printf("vulkan_shaders_cpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("vulkan_shaders_cpu_test: %d modules, contract holds (pre-init surface safe)\n", n);
    return 0;
}
