// nc_common.glsl - shared declarations of the NemoChonk Vulkan kernels (the port of the SYCL engine ncsy, engine/src/nemochonk/sycl/ncsy).
//
// Every buffer is reached through its device address (GL_EXT_buffer_reference): the push constants carry u64 addresses, and the
// engine's tables (expert items, tiles, the expert directory) hold addresses too, as the SYCL engine's hold USM pointers.
//
// SYCL's 16-lane sub-group is a 16-lane CLUSTER of the 32-lane wave here (the pipelines pin 32): lane = gl_SubgroupInvocationID & 15,
// a sub-group reduce is subgroupClusteredAdd(x, 16), and permute_group_by_xor(s < 16) is subgroupShuffleXor(x, s), which stays inside
// the cluster.  So the kernels keep the SYCL shapes (one cluster per output row, 16 weights a lane and step) and the same summation
// trees; only the work-group count differs where a work-group held 4 sub-groups of 16 (it still does: 64 threads = 4 clusters).
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F32x4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U32x4 { uvec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer U8 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer U32x2 { uvec2 v[]; };

// codec ids (the .strata wire numbers; C_S8R is the engine's own repack of S8_K)
const int C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9, C_BF16 = 16, C_F32 = 17, C_S8R = 30;

int sb_bytes(int code) {
    return code == 2 ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : 262;
}

#define NC_LANE (int(gl_SubgroupInvocationID) & 15)
#define NC_RED16(x) subgroupClusteredAdd((x), 16u)

float bf16f(uint v) { return uintBitsToFloat(v << 16); }
float half_at(uint64_t a) { return float(F16(a).v[0]); }
uint u8_at(uint64_t a) { return uint(U8(a).v[0]); }
uint u16_at(uint64_t a) { return uint(U16(a).v[0]); }

// u / 255 as the reference rounds it (f32 of the double quotient): the 256-entry table the engine uploads (NcConst.div255)
#define DIV255(tab, u) (F32(tab).v[(u)])

// weight t (0..255) of a superblock codec, eff = D * scale[g] / 255 of the weight's 64-group; pl = the superblock's payload (byte 6)
float sb_weight(int code, uint64_t pl, int t, float eff, uint64_t e8p) {
    if (code == C_S8K) return eff * float(int(int8_t(U8(pl).v[t])));
    if (code == C_S6K) {
        const int q = int((u8_at(pl + uint(t >> 1)) >> (4 * (t & 1))) & 15u) | (int((u8_at(pl + 128u + uint(t >> 2)) >> (2 * (t & 3))) & 3u) << 4);
        return eff * (float(q) - 31.5);
    }
    if (code == C_S5K) {
        const int q = int((u8_at(pl + uint(t >> 1)) >> (4 * (t & 1))) & 15u) | (int((u8_at(pl + 128u + uint(t >> 3)) >> (t & 7)) & 1u) << 4);
        return eff * (float(q) - 15.5);
    }
    if (code == C_S4K) {
        const int q = int((u8_at(pl + uint(t >> 1)) >> (4 * (t & 1))) & 15u);
        return eff * (float(q) - 7.5);
    }
    if (code == C_S3K) {
        const int q = int((u8_at(pl + uint(t >> 2)) >> (2 * (t & 3))) & 3u) | (int((u8_at(pl + 64u + uint(t >> 3)) >> (t & 7)) & 1u) << 2);
        return eff * (float(q) - 3.5);
    }
    if (code == C_S2K) {
        const int q = int((u8_at(pl + uint(t >> 2)) >> (2 * (t & 3))) & 3u);
        return eff * (float(q) - 1.5);
    }
    // C_E8P
    const int b = t >> 3, k = t & 7;
    const uint idx8 = u8_at(pl + uint(2 * b)), sgn8 = u8_at(pl + uint(2 * b + 1));
    const uint mag = u8_at(e8p + uint64_t(idx8 * 8u + uint(k)));
    return (mag == 0u) ? 0.0 : eff * (((sgn8 & (1u << k)) != 0u) ? -float(mag) : float(mag));
}

// E2M1 value of a 4-bit code
float mx_lut(uint n) {
    const uint m = n & 7u;
    const float mag = (m < 4u) ? 0.5 * float(m) : float((2u + (m & 1u)) << ((m - 4u) >> 1));
    return (n & 8u) != 0u ? -mag : mag;
}
float ue8m0(uint e) { return ldexp(1.0, int(e) - 127); }
// x with its sign flipped when neg == 1
float xsign(float x, uint neg) { return uintBitsToFloat(floatBitsToUint(x) ^ (neg << 31)); }
// E2M1 nibble as the fp16 whose 3 payload bits sit in the exponent / top mantissa (value * 2^-14); the caller scales by 2^14
float mx_half(uint nb) { return float(uint16BitsToFloat16(uint16_t(((nb & 7u) << 9) | ((nb & 8u) << 12)))); }

// tanh of a clamped argument: RADV's tanh is (e^2x - 1) / (e^2x + 1), NaN past |x| ~ 44; tanh(10) is 1.0f already
float tanh_safe(float x) { return tanh(clamp(x, -10.0, 10.0)); }

float relu2_clamped(float v) {
    const float c = 16.0 * tanh_safe(v * (1.0 / 16.0));
    const float r = c > 0.0 ? c : 0.0;
    return r * r;
}
