// tools/vision/own/vk/common.glsl - what every shader of the Vulkan tower (vit_vulkan.cpp) shares: buffers by device address,
// float16 and float32 views of them, and the 16-bit store rule (an activation clamped to F16's range: vit_f16.h f16_clamp).
#extension GL_EXT_buffer_reference : require
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_16bit_storage : require

layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer F16 { float16_t v[]; };

// kind 0: float32, kind 1: float16
float ld_kind(uint64_t base, uint i, int kind) { return kind == 1 ? float(F16(base).v[i]) : F32(base).v[i]; }
void st_kind(uint64_t base, uint i, float x, int kind) {
    if (kind == 1) F16(base).v[i] = float16_t(clamp(x, -65504.0, 65504.0));
    else F32(base).v[i] = x;
}
