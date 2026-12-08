// coopmat.hpp - the device's cooperative matrices (VK_KHR_cooperative_matrix) as the prompt kernels see them.
//
// A 16x16 f32 accumulator's elements are spread over the 32 lanes of a subgroup in an order the implementation chooses
// (8 elements a lane on RDNA3 / RDNA4, in different orders).  A kernel that scales each element by its row and column
// (an int8 product's per-block weight and activation scales) needs that order; cm_probe.comp measures it once, and the
// kernels read their lane's entries from coopmat_layout().dev instead of assuming a formula.
#pragma once
#include <cstdint>

namespace strata::kernels {

struct CoopmatLayout {
    bool ok = false;            // the device has the shapes, the probe ran, and the map is a permutation of the 256 cells
    int elems = 0;              // elements a lane holds (256 / 32)
    uint32_t rc[256] = {};      // [lane * elems + i] = (row << 4) | col of the element lane `lane` holds as its i-th
    const void* dev = nullptr;  // the same 256 words in device memory (a kernel binds it)
};

// Runs cm_probe.comp on the first call (synchronously) and keeps the answer; ok = false (and dev = nullptr) where the
// device has no int8 / float16 16x16x16 subgroup matrices or STRATA_VK_COOPMAT=0.
const CoopmatLayout& coopmat_layout();

// One 16x16x16 product on the device through cm_probe.comp, row-major operands (vk-coopmat checks it against the CPU).
bool coopmat_product_s8(const int8_t a[256], const int8_t b[256], int32_t c[256]);
bool coopmat_product_f16(const uint16_t a[256], const uint16_t b[256], float c[256]);

}  // namespace strata::kernels
