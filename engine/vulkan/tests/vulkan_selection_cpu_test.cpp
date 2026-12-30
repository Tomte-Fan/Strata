// engine/vulkan/tests/vulkan_selection_cpu_test.cpp - pins the PURE device-selection tables.
//
// No Vulkan calls, no driver, no render node: the no-GPU check runs this on a machine with nothing installed.
// The rows come from vulkaninfo on an RX 6900 XT and an RX 7900 XTX (Mesa RADV, 2026-11-20)
// where marked [verified] (read from a real card), and from Mesa's chip tables otherwise; the table
// itself refuses to invent a gfx for an input it does not list, and this test is the wall against a future edit inventing one anyway.
#include <algorithm>
#include <cstdio>
#include <string>

#include "strata/gpu/vulkan.hpp"

using namespace strata::gpu::vulkan;

static int g_fail = 0;
#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);        \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)
#define CHECK_STR(got, want)                                                   \
    do {                                                                       \
        const char* g_ = (got);                                                \
        if (std::string(g_) != (want)) {                                       \
            std::printf("FAIL %s:%d  got \"%s\", want \"%s\"\n", __FILE__, __LINE__, g_, want); \
            ++g_fail;                                                          \
        }                                                                      \
    } while (0)

int main() {
    // ---- the Mesa "(RADV <CODENAME>)" spelling ----------------------------------------------------------
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 6900 XT (RADV NAVI21)"), "gfx1030");   // [verified]
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 6800 (RADV NAVI21)"), "gfx1030");
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 6600 (RADV NAVI23)"), "gfx1034");
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 7900 GRE (RADV NAVI32)"), "gfx1101");
    CHECK_STR(gfx_from_radv_name("AMD Radeon Graphics (RADV YELLOW_CARP)"), "gfx1035");
    CHECK_STR(gfx_from_radv_name("AMD Radeon Graphics (RADV GC_10_3_7)"), "gfx1036");
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 9070 (RADV MENU_2)"), "gfx1151");

    // ---- the newer Mesa spelling: the gfx token sits in the name directly --------------------------------
    CHECK_STR(gfx_from_radv_name("AMD Radeon RX 7900 XT (gfx1100)"), "gfx1100");
    CHECK_STR(gfx_from_radv_name("AMD Radeon Graphics (gfx1150)"), "gfx1150");

    // ---- refusals: never a WRONG gfx, only "" ------------------------------------------------------------
    CHECK_STR(gfx_from_radv_name(nullptr), "");
    CHECK_STR(gfx_from_radv_name(""), "");
    CHECK_STR(gfx_from_radv_name("llvmpipe (LLVM 21.1.0, 256 bits)"), "");
    CHECK_STR(gfx_from_radv_name("Radeon RX Vega (RADV VEGA10)"), "");   // GCN: out of scope, no row
    CHECK_STR(gfx_from_radv_name("AMD Radeon Graphics (gfx12345)"), "");  // five digits is not a gfx token
    CHECK_STR(gfx_from_radv_name("(RADV UNKNOWN1)"), "");                 // codename not in the table

    // ---- the PCI-id fallback --------------------------------------------------------------------------------
    CHECK_STR(gfx_from_pci(0x73BF), "gfx1030");   // [verified] the working card, id printed beside NAVI21
    CHECK_STR(gfx_from_pci(0x744C), "gfx1102");   // [verified] the second card (name capture pending)
    CHECK_STR(gfx_from_pci(0x7470), "gfx1100");
    CHECK_STR(gfx_from_pci(0x7550), "gfx1201");
    CHECK_STR(gfx_from_pci(0xDEAD), "");          // unknown ids get "", never a guess
    CHECK_STR(gfx_from_pci(0), "");

    // ---- compute units (report only; 0 tolerated downstream) ------------------------------------------------
    CHECK(cu_count_for_name("AMD Radeon RX 6900 XT (RADV NAVI21)") == 80);   // [verified: the card's real CU count]
    CHECK(cu_count_for_name("AMD Radeon RX 7600 (RADV NAVI33)") == 32);
    CHECK(cu_count_for_name("amd radeon rx 7900 xtx") == 96);                // case-insensitive
    CHECK(cu_count_for_name("llvmpipe (LLVM 21.1.0, 256 bits)") == 0);
    CHECK(cu_count_for_name(nullptr) == 0);

    // ---- the hardware gate: AMD + RADV + a DRM render node, nothing else ------------------------------------
    CHECK(is_hardware_device(0x1002, 0x73BF, "AMD Radeon RX 6900 XT (RADV NAVI21)", "RADV_NAVI21", true));
    CHECK(!is_hardware_device(0x1002, 0x73BF, "AMD Radeon RX 6900 XT (RADV NAVI21)", "RADV_NAVI21", false));
    CHECK(!is_hardware_device(0x10005, 0, "llvmpipe (LLVM 21.1.0, 256 bits)", "llvmpipe", false));  // [verified]
    CHECK(!is_hardware_device(0x8086, 0x56a5, "Intel Arc A770 (ANV)", "Intel Vulkan", true));       // foreign
    CHECK(!is_hardware_device(0x1002, 0x73BF, "AMD Radeon RX 6900 XT", "radeon (legacy DRM)", true));
    CHECK(!is_hardware_device(0x1002, 0x73BF, "AMD Radeon RX 6900 XT", nullptr, true));
    // llvmpipe claiming a node anyway (defensive): vendor alone must not pass
    CHECK(!is_hardware_device(0x1002, 0, "llvmpipe (LLVM 21.1.0)", "llvmpipe", true));

    // ---- declared_subgroup_size: the SPIR-V word scan ---------------------------------------------------------
    // A module that declares 32: header + OpExecutionMode(entry id=1, mode SubgroupSize=35, literal 32) - the
    // words spirv-as emits for a pin (op 16, wc 4; verified against glslc's real modules, where the same walk
    // reads LocalSize op 16 mode 17 wc 6).
    const uint32_t declares32[] = {0x07230203u, 0x00010600u, 0u, 1u, 0u, (4u << 16) | 16u, 1u, 35u, 32u};
    CHECK(declared_subgroup_size(declares32, sizeof declares32) == 32);
    uint32_t declares64[9];
    std::copy(std::begin(declares32), std::end(declares32), declares64);
    declares64[8] = 64u;
    CHECK(declared_subgroup_size(declares64, sizeof declares64) == 64);
    // A real LocalSize instruction (mode 17, wc 6: the encoding glslc writes) is not a subgroup declaration.
    const uint32_t localsize[] = {0x07230203u, 0x00010600u, 0u, 1u, 0u, (6u << 16) | 16u, 1u, 17u, 32u, 1u, 1u};
    CHECK(declared_subgroup_size(localsize, sizeof localsize) == 0);
    // garbage in, "not declared" out - the function may never read out of bounds or throw
    CHECK(declared_subgroup_size(nullptr, 0) == 0);
    CHECK(declared_subgroup_size(declares32, 8) == 0);                     // too short / no magic at 8
    CHECK(declared_subgroup_size(declares32, sizeof declares32 - 2) == 0);  // not a word multiple
    const uint32_t bad_magic[] = {0xDEADBEEFu, 1u, 2u, 3u, 4u};
    CHECK(declared_subgroup_size(bad_magic, sizeof bad_magic) == 0);
    const uint32_t truncating[] = {0x07230203u, 0x00010600u, 0u, 1u, 0u, (9u << 16) | 16u, 1u};
    CHECK(declared_subgroup_size(truncating, sizeof truncating) == 0);      // word count runs past the end

    if (g_fail) {
        std::printf("vulkan_selection_cpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("vulkan_selection_cpu_test: all selection-table rows hold\n");
    return 0;
}
