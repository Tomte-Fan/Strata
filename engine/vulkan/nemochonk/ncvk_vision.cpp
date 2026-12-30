// ncvk_vision.cpp - NcxVision (ncx_vision.hpp: the Pixtral picture encoder of the NemoChonk Vision pack) for the Vulkan engine.
//
// The encoder runs on the processor: ncx_vision_cpu.cpp, the same code (and the same rows) as the HIP engine's --vision-mode cpu, which is
// what Strata picks on a discrete card under 40 GB there.  `use_gpu` is refused: the card's reader is VisionGpu (ncvk_vision.hpp).
#include "ncx_vision.hpp"

#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

struct NcxVisionImpl {
    ncxv::CpuVision c;
};

NcxVision::NcxVision() = default;
NcxVision::~NcxVision() = default;

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err) {
    err.clear();
    impl.reset();
    if (use_gpu) {
        err = "NcxVision is the processor's reader here (the card's: ncvk_vision.hpp)";
        return false;
    }
    ncx::Pack pk;
    if (!pk.open(vision_pack, err)) return false;
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        return false;
    }
    std::unique_ptr<NcxVisionImpl> p(new NcxVisionImpl());
    p->c.threads = threads;
    p->c.round_bf16 = !fp32_activations;
    if (!p->c.load(pk, err)) return false;
    impl = std::move(p);
    return true;
}

bool NcxVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err,
                       const std::function<bool()>& cancel_fn) {
    err.clear();
    if (!impl) {
        err = "vision encoder not loaded";
        return false;
    }
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28 (got " + std::to_string(h) + "x" + std::to_string(w) + ")";
        return false;
    }
    grid_h = h / 28;
    grid_w = w / 28;
    return impl->c.encode(chw, h, w, out, last_ms, err, cancel_fn);
}

size_t NcxVision::vram_bytes() const { return 0; }
size_t NcxVision::ram_bytes() const { return impl ? impl->c.ram_bytes() : 0; }
bool NcxVision::on_gpu() const { return false; }
