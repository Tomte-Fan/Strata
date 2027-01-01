// ncvk_engine.cpp - see ncvk_engine.hpp (a port of engine/src/nemochonk/sycl/ncsy/ncsy_engine.cpp)
#include "ncvk_engine.hpp"

#include "strata/gpu/vulkan.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <numeric>

#include "ncx_pack.hpp"
#include "ncvk_mtp.hpp"

namespace ncvk {

static double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

static float rd_half(const uint8_t* p) {
    const uint16_t h = static_cast<uint16_t>(p[0] | (p[1] << 8));
    const uint32_t s = (h >> 15) & 1u, e = (h >> 10) & 31u, m = h & 1023u;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(static_cast<float>(m | 1024u), static_cast<int>(e) - 25);
    return s ? -v : v;
}
static float div255(uint8_t u) { return static_cast<float>(static_cast<double>(u) / 255.0); }
// round to nearest even fp16 bits (the sycl::half conversion of the SYCL engine)
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t e = static_cast<int32_t>((x >> 23) & 255u) - 127 + 15;
    uint32_t m = x & 0x7FFFFFu;
    if (((x >> 23) & 255u) == 255u) return static_cast<uint16_t>(sign | 0x7C00u | (m ? 0x200u : 0u));
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return static_cast<uint16_t>(sign);
        m |= 0x800000u;
        const int shift = 14 - e;
        uint32_t r = m >> shift;
        const uint32_t rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1);
        if (rem > half || (rem == half && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}

Engine::Engine() {
    if (gpu::stream_create(&q.s) != gpu::kSuccess || gpu::stream_create(&qc.s) != gpu::kSuccess)
        throw std::runtime_error("no Vulkan device (stream creation failed)");
    for (auto& e : ev_flush) if (gpu::event_create(&e) != gpu::kSuccess) throw std::runtime_error("event creation failed");
    // expert copies on a copy (SDMA) queue of their own: 27 GB/s from pinned memory there, ~10 on the compute queue (RX 7900 XTX)
    if (!std::getenv("NCVK_COPY_ON_COMPUTE")) gpu::vulkan::stream_own_queue(qc.s);
    if (gpu::event_create(&ev_dec) != gpu::kSuccess || gpu::event_create(&ev_dec) != gpu::kSuccess) throw std::runtime_error("event creation failed");
}

// S8_K superblocks [fp16 D][4 x u8 group scale][256 x int8] -> int8 [N][K] followed by fp16 group scales [N][K/64] (D * scale / 255)
void repack_s8k(const uint8_t* src, int N, int K, uint8_t* dst) {
    const int nsb = K >> 8;
    int8_t* wq = reinterpret_cast<int8_t*>(dst);
    uint16_t* sc = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(N) * K);
    const int nth = static_cast<int>(std::max(1u, std::min(8u, std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([=]() {
            for (int n = ti; n < N; n += nth) {
                for (int i = 0; i < nsb; ++i) {
                    const uint8_t* bp = src + (static_cast<size_t>(n) * nsb + i) * 262;
                    const float D = rd_half(bp);
                    std::memcpy(wq + static_cast<size_t>(n) * K + static_cast<size_t>(i) * 256, bp + 6, 256);
                    for (int g = 0; g < 4; ++g) {
                        const float eff = D * (div255(bp[2 + g]));
                        sc[static_cast<size_t>(n) * (K >> 6) + i * 4 + g] = f32_to_f16(eff);
                    }
                }
            }
        });
    }
    for (auto& t : th) t.join();
}

// the cards the loans to the expert cache were measured on: on by default there
static bool loans_measured() {
    gpu::DeviceProp dp{};
    if (gpu::get_device_properties(&dp, 0) != gpu::kSuccess) return false;
    for (const char* k : {"GFX1201", "9070", "NAVI21", "6900", "7900 XTX"}) if (std::strstr(dp.name, k)) return true;
    return false;
}

// ... and the values that leave a chat more cached experts, on by default on the same cards (2027-01-01, --ctx 32768 with --dmtp5, the same
// greedy replies; tok/s before -> after, chat / sampled at temperature 0.7):
//   RX 7900 XTX 138-141 / 115 -> 147 / 130     RX 6900 XT 64.0 / 60.9 -> 67.3 / 64.5     RX 9070 XT chat 90.7 -> 101.6
// (the sampled figures with the candidates picked on the card, nc_cand.comp)
static int env_or(const char* n, int dflt) { const char* e = std::getenv(n); return e ? std::atoi(e) : dflt; }

// ... and those the prompt's early routing and its slices were measured on (Engine::pp_early, Engine::SL)
static bool pp_fast_measured() {
    gpu::DeviceProp dp{};
    if (gpu::get_device_properties(&dp, 0) != gpu::kSuccess) return false;
    return std::strstr(dp.name, "GFX1201") || std::strstr(dp.name, "9070");
}

void Engine::load(const Opts& op) {
    o = op;
    if (const char* e = std::getenv("NCVK_WIN_LOSSY")) o.lossy = std::atoi(e) != 0;  // (lossy verify windows: Opts::lossy)
    CH = o.chunk;
    {
        size_t fb = 0, tb = 0;
        if (gpu::mem_get_info(&fb, &tb) == gpu::kSuccess && tb >= fb) others_gib = static_cast<double>(tb - fb) / 1073741824.0;
    }
    if (!mf.open(o.pack)) throw std::runtime_error("cannot open pack " + o.pack);
    if (std::memcmp(mf.p, "STRATA\0\1", 8) != 0) throw std::runtime_error("not a .strata pack");
    for (int i = 0; i < 6; ++i) {
        std::memcpy(&sec[i][0], mf.p + 0x20 + 64 * i, 8);
        std::memcpy(&sec[i][1], mf.p + 0x20 + 64 * i + 8, 8);
    }
    // index: from the pack's own manifest (Section 0), or from a flat text index (dev: make_idx.py) when --idx is given
    if (o.idx.empty()) {
        ncx::Pack pk;
        std::string err;
        if (!pk.open(o.pack, err)) throw std::runtime_error("pack: " + err);
        lids = pk.layer_ids;
        moe_lids = pk.moe_ids;
        for (auto& pt : pk.tensors) {
            Tensor t;
            t.name = pt.name;
            t.code = code_of(pt.fmt);
            t.rows = pt.shape.size() >= 2 ? static_cast<int>(pt.shape[0]) : 1;
            t.cols = pt.shape.empty() ? 0 : static_cast<int>(pt.shape.back());
            t.off = pt.off - sec[1][0];
            t.bytes = pt.bytes;
            t.fwht = pt.fwht;
            t.host = mf.p + sec[1][0] + t.off;
            tens[t.name] = t;
        }
        prior.resize(pk.experts.size());
        for (size_t i = 0; i < pk.experts.size(); ++i) prior[i] = pk.experts[i].p_hit;
        manifest_text = pk.manifest_text;
        pk.close();
    } else {
        std::ifstream f(o.idx);
        if (!f) throw std::runtime_error("cannot open idx " + o.idx);
        std::string line;
        while (std::getline(f, line)) {
            if (line.size() < 3) continue;
            std::istringstream ss(line.substr(2));
            if (line[0] == 'L') { int l; ss >> l; lids.push_back(l); }
            else if (line[0] == 'M') { int l; ss >> l; moe_lids.push_back(l); }
            else if (line[0] == 'T') {
                Tensor t;
                std::string fmt;
                int fw;
                ss >> t.name >> fmt >> t.rows >> t.cols >> t.off >> t.bytes >> fw;
                t.code = code_of(fmt);
                t.fwht = fw != 0;
                t.host = mf.p + sec[1][0] + t.off;
                tens[t.name] = t;
            }
        }
    }
    sec4 = mf.p + sec[4][0];
    if (sec[3][1] >= 14336 * 32) {
        ents.resize(14336);
        std::memcpy(ents.data(), mf.p + sec[3][0], 14336 * 32);
    }
    if (prior.size() != ents.size()) {  // dev idx path (or no manifest prior): the Section 2 strp_prior_f32 at the start of the section
        prior.assign(ents.size(), 0.f);
        if (sec[2][1] >= ents.size() * 4) std::memcpy(prior.data(), mf.p + sec[2][0], ents.size() * 4);
    }
    // upload the trunk (everything except what the host reads itself) into one device arena
    const double t0 = now_s();
    // S8_K trunk matrices are repacked while they are uploaded (int8 [N][K] + fp16 group scales: 16-byte aligned loads in the decode GEMV)
    if (!std::getenv("NCVK_NO_S8R")) {
        for (auto& kv : tens) {
            Tensor& t = kv.second;
            if (t.code == C_S8K && kv.first != "tok_embeddings.weight" && t.rows > 0 && t.cols % 256 == 0) {
                t.repack = true;
                t.code = C_S8R;
                t.bytes = mat_bytes(C_S8R, static_cast<size_t>(t.rows), static_cast<size_t>(t.cols));
            }
        }
    }
    // the token embedding table stays in pinned RAM (a token reads one row of it: 4 KiB over PCIe); its VRAM goes to the expert pool.
    // NCVK_EMBED_VRAM=1 keeps it on the card.
    const bool embed_host = !std::getenv("NCVK_EMBED_VRAM") && tens.count("tok_embeddings.weight");
    if (embed_host) {
        Tensor& t = tens.at("tok_embeddings.weight");
        uint8_t* h = halloc<uint8_t>(t.bytes);
        if (!h) throw std::runtime_error("pinned allocation for the token embeddings failed");
        std::memcpy(h, t.host, t.bytes);
        t.dev = h;
        std::fprintf(stderr, "[ncvk] token embeddings in pinned RAM (%.2f GiB)\n", t.bytes / 1073741824.0);
    }
    auto on_card = [&](const std::string& name, const Tensor& t) {
        if (embed_host && name == "tok_embeddings.weight") return false;
        return t.code != 21 || name == "sq.e8p_tables";
    };
    size_t total = 0;
    for (auto& kv : tens) if (on_card(kv.first, kv.second)) total += (kv.second.bytes + 255) & ~size_t(255);
    uint8_t* arena = dalloc<uint8_t>(total);
    trunk_bytes = total;
    size_t cur_off = 0;
    for (auto& kv : tens) {
        Tensor& t = kv.second;
        if (!on_card(kv.first, t)) continue;
        t.dev = arena + cur_off;
        cur_off += (t.bytes + 255) & ~size_t(255);
        std::vector<uint8_t> tmp;
        const uint8_t* srcp = t.host;
        if (t.repack) {
            tmp.resize(t.bytes);
            repack_s8k(t.host, t.rows, t.cols, tmp.data());
            srcp = tmp.data();
        }
        // copy in <=256 MiB pieces
        for (uint64_t c = 0; c < t.bytes; c += (256u << 20)) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(256u << 20, t.bytes - c));
            q.memcpy(t.dev + c, srcp + c, n);
        }
        q.wait();
    }
    e8p = tens.at("sq.e8p_tables").dev;
    init(e8p);
    std::fprintf(stderr, "[ncvk] trunk %.2f GiB uploaded in %.1fs (%zu tensors)\n", total / 1073741824.0, now_s() - t0, tens.size());

    pp_fast = pp_fast_measured();
    if (const char* e = std::getenv("NCVK_PP_EARLY")) pp_fast = std::atoi(e) != 0;
    if (CH <= 0) {
        // the prompt buffers grow with the chunk (~0.9 MiB a row), and what they take is taken from the expert pool.  A card with little
        // VRAM (under 14 GiB free here: the 16 GB cards) reads the prompt 1024 rows at a time without the loan
        // below and 2048 with it, every other card 2048 and 4096.  --chunk / --tmax sets it.
        //   RX 6900 XT, 2026-12-20, --ctx 32768: 2048 -> 1024 rows gives 3123 -> 3509 resident experts, decode 49.3 -> 51.1 tok/s
        //     (4096 + 256), 8 chats x 200 50.2 -> 52.3, prompt 1200 -> 971 tok/s (HIP 0.1.85: 380 / 48.8)
        //   RX 9070 XT, 2026-12-20, the resident experts computed beside the miss copy: 3084 -> 3472 resident experts, 8 chats x 200
        //     63.3 -> 66.5 tok/s, 4096-token prompt ~1830 -> ~1390 tok/s (HIP from main, gfx1201: 64.2-65.1 / 576-608)
        //   With the prompt rows lent to the expert cache between prompts (kLoanPrompt) 2048 rows cost a small card's chats next to nothing:
        //   RX 6900 XT, 2026-12-28: an 8048-token prompt 796 -> 1072 tok/s, decode after it 57.4 -> 56.5, an 8-turn conversation 60.4 -> 60.1
        //   RX 9070 XT, 2026-12-28: an agent's turns of ~1850 new tokens 1.82-2.10 -> 1.27-1.56 s to the first token, decode in them
        //     87.3 -> 89.2, a conversation 73.8 -> 72.6, 8 chats 74.7 -> 74.2; the same tokens on both
        const double fgc = free_gib();
        const char* pl = std::getenv("NCVK_PROMPT_LOAN");
        const bool lent = pl ? std::atoi(pl) != 0 : loans_measured();
        //     --ctx 131072: that prompt 1054 -> 1521 tok/s, decode after it 88.8 -> 85.7, the conversation 71.9 -> 70.5
        //   4096 rows, 2026-12-28, the same tokens.  RX 7900 XTX: an 8048-token prompt 1945 -> 2310 tok/s (HIP 0.1.96: 2331), the 200 tokens after
        //     it 144.5 -> 136.8 tok/s, prompt and a reply of 943 tokens 8.84 -> 8.26 s, a conversation 121.4 -> 119.7; --ctx 131072: 1845 -> 2212.
        //     Not on the 16 GB cards: at --ctx 131072 the RX 6900 XT gains 6% of the prompt for 4% of a conversation, the RX 9070 XT's
        //     conversation falls from 70.5 to 57.8 tok/s
        //     RX 9070 XT, --ctx 32768, 2026-12-29 (missed experts over the copy queue): strata_bench's 4K and 16K prompts 2430 -> 2606 and 2346 ->
        //     2514 tok/s, but its drafted agent turns 204 / 196 -> 182 / 180 tok/s
        const bool small = fgc > 0 && fgc < 14.0;
        //     In slices (Engine::SL) 4096 rows take what 2048 took (7.18 GiB of experts against 7.36), 2026-12-29, the same replies: 4000 and 16000
        //     new tokens 1730 -> 2160 and 1630 -> 2015 tok/s, and with the chunk routed early 2590 and 2371
        CH = lent ? (small && !pp_fast ? 2048 : 4096) : (small ? 1024 : 2048);
    }
    {
        const char* e = std::getenv("NCVK_PP_SLICE");
        const int v = e ? std::atoi(e) : pp_fast ? 1024 : 0;
        SL = v > 0 ? std::min(CH, std::max(128, v / 64 * 64)) : CH;
        HB = SL < CH ? std::min(CH, std::max(SL, 2048)) : CH;  // (hbuf and y1 hold a picture's patches too: as with a 2048-row chunk)
        Y1R = HB;
    }
    alloc_state();
    if (!o.dmtp5.empty()) o.spec = true;
    if (o.spec) alloc_spec();  // (before the expert pool: the pool gets what is left)
    if (!o.dmtp5.empty()) mtp_load(*this, o.dmtp5);  // (the same)

    // expert pool
    exp_dev.assign(28 * 512, nullptr);
    size_t maxbody = 0;
    for (auto& e : ents) maxbody = std::max<size_t>(maxbody, e.body_bytes);
    scratch_bytes = (maxbody + 255) & ~static_cast<size_t>(255);
    // one block: the decode step's miss ring addresses the slots as base + i * scratch_bytes
    // a step on a 16 GiB card misses ~70 experts (RX 6900 XT, 8 GiB pool): past the ring's slots a miss is read over PCIe at half the
    // copy's speed, so a smaller pool gets 128 slots (as HIP's scratch); NCVK_RING_SLOTS sets it.  With the pipelined admissions a step
    // takes half of the ring: 192 slots there, 128 on a bigger card (RX 9070 XT, 8 chats x 200: 66.3-66.5 with 128 and no pipeline,
    // 66.8 with 192 and the pipeline, 63.8 with 128 and the pipeline)
    {
        const char* rs = std::getenv("NCVK_RING_SLOTS");
        const double fg0 = free_gib();
        pipe_wanted = promo_pipe_wanted(fg0);
        nring = rs ? std::max(kScratch, std::min(512, std::atoi(rs)))
                   : (fg0 > 0 && fg0 < 14.0 ? (pipe_wanted ? 192 : 128) : (pipe_wanted ? 128 : kScratch));
        // a decode step keeps nstep of them and lends the rest to the expert cache until the next prompt (NCVK_RING_STEP; NCVK_RING_STEP=512:
        // none lent).  RX 9070 XT, --dmtp5 server at --ctx 32768, 2027-01-01, 192 -> 64 of 192: chat 89.4-89.7 -> 91.3 tok/s, the same
        // tokens and prompt speed; 64 slots for the prompt too: chat 92.6, a 9821-token prompt 3151 -> 2721 tok/s.  16 with the other values of
        // loans_measured(): measured together with them; the RX 6900 XT 67.3 -> 62.3, so the other cards keep theirs
        const char* st = std::getenv("NCVK_RING_STEP");
        nstep = st ? std::max(16, std::min(nring, std::atoi(st))) : pipe_wanted && fg0 > 0 && fg0 < 14.0 && loans_measured() ? 16 : nring;
        std::fprintf(stderr, "[ncvk] decode miss ring: %d slots of %.2f MiB (a prompt chunk: %d)\n", nstep, scratch_bytes / 1048576.0, nring);
    }
    scratch[0] = dalloc<uint8_t>(scratch_bytes * static_cast<size_t>(nring));
    if (nstep < nring) {
        LoanGroup& G = lg[kLoanRing];
        G.on = true;
        G.fill = true;  // (started empty, the first replies after a start ran slower: 85.6 tok/s)
        G.name = "the prompt's landing slots";
        G.loans.push_back(Loan{scratch[0] + scratch_bytes * static_cast<size_t>(nstep), scratch_bytes * static_cast<size_t>(nring - nstep), nullptr});
    }
    for (int i = 1; i < kScratch; ++i) scratch[i] = scratch[0] + scratch_bytes * i;
    for (int i = 0; i < kScratch; ++i) if (!(pin[i] = halloc<uint8_t>(scratch_bytes))) throw std::runtime_error("pinned staging allocation failed");
    tiles_cap = 2 * (static_cast<size_t>(CH) * 10 / 8 + 1100);
    tiles_d = dalloc<Tile>(tiles_cap);
    tiles_h = halloc<Tile>(tiles_cap);
    idx_h = halloc<int32_t>(static_cast<size_t>(CH) * 10);
    rows_h = halloc<int32_t>(static_cast<size_t>(CH) * 10);
    pos_h = halloc<int32_t>(static_cast<size_t>(CH) * 10);
    rf1_h = halloc<uint8_t>(static_cast<size_t>(CH) * 10);
    rf2_h = halloc<uint8_t>(static_cast<size_t>(CH) * 10);
    if (!idx_h || !rows_h || !pos_h || !rf1_h || !rf2_h) throw std::runtime_error("pinned prompt lists: allocation failed");
    if (gpu::event_create(&ev_route) != gpu::kSuccess) throw std::runtime_error("event creation failed");
    // (the verify windows keep their missed experts in y1's first lring_slots() expert slots: the layer ring, n_lring)
    y1 = dalloc_rows(static_cast<size_t>(Y1R), 10 * 4096, o.spec ? std::max<size_t>(16, static_cast<size_t>(lring_slots()) * scratch_bytes / (10 * 4096 * 4) + 1) : 16);
    xall = dalloc_rows(static_cast<size_t>(CH), 10 * 768);
    rf1_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    rf2_d = dalloc<uint8_t>(static_cast<size_t>(CH) * 10);
    pool = new Pool(std::max(2u, std::min(12u, std::thread::hardware_concurrency() / 2)));
    // a verify window (Opts::spec) takes up to kHistSlots tokens' experts through these: 10 a token
    const size_t vr = o.spec ? kHistSlots : 1;
    items_d = dalloc<MultiItem>(20 * vr);
    items_h = halloc<MultiItem>(20 * vr);
    xin10 = dalloc<float>(10 * vr * 768);
    h10 = dalloc<float>(10 * vr * 4096);
    {
        size_t bad_al = 0;
        for (auto& e : ents) if (e.w2_off % 8) ++bad_al;
        g_multi_lc = bad_al == 0 && !std::getenv("NCVK_OLD_MULTI");
        std::fprintf(stderr, "[ncvk] lane-contiguous expert GEMV: %s (slabs with w2_off %% 8 != 0: %zu)\n", g_multi_lc ? "on" : "off", bad_al);
    }
    uniform_flags = !ents.empty();
    for (auto& e : ents) if (e.flags != 3) uniform_flags = false;
    std::fprintf(stderr, "[ncvk] expert flags uniform (FWHT on w1 and w2): %d\n", uniform_flags ? 1 : 0);
    double fg = free_gib();
    // kept free: 0.6 GiB, or 0.2 on a card nothing else uses (a desktop's programs come and go: with them on the card the driver would move
    // buffers out of the VRAM); --reserve-gib and NCVK_RESERVE_GIB set it
    if (const char* e = std::getenv("NCVK_RESERVE_GIB")) o.reserve_gib = std::atof(e);
    else if (o.reserve_gib < 0) o.reserve_gib = loans_measured() && others_gib >= 0 && others_gib < 0.25 ? 0.2 : 0.6;
    std::fprintf(stderr, "[ncvk] VRAM kept free: %.2f GiB (other programs use %.2f GiB)\n", o.reserve_gib, others_gib);
    double budget = fg > 0 ? fg - o.reserve_gib : 20.0;
    if (o.pool_gib >= 0) budget = std::min(budget, o.pool_gib);
    if (o.vram_gib > 0) budget = std::min(budget, o.vram_gib - tracked_bytes / 1073741824.0);
    std::fprintf(stderr, "[ncvk] VRAM free %.2f GiB after trunk+state+buffers (tracked %.2f GiB); expert pool budget %.2f GiB\n", fg, tracked_bytes / 1073741824.0, budget);
    if (!ents.empty() && budget > 0.1) {
        std::vector<int> order(ents.size());
        std::iota(order.begin(), order.end(), 0);
        // residency prior: Section 2 strp_prior_f32 [28][512] at the start of the section (Section 3 aux0/aux1 are the w1/w2 byte lengths).
        // The pool's slabs differ in size (1.6 to 3.2 MiB): seeding by prior per byte fits more of the likely experts in the same VRAM
        // (RX 9070 XT: 3705 slots against 3394, decode hit rate 84.6% against 78.8% on the greedy chat)
        if (const char* e = std::getenv("NCVK_SEED")) seed_mode = std::atoi(e) != 0 ? 1 : 0;
        if (seed_mode == 0) {
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        } else {
            std::vector<double> dens(ents.size());
            for (size_t g = 0; g < ents.size(); ++g) dens[g] = static_cast<double>(prior[g]) / static_cast<double>(std::max<uint32_t>(1u, ents[g].body_bytes));
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dens[a] > dens[b]; });
        }
        seed_rank.assign(ents.size(), -1);
        for (size_t r = 0; r < order.size(); ++r) seed_rank[static_cast<size_t>(order[r])] = static_cast<int>(r);
        const size_t chunk_sz = 1u << 30;
        uint8_t* cur_chunk = nullptr;
        size_t used = 0, cap = 0, chunk_alloc = 0;
        const size_t bud = static_cast<size_t>(budget * 1073741824.0);
        constexpr size_t kAhead = 32;   // experts asked from the disk before their copy (about 80 MB)
        for (size_t r = 0; r < std::min(kAhead, order.size()); ++r) map_willneed(sec4 + ents[order[r]].body_off, ents[order[r]].body_bytes);
        for (size_t r = 0; r < order.size(); ++r) {
            const int i = order[r];
            const size_t bb = ents[i].body_bytes;
            if (pool_bytes + bb > bud) continue;
            if (r + kAhead < order.size() && pool_bytes + bb * kAhead < bud) map_willneed(sec4 + ents[order[r + kAhead]].body_off, ents[order[r + kAhead]].body_bytes);
            if (!cur_chunk || used + bb > cap) {
                // A whole GiB chunk past the free VRAM is cut to what is left of the budget (+1 MiB for the slabs' 16-byte alignment).
                // Whole chunks went up to 1 GiB past the budget: RX 9070 XT, reserve 0.6, an 8.38 GiB pool in 9 GiB with 8.98 GiB free.
                // The server then used 15.91 of 15.92 GiB of VRAM, and when another program held some, about 1 GiB of ours went to GTT
                // (the conversation phase 100.4 tok/s against 108.9 when it fit).  Where a whole chunk fits (RX 7900 XTX, RX 6900 XT at
                // reserve 0.6) the pool is as before.
                const bool whole = fg <= 0 || chunk_alloc + chunk_sz <= static_cast<size_t>(fg * 1073741824.0);
                cap = std::max(whole ? chunk_sz : std::min(chunk_sz, bud - pool_bytes + (static_cast<size_t>(1) << 20)), bb);
                try { cur_chunk = dalloc<uint8_t>(cap); } catch (...) { break; }
                chunk_alloc += cap;
                used = 0;
            }
            exp_dev[i] = cur_chunk + used;
            used += (bb + 15) & ~static_cast<size_t>(15);  // 16-byte aligned slabs (vector loads in the expert GEMV)
            pool_bytes += bb;
            q.memcpy(exp_dev[i], sec4 + ents[i].body_off, bb);
            ++n_resident;
            if ((n_resident & 255) == 0) q.wait();
        }
        q.wait();
    }
    std::fprintf(stderr, "[ncvk] experts resident %d / %zu (%.2f GiB), load done %.1fs\n", n_resident, ents.size(), pool_bytes / 1073741824.0, now_s() - t0);
    // RAM tier: the non-resident experts, hottest first, in pinned host memory (copied to VRAM straight from there on a miss)
    exp_host.assign(ents.size(), nullptr);
    if (!ents.empty()) {
        double ram_budget = o.ram_gib;
        if (ram_budget < 0) {
            // MemAvailable less 8 GiB (the server passes --ram-gib, computed the same way as for the other engines)
            double avail = 0;
            if (FILE* f = std::fopen("/proc/meminfo", "r")) {
                char line[256];
                while (std::fgets(line, sizeof line, f)) {
                    unsigned long long kb = 0;
                    if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) avail = kb / 1048576.0;
                }
                std::fclose(f);
            }
            ram_budget = avail - 8.0;
            std::fprintf(stderr, "[ncvk] available RAM %.2f GiB\n", avail);
        }
        std::fprintf(stderr, "[ncvk] RAM tier budget %.2f GiB\n", ram_budget);
        if (ram_budget > 0.1) {
            std::vector<int> order, res;
            for (size_t i = 0; i < ents.size(); ++i) (exp_dev[i] ? res : order).push_back(static_cast<int>(i));
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
            // then the VRAM-resident experts, coldest first: a copy in RAM is what lets the decode cache evict one (promote_step)
            std::stable_sort(res.begin(), res.end(), [&](int a, int b) { return prior[a] < prior[b]; });
            if (!std::getenv("NCVK_NO_PROMOTE")) order.insert(order.end(), res.begin(), res.end());
            const size_t bud = static_cast<size_t>(ram_budget * 1073741824.0);
            const size_t chunk_sz = 256u << 20;
            uint8_t* cur = nullptr;
            size_t used = 0, cap = 0;
            std::vector<std::pair<uint8_t*, int>> todo;
            for (int i : order) {
                const size_t bb = ents[i].body_bytes;
                if (ram_bytes + bb > bud) continue;
                if (!cur || used + bb > cap) {
                    cap = std::max(chunk_sz, bb);
                    cur = halloc<uint8_t>(cap);
                    if (!cur) break;
                    used = 0;
                }
                exp_host[i] = cur + used;
                used += (bb + 15) & ~static_cast<size_t>(15);  // 16-byte aligned slabs (vector loads in the expert GEMV)
                ram_bytes += bb;
                todo.push_back({exp_host[i], i});
            }
            pool->run(static_cast<int>(todo.size()), [&](int k) {
                const ExpertEntry& e = ents[todo[k].second];
                map_willneed(sec4 + e.body_off, e.body_bytes);
                std::memcpy(todo[k].first, sec4 + e.body_off, e.body_bytes);
            });
            n_ram = static_cast<int>(todo.size());
        }
    }
    std::fprintf(stderr, "[ncvk] RAM tier: %d experts (%.2f GiB pinned), total load %.1fs\n", n_ram, ram_bytes / 1073741824.0, now_s() - t0);
    // no-sync decode: possible when every expert is in VRAM or in pinned host RAM (kernels read the pinned slabs over PCIe)
    async_ok = uniform_flags && !ents.empty() && !std::getenv("NCVK_NO_ASYNC");
    for (size_t i = 0; async_ok && i < ents.size(); ++i) if (!exp_dev[i] && !exp_host[i]) async_ok = false;
    if (async_ok) {
        std::vector<ExpDev> h(ents.size());
        for (size_t i = 0; i < ents.size(); ++i) {
            const ExpertEntry& e = ents[i];
            ExpDev d{};
            d.ptr = addr(exp_dev[i] ? exp_dev[i] : exp_host[i]);
            static const int abl = std::getenv("NCVK_ABL") ? std::atoi(std::getenv("NCVK_ABL")) : 0;
            if ((abl & 8) && !exp_dev[i]) d.ptr = addr(scratch[0]);  // timing experiment only (wrong output): the pinned-RAM experts read from VRAM instead of over PCIe
            d.w2_off = e.w2_off;
            d.w1_code = e.w1_code;
            d.w2_code = e.w2_code;
            d.rot1 = ((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0;
            d.rot2 = ((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0;
            d.vram = exp_dev[i] ? 1 : 0;
            d.bytes = e.body_bytes;
            h[i] = d;
        }
        // the directory in pinned host memory: the host rewrites entries between decode steps (promote_step), the expert-prep kernel
        // reads its 10 entries of a layer over PCIe; NCVK_NO_PROMOTE=1: a device copy, fixed residency
        if (!std::getenv("NCVK_NO_PROMOTE")) ed_h = halloc<ExpDev>(h.size());
        if (ed_h) {
            std::memcpy(ed_h, h.data(), h.size() * sizeof(ExpDev));
            ed_d = ed_h;
            init_cache();
        } else {
            ed_d = dalloc<ExpDev>(h.size());
            q.memcpy(ed_d, h.data(), h.size() * sizeof(ExpDev)).wait();
        }
        // the step's routed ids [moe layer][10], then the scratch slot each one was copied to (-1: none) [moe layer][10]
        hist_d = dalloc<int32_t>(moe_lids.size() * 20);
        hist_h = halloc<int32_t>(moe_lids.size() * 20);
        q.memset(hist_d, 0xFF, moe_lids.size() * 20 * 4).wait();  // -1: no ring slot
        ring_ents = dalloc<CopyEnt>(30 * vr);  // three an expert: its w1 part, then the two halves of the rest
        ring_cnt = dalloc<uint32_t>(o.spec ? 16 : 1);
        if (o.spec) {
            vitems_d = dalloc<VItem>(2 * 10 * kHistSlots);
            whist_d = dalloc<int32_t>(moe_lids.size() * 160);
            whist_h = halloc<int32_t>(moe_lids.size() * 160);
            n_lring = static_cast<int>(std::min<size_t>(static_cast<size_t>(Y1R) * 10 * 4096 * 4 / scratch_bytes, static_cast<size_t>(lring_slots())));
            // NCVK_WIN_LRING=N: at most N layer ring slots (0: the misses past the step's ring are read from pinned RAM in the product)
            uint32_t c[16] = {0, 0, static_cast<uint32_t>(n_lring)};  // ([8..14]: the lent slots, nc_moe_vdedup.comp)
            const uint64_t a = addr(y1);
            std::memcpy(c + 4, &a, 8);
            q.memcpy(ring_cnt, c, sizeof c).wait();
            if (ed_h) lend_init();  // (after the cache: init_cache above)
            std::fprintf(stderr, "[ncvk] verify windows: experts grouped by expert, a layer ring of %d slots in the prompt scratch\n", n_lring);
            win_stat = std::getenv("NCVK_WIN_STATS") != nullptr;
        }
        f1_d = dalloc<uint8_t>(std::max<size_t>(32, 10 * vr));
        f2_d = dalloc<uint8_t>(std::max<size_t>(32, 10 * vr));
        promo_pipe = ed_h && nstep >= 32 && pipe_wanted;
        if (o.spec) promo_w = 10 * kHistSlots;
        if (promo_pipe) promo_h = halloc<CopyEnt>(moe_lids.size() * promo_w);
        ones_d = dalloc<uint8_t>(32);
        q.memset(ones_d, 1, 32).wait();
        cnt_d = dalloc<uint32_t>(2);
        q.memset(cnt_d, 0, 8).wait();
        dma_init();
    }
    std::fprintf(stderr, "[ncvk] no-sync decode MoE: %s\n", async_ok ? "on (all experts in VRAM or pinned RAM)" : "off");
}

void Engine::alloc_state() {
    int gi = 0, di = 0;
    for (int lid : lids) {
        const std::string pf = "layers." + std::to_string(lid) + ".";
        if (has(pf + "attention.w_gdp_in.weight")) gdp_idx[lid] = gi++;
        else if (has(pf + "attention.wq.weight")) dsa_idx[lid] = di++;
    }
    for (int i = 0; i < gi; ++i) {
        gdp_S.push_back(dalloc<float>(24 * 64 * 128));
        gdp_prev.push_back(dalloc<float>(3 * 16896));
    }
    for (int i = 0; i < di; ++i) {
        kc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 256));
        vc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 256));
        ikc.push_back(dalloc<float>(static_cast<size_t>(o.max_ctx) * 128));
    }
    // the KV bands and the prompt rows are lent by default on the cards they were measured on (Engine::lg): the RX 9070 XT, the RX 6900 XT
    // (server phases, tok/s without -> with, 2026-12-22: greedy chat 57.4 -> 58.8, sampled 55.9 -> 57.4, conversation 55.1 -> 56.5, long
    // prompt 55.2 -> 56.2; the same tokens), the RX 7900 XTX (--dmtp5 server with the prompt-end admissions, 2026-12-23: conversation
    // 193.1-193.6 -> 206.5-206.9, regenerate 162.7-164.1 -> 173.3-174.7, long prompt 148.8-150.9 -> 158.9-159.3)
    const bool loan_card = loans_measured();
    {
        const char* e = std::getenv("NCVK_KV_LOAN");
        const char* eb = std::getenv("NCVK_KV_BAND");
        const int B = eb ? std::max(1024, std::atoi(eb)) : loan_card ? 2048 : 8192;
        if ((e ? std::atoi(e) != 0 : loan_card) && di > 0 && o.max_ctx >= 2 * B) {
            kv_band = B;
            for (int b = 1; (b + 1) * B <= o.max_ctx; ++b) {
                LoanGroup G;
                G.on = true;
                G.fill = true;
                G.name = "a band of the KV cache";
                for (int i = 0; i < di; ++i) {
                    const size_t p0 = static_cast<size_t>(b) * B;
                    G.loans.push_back(Loan{reinterpret_cast<uint8_t*>(kc[i] + p0 * 256), static_cast<size_t>(B) * 256 * 4, nullptr});
                    G.loans.push_back(Loan{reinterpret_cast<uint8_t*>(vc[i] + p0 * 256), static_cast<size_t>(B) * 256 * 4, nullptr});
                    G.loans.push_back(Loan{reinterpret_cast<uint8_t*>(ikc[i] + p0 * 128), static_cast<size_t>(B) * 128 * 4, nullptr});
                }
                lg.push_back(G);
            }
        }
    }
    const size_t C = CH, S = SL;
    // (the rows past 16 of the bigger ones: group 1 of the loans, Engine::lg)
    st_a = dalloc_rows(C, 3 * D); st_b = dalloc_rows(C, 3 * D); st_m = dalloc_rows(C, 3 * D);
    xa = dalloc_rows(C, D); xb = dalloc_rows(C, D); xt = dalloc_rows(S, 4096);
    proj = dalloc_rows(S, 18528); co = dalloc_rows(S, 16896);
    qn = dalloc_rows(S, 24 * 128); kn = dalloc_rows(S, 72 * 128); beta = dalloc<float>(S * 72); decay = dalloc<float>(S * 24);
    gout = dalloc_rows(S, 24 * 64); gu = dalloc_rows(S, 1536);
    qd = dalloc_rows(S, 4096); ikr = dalloc<float>(S * 128); ato = dalloc_rows(S, 4096);
    glog = dalloc<float>(C * 512); wts = dalloc<float>(C * 10); zin = dalloc_rows(C, 768);
    eo = dalloc_rows(C, 10 * 768); zr = dalloc_rows(C, 768); zn = dalloc_rows(C, 768);
    ur = dalloc_rows(C, 3072); us = dalloc_rows(C, 3072); um = dalloc_rows(C, 3072); uf = dalloc_rows(C, 3072);
    hbuf = dalloc_rows(static_cast<size_t>(HB), 12288); xin = dalloc_rows(C, 768); obuf = dalloc_rows(C, 768);
    emb = dalloc_rows(C, 3072); hfin = dalloc_rows(C, 3072);
    logits = dalloc<float>(static_cast<size_t>(o.logit_rows) * V);
    ids_d = dalloc<int32_t>(C); idx_d = dalloc<int32_t>(C * 10); rows_d = dalloc<int32_t>(C * 10); pos_d = dalloc<int32_t>(C * 10);
    am_d = dalloc<int32_t>(16); sel_d = reinterpret_cast<int32_t*>(dalloc_rows(S, 2048));
    qin = dalloc_rows(S, 3072); qi = dalloc_rows(S, 512); wi = dalloc<float>(S * 4);
    scores = dalloc_rows(S, static_cast<size_t>(o.max_ctx));
    lg[kLoanPrompt].name = "the prompt chunk's rows";
    {
        const char* e = std::getenv("NCVK_PROMPT_LOAN");
        lg[kLoanPrompt].on = lg[kLoanPromptB].on = lg[kLoanPromptC].on = e ? std::atoi(e) != 0 : loan_card;
        lg[kLoanPromptB].name = "the prompt chunk's rows past 512";
        lg[kLoanPromptC].name = "the prompt chunk's rows past 2048";
    }
    dpart = dalloc<float>(16 * 32 * 258);
    dsc = dalloc<float>(16 * 2048);
    cur = st_a; alt = st_b;
    std::fprintf(stderr, "[ncvk] state buffers done, device bytes tracked %.2f GiB (ctx %d, chunk %d, slices of %d)\n", tracked_bytes / 1073741824.0, o.max_ctx, CH, SL);
    reset();
}

// the GDP history of a verify window and its rollback table: kHistSlots states a layer (8 x (786432 + 202752) B = 7.9 MB a layer, 253 MB
// for the 32 GDP layers), the window's unrotated final hidden rows, the argmax readback
void Engine::alloc_spec() {
    const size_t nS = 24 * 64 * 128, nP = 3 * 16896;
    std::vector<CopyEnt> ents;
    const bool spec_loan = !std::getenv("NCVK_SPEC_LOAN") || std::atoi(std::getenv("NCVK_SPEC_LOAN")) != 0;
    lg[kLoanHist].on = lg[kLoanDraftStep].on = lg[kLoanDraftWin].on = spec_loan;
    lg[kLoanHist].name = "the GDP history";
    lg[kLoanDraftStep].name = "the drafter's draft-step weights";
    lg[kLoanDraftWin].name = "the drafter's window weights";
    lg[kLoanDraftStep].fill = lg[kLoanDraftWin].fill = true;
    {
        const char* e = std::getenv("NCVK_HIST_LOAN");
        hist_loan = spec_loan && e && std::atoi(e) != 0;
        if (const char* i = std::getenv("NCVK_HIST_IDLE")) hist_idle = std::max(1, std::atoi(i));
        lg[kLoanHist].fill = std::getenv("NCVK_HIST_FILL") != nullptr;
    }
    // (one buffer each for all the GDP layers: the cache carves its slots over them while a request does not draft)
    const bool wide = env_or("NCVK_WIDE_LOAN", loans_measured()) != 0 && !hist_loan;
    lg[kLoanWide].on = wide;
    lg[kLoanWide].name = "the GDP history of long windows";
    const size_t bS = gdp_S.size() * kHistSlots * nS, bP = gdp_S.size() * kHistSlots * nP;
    float* sh = wide ? dalloc<float>(bS) : reinterpret_cast<float*>(dalloc_loan(bS * 4, nullptr, kLoanHist));
    float* ph = wide ? dalloc<float>(bP) : reinterpret_cast<float*>(dalloc_loan(bP * 4, nullptr, kLoanHist));
    if (wide)
        for (size_t i = 0; i < gdp_S.size(); ++i) {
            float* s0 = sh + i * kHistSlots * nS;
            lg[kLoanHist].loans.push_back(Loan{reinterpret_cast<uint8_t*>(s0), kWideFrom * nS * 4, nullptr});
            lg[kLoanWide].loans.push_back(Loan{reinterpret_cast<uint8_t*>(s0 + kWideFrom * nS), (kHistSlots - kWideFrom) * nS * 4, nullptr});
        }
    for (size_t i = 0; i < gdp_S.size(); ++i) {
        gdp_S_hist.push_back(sh + i * kHistSlots * nS);
        gdp_prev_hist.push_back(ph + i * kHistSlots * nP);
    }
    n_rb = static_cast<int>(2 * gdp_S.size());
    rb_max = static_cast<uint32_t>(nS * 4);
    for (int slot = 0; slot < kHistSlots; ++slot)
        for (size_t i = 0; i < gdp_S.size(); ++i) {
            ents.push_back(CopyEnt{addr(gdp_S_hist[i] + slot * nS), addr(gdp_S[i]), static_cast<uint32_t>(nS * 4), 0});
            ents.push_back(CopyEnt{addr(gdp_prev_hist[i] + slot * nP), addr(gdp_prev[i]), static_cast<uint32_t>(nP * 4), 0});
        }
    rb_ents = dalloc<CopyEnt>(ents.size());
    q.memcpy(rb_ents, ents.data(), ents.size() * sizeof(CopyEnt));
    hfin_raw = dalloc<float>(static_cast<size_t>(kHistSlots) * D);
    dsc_r = dalloc<float>(static_cast<size_t>(kHistSlots) * 16 * 2048);
    dpart_r = dalloc<float>(static_cast<size_t>(kHistSlots) * 32 * 16 * 256);
    vones = dalloc<uint8_t>(128);
    q.memset(vones, 1, 128);
    if (o.lossy) {  // (a lossy window's int8 activation rows: the widest S8R tensor of the trunk)
        int kmax = 0;
        for (const auto& kv : tens) if (kv.second.code == C_S8R && kv.second.dev) kmax = std::max(kmax, kv.second.cols);
        if (rows_q8_ok() && kmax > 0) {
            lq_x = dalloc<uint8_t>(static_cast<size_t>(kHistSlots) * kmax);
            lq_s = dalloc<float>(static_cast<size_t>(kHistSlots) * kmax / 16);
            std::fprintf(stderr, "[ncvk] verify windows: LOSSY (--dmtp5-lossy / NCVK_WIN_LOSSY=1): the trunk products take a window's rows in one pass with "
                                 "int8 activations; a drafted answer is NOT the plain decode's\n");
        } else {
            o.lossy = false;
            std::fprintf(stderr, "[ncvk] verify windows: lossy windows need int8 dot4 on the card; the windows stay exact\n");
        }
    }
    am_h = halloc<int32_t>(16);
    if (!am_h) throw std::runtime_error("pinned allocation failed");
    q.wait();
    std::fprintf(stderr, "[ncvk] speculative decoding: GDP history %d states a layer (%.1f MiB), verify windows of up to %d tokens\n", kHistSlots,
                 gdp_S.size() * kHistSlots * (nS + nP) * 4 / 1048576.0, kHistSlots);
}

void Engine::reset() {
    past = 0;
    pp_fresh = true;
    hist_ready = false;  // the last request's misses: a new prompt's chunks overwrite the scratch ring they sit in
    for (auto p : gdp_S) q.memset(p, 0, 24 * 64 * 128 * 4);
    for (auto p : gdp_prev) q.memset(p, 0, 3 * 16896 * 4);
    q.wait();
    kv_lend_from(0);
}

void Engine::kv_need(int upto) {
    if (!kv_band) return;
    for (size_t g = kLoanKv0; g < lg.size(); ++g) {
        const int b = static_cast<int>(g) - kLoanKv0 + 1;
        if (b * kv_band < upto && lg[g].cache) loan_take(static_cast<int>(g));
    }
}

void Engine::kv_lend_from(int pos) {
    if (!kv_band) return;
    for (size_t g = kLoanKv0; g < lg.size(); ++g) {
        const int b = static_cast<int>(g) - kLoanKv0 + 1;
        if (b * kv_band >= pos) loan_give(static_cast<int>(g));
    }
}

uint8_t* Engine::expert_slab(int slot, int e, const ExpertEntry*& en, int scratch_slot) {
    const int i = slot * 512 + e;
    en = &ents[i];
    if (exp_dev[i]) { ++n_hit; return exp_dev[i]; }
    ++n_miss;
    if (scratch_slot < 0) { scratch_slot = scratch_next; scratch_next = (scratch_next + 1) % 2; }
    uint8_t* d = scratch[scratch_slot];
    map_willneed(sec4 + en->body_off, en->body_bytes);
    q.memcpy(d, sec4 + en->body_off, en->body_bytes);
    return d;
}

static void coeffs(const Engine& E, const std::string& pf_read, const std::string& pf_w, const std::string& pf_r, float a[3], float w[3], float g[3]) {
    for (int s = 0; s < 3; ++s) {
        a[s] = static_cast<float>(sigm(E.hostf(pf_read, s)));
        w[s] = static_cast<float>(2.0 * sigm(E.hostf(pf_w, s)));
        g[s] = static_cast<float>(1.0 - 0.1 * sigm(-E.hostf(pf_r, s)));
    }
}

// GEMV on a trunk tensor, with the FWHT of the activations (done in place on X) when the tensor stores rotated weights
// (a verify window, M > 1: the rotation as the one-row fused product does it, where the decode step fuses it)
#define GEMV_T(tn, X, Y, M)                                                                         \
    do {                                                                                            \
        const Tensor& _t = T(tn);                                                                   \
        if (!(_t.fwht && (M) == 1 && gemv_fwht(q, _t.code, _t.dev, _t.rows, _t.cols, X, Y))) {      \
            if (_t.fwht && vexact && (M) > 1 && gemv_fwht_shape(_t.code, _t.cols, false)) rot_rows_g1(q, X, M, _t.cols, false); \
            else if (_t.fwht) fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128));              \
            mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                         \
        }                                                                                           \
    } while (0)

// relu2(X) and then GEMV_T: one product when the rotation is done inside it (X keeps its values then)
#define GEMV_TR(tn, X, Y, M)                                                                        \
    do {                                                                                            \
        const Tensor& _t = T(tn);                                                                   \
        if (!(_t.fwht && (M) == 1 && gemv_fwht(q, _t.code, _t.dev, _t.rows, _t.cols, X, Y, true))) { \
            if (_t.fwht && vexact && (M) > 1 && gemv_fwht_shape(_t.code, _t.cols, true)) {          \
                rot_rows_g1(q, X, M, _t.cols, true);                                                \
                mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                     \
            } else if (_t.fwht && (M) > 1 && !vexact) {  /* relu2 and the rotation in one pass */    \
                fwht128(q, X, static_cast<size_t>(M) * (_t.cols / 128), 0xFFFFFFFFu, 1, true);      \
                mm(_t.code, _t.dev, _t.rows, _t.cols, X, Y, M);                                     \
            } else {                                                                                \
            relu2(q, X, static_cast<size_t>(M) * _t.cols);                                          \
            GEMV_T(tn, X, Y, M);                                                                    \
            }                                                                                       \
        }                                                                                           \
    } while (0)


void Engine::gdp_layer(int lid, int Tn) {
    for (int r = 0; r < Tn; r += SL) gdp_rows(lid, std::min(SL, Tn - r), xa + static_cast<size_t>(r) * D, um + static_cast<size_t>(r) * D);
}

void Engine::gdp_rows(int lid, int Tn, float* xa, float* um) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int gi = gdp_idx.at(lid);
    GEMV_T(pf + "w_gdp_in.weight", xa, proj, Tn);
    static const int abl = std::getenv("NCVK_ABL") ? std::atoi(std::getenv("NCVK_ABL")) : 0;  // timing experiments only (wrong output)
    // a verify window: the conv and the scan step through its tokens as decode steps do and store the state after each (rollback)
    const bool rec = (record_hist || vexact) && Tn <= kHistSlots && !gdp_S_hist.empty();
    if (rec) {
        gdp_conv_hist(q, proj, 18528, gdp_prev[gi], gdp_prev_hist[gi], reinterpret_cast<const uint16_t*>(T(pf + "w_conv1d.weight").dev), co, Tn, 16896);
        gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
        gdp_scan_hist(q, gdp_S[gi], gdp_S_hist[gi], qn, kn, co, beta, decay, gout, Tn);
        gdp_post(q, gout, proj, 18528, reinterpret_cast<const float*>(T(pf + "o_norm.weight").dev), gu, Tn);
    } else if (!(Tn == 1 && (abl & 16))) {
    gdp_conv(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const uint16_t*>(T(pf + "w_conv1d.weight").dev), co, Tn, 16896);
    gdp_mix(q, gdp_S[gi], co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, gout, Tn, 16896);
    gdp_post(q, gout, proj, 18528, reinterpret_cast<const float*>(T(pf + "o_norm.weight").dev), gu, Tn);
    }
    GEMV_T(pf + "wo.weight", gu, um, Tn);
}

void Engine::dsa_layer(int lid, int Tn) {
    // (a slice's keys and values are in the KV cache before the next slice's queries: the rows see what they see in one piece)
    for (int r = 0; r < Tn; r += SL) dsa_rows(lid, std::min(SL, Tn - r), past + r, xa + static_cast<size_t>(r) * D, um + static_cast<size_t>(r) * D);
}

void Engine::dsa_rows(int lid, int Tn, int past, float* xa, float* um) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int di = dsa_idx.at(lid);
    double tt = now_s();
    // xa holds the raw normalized input; wq needs the rotated copy
    q.memcpy(xt, xa, sizeof(float) * static_cast<size_t>(Tn) * D);
    {
        const Tensor& t = T(pf + "wq.weight");
        if (t.fwht) fwht128(q, xt, static_cast<size_t>(Tn) * (t.cols / 128));
        mm(t.code, t.dev, t.rows, t.cols, xt, qd, Tn);
    }
    float* Kp = kc[di] + static_cast<size_t>(past) * 256;
    float* Vp = vc[di] + static_cast<size_t>(past) * 256;
    { const Tensor& t = T(pf + "wk.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, Kp, Tn); }
    { const Tensor& t = T(pf + "wv.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, Vp, Tn); }
    { const Tensor& t = T(pf + "indexer.wk.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, ikr, Tn); }
    layernorm_rows(q, ikr, reinterpret_cast<const float*>(T(pf + "indexer.k_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.k_norm.bias").dev),
                   ikc[di] + static_cast<size_t>(past) * 128, Tn, 128, 1e-6f);
    if (sub_cb) { sub("dsa_xa", xa, static_cast<size_t>(Tn) * D); sub("dsa_q", qd, static_cast<size_t>(Tn) * 4096); sub("dsa_k", Kp, static_cast<size_t>(Tn) * 256); sub("dsa_v", Vp, static_cast<size_t>(Tn) * 256); }
    tick("dsa_qkv", tt); tt = now_s();
    const int kvlen = past + Tn;
    const int32_t* sel = nullptr;
    if (kvlen > 2048) {
        layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
        { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
        { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
        scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
        dsa_scores(q, qi, wi, ikc[di], scores, static_cast<size_t>(o.max_ctx), Tn, past);
        dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d, Tn, past, 2048);
        sel = sel_d;
    }
    tick("dsa_indexer", tt); tt = now_s();
    static const int abl2 = std::getenv("NCVK_ABL") ? std::atoi(std::getenv("NCVK_ABL")) : 0;
    if (Tn == 1 && (abl2 & 64)) {} else if (Tn == 1) dsa_attn_decode2(q, qd, kc[di], vc[di], sel, 2048, ato, past, dsc, dpart);
    else if (vexact && Tn <= kHistSlots) {
        // a verify window: row t is the decode step at past + t (its own causal length and, past 2048 keys, its own top-2048 row); the
        // rows in one launch a mode (NCVK_WIN_DSA_ROWS=0: a launch a row and mode, as before)
        static const bool dsa_rows = !std::getenv("NCVK_WIN_DSA_ROWS") || std::atoi(std::getenv("NCVK_WIN_DSA_ROWS")) != 0;
        if (dsa_rows && dsc_r && dpart_r) dsa_attn_decode2_rows(q, qd, kc[di], vc[di], sel, 2048, ato, past, Tn, dsc_r, dpart_r);
        else for (int t = 0; t < Tn; ++t)
            dsa_attn_decode2(q, qd + static_cast<size_t>(t) * 4096, kc[di], vc[di], sel ? sel + static_cast<size_t>(t) * 2048 : nullptr, 2048,
                             ato + static_cast<size_t>(t) * 4096, past + t, dsc, dpart);
    }
    else dsa_attn(q, qd, kc[di], vc[di], sel, 2048, ato, Tn, past);
    sub("dsa_ato", ato, static_cast<size_t>(Tn) * 4096);
    tick("dsa_attn", tt); tt = now_s();
    GEMV_T(pf + "wo.weight", ato, um, Tn);
    sub("dsa_um", um, static_cast<size_t>(Tn) * D);
    tick("dsa_wo", tt);
}

void Engine::dense_ffn(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".ffn.ffn.";
    for (int r = 0; r < Tn; r += HB) {
        const int n = std::min(HB, Tn - r);
        GEMV_T(pf + "w1.weight", xb + static_cast<size_t>(r) * D, hbuf, n);
        GEMV_TR(pf + "w2.weight", hbuf, uf + static_cast<size_t>(r) * D, n);
    }
}

void Engine::moe_layer_simple(int lid, int Tn) {
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    double t0 = now_s();
    { const Tensor& t = T(pf + "gate.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, glog, Tn); }
    moe_route(q, glog, reinterpret_cast<const float*>(T(pf + "router_biases").dev), idx_d, wts, Tn, 3.16f);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
    std::vector<int32_t> idx(static_cast<size_t>(Tn) * 10);
    q.memcpy(idx.data(), idx_d, idx.size() * 4).wait();
    tick("moe_route", t0);
    t0 = now_s();
    if (Tn == 1 && uniform_flags) {
        const ExpertEntry* en[10];
        uint8_t* slab[10];
        for (int j = 0; j < 10; ++j) slab[j] = expert_slab(slot, idx[j], en[j], j);
        for (int j = 0; j < 10; ++j) {
            items_h[j] = MultiItem{addr(slab[j]), addr(xin10 + j * 768), addr(h10 + j * 4096), en[j]->w1_code, 0};
            items_h[10 + j] = MultiItem{addr(slab[j] + en[j]->w2_off), addr(h10 + j * 4096), addr(eo + j * 768), en[j]->w2_code, 0};
        }
        q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
        replicate_row(q, zin, xin10, 10, 768);
        uint32_t m1 = 0, m2 = 0;  // MXFP4 expert slabs are NOT rotated even though the pack sets flags=3 on every slab (found by nc-cuda)
        for (int j = 0; j < 10; ++j) {
            if ((en[j]->flags & 1) && en[j]->w1_code != C_MXFP4) m1 |= 1u << j;
            if ((en[j]->flags & 2) && en[j]->w2_code != C_MXFP4) m2 |= 1u << j;
        }
        fwht128(q, xin10, 10 * 6, m1, 6);
        gemv_multi(q, items_d, 10, 4096, 768);
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096);
    } else {
    // group (t,j) by expert; one upload of all row/position lists, then no host waits between experts (in-order queue)
    std::vector<std::vector<int32_t>> byexp(512);
    for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
    std::vector<int32_t> rows_all, pos_all;
    rows_all.reserve(static_cast<size_t>(Tn) * 10);
    pos_all.reserve(static_cast<size_t>(Tn) * 10);
    std::vector<int> off(513, 0);
    for (int e = 0; e < 512; ++e) {
        off[e] = static_cast<int>(rows_all.size());
        for (int p : byexp[e]) { rows_all.push_back(p / 10); pos_all.push_back(p); }
    }
    off[512] = static_cast<int>(rows_all.size());
    q.memcpy(rows_d, rows_all.data(), rows_all.size() * 4);
    q.memcpy(pos_d, pos_all.data(), pos_all.size() * 4);
    int miss_slot = 0;
    for (int e = 0; e < 512; ++e) {
        const int R = off[e + 1] - off[e];
        if (R == 0) continue;
        const ExpertEntry* en;
        const uint8_t* slab = expert_slab(slot, e, en, exp_dev[slot * 512 + e] ? -1 : (miss_slot++ % kScratch));
        gather_rows(q, zin, rows_d + off[e], xin, R, 768);
        if ((en->flags & 1) && en->w1_code != C_MXFP4) fwht128(q, xin, static_cast<size_t>(R) * 6);
        mm(en->w1_code, slab, 4096, 768, xin, hbuf, R);
        relu2(q, hbuf, static_cast<size_t>(R) * 4096);
        if ((en->flags & 2) && en->w2_code != C_MXFP4) fwht128(q, hbuf, static_cast<size_t>(R) * 32);
        mm(en->w2_code, slab + en->w2_off, 768, 4096, hbuf, obuf, R);
        scatter_rows(q, obuf, pos_d + off[e], eo, R, 768);
    }
    q.wait();
    }
    tick("moe_experts", t0);
    t0 = now_s();
    moe_combine(q, eo, wts, zr, Tn);
    rms_rows(q, zr, has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr, zn, Tn, 768, 1e-5f);
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    GEMV_T(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
    GEMV_T(pf + "shared_experts.w2.weight", hbuf, us, Tn);
    add_inplace(q, ur, us, static_cast<size_t>(Tn) * D);
    q.memcpy(uf, ur, sizeof(float) * static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

void Engine::state_flush() {
    if (!pw.on) return;
    pw.on = false;
    wide_write(q, pw.pre, pw.upd, pw.out, pw.w[0], pw.w[1], pw.w[2], pw.g[0], pw.g[1], pw.g[2], pw.T, D);
}

void Engine::state_write(const float* pre, const float* upd, float* out, const float w[3], const float g[3], int Tn) {
    static const bool fuse = !std::getenv("NCVK_NO_FUSED_STATE") && D <= 4096 && D % 256 == 0;
    state_flush();
    if ((Tn == 1 || (vexact && Tn <= kHistSlots)) && fuse) {  // (a verify window's rows as the decode step's)
        pw.pre = pre; pw.upd = upd; pw.out = out; pw.T = Tn;
        for (int s = 0; s < 3; ++s) { pw.w[s] = w[s]; pw.g[s] = g[s]; }
        pw.on = true;
        return;
    }
    wide_write(q, pre, upd, out, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
}

void Engine::state_read_rms(const float* st, const float a[3], const float* nw, float* out, int Tn) {
    if (pw.on && pw.out == st && pw.T == Tn) {
        pw.on = false;
        if (wide_write_rms(q, pw.pre, pw.upd, pw.out, pw.w, pw.g, a[0], a[1], a[2], nw, out, Tn, D, 1e-5f)) return;
        pw.on = true;
    }
    state_flush();
    wide_read_rms(q, st, a[0], a[1], a[2], nw, out, Tn, D, 1e-5f);
}

void Engine::run_block(int bi, int Tn, int) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float* mid = pre;
    double t0;
    if (has(pf + "attention_norm.weight")) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        state_read_rms(pre, a, reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn);
        if (dma && dma_ready(Tn) && has(pf + "ffn_norm.weight") && !has(pf + "ffn.ffn.w1.weight")) {  // the routed experts' input is `pre` too: route now
            float sa[3];
            for (int s = 0; s < 3; ++s) sa[s] = static_cast<float>(sigm(hostf(pf + "shortcut_moe_reader.read_logit", s)));
            wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xr, Tn, D, 1e-5f);
            dma_route(lid, Tn);
        } else if (pp_early(Tn) && has(pf + "ffn_norm.weight") && !has(pf + "ffn.ffn.w1.weight")) {
            float sa[3];
            for (int s = 0; s < 3; ++s) sa[s] = static_cast<float>(sigm(hostf(pf + "shortcut_moe_reader.read_logit", s)));
            // (xb: free until the feed-forward's norm after the mixer)
            wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xb, Tn, D, 1e-5f);
            pp_route(lid, Tn);
        }
        if (has(pf + "attention.w_gdp_in.weight")) { gdp_layer(lid, Tn); tick("gdp", t0); }
        else { dsa_layer(lid, Tn); tick("dsa", t0); }
        state_write(pre, um, st_m, w, g, Tn);
        mid = st_m;
    }
    if (has(pf + "ffn_norm.weight")) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        state_read_rms(mid, a, reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn);
        if (has(pf + "ffn.ffn.w1.weight")) {
            dense_ffn(lid, Tn);
            tick("dense", t0);
        } else {
            float sa[3], sw[3], sg[3];
            for (int s = 0; s < 3; ++s) sa[s] = static_cast<float>(sigm(hostf(pf + "shortcut_moe_reader.read_logit", s)));
            (void)sw; (void)sg;
            // the shortcut reader reads `pre` and writes xa: beside the norm before it in a decode step, when that one does not write
            // `pre` (it writes the new state into `mid`: only a block with an attention sublayer has mid != pre)
            static const bool ovl = !std::getenv("NCVK_NO_OVERLAP");
            if (dma_seq == 0 && Tn == 1 && ovl && !pw.on && mid != pre) no_barrier_next(q.s);
            if (dma_seq != 0 || pp_routed) state_flush();  // (routed before the mixer: dma_route)
            else state_read_rms(pre, sa, reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn);
            moe_layer(lid, Tn);
            if (cache_check_on > 1 && !ck_admitted.empty()) {  // (NCVK_CACHE_CHECK=2) the slots admitted at this step's start, after every MoE layer
                char where[64];
                std::snprintf(where, sizeof where, "after the MoE of layer %d (T %d)", lid, Tn);
                q.wait();
                cache_check(where, &ck_admitted);
            }
        }
        if (mid == cur) {  // dense-only block: write into the other buffer
            state_write(mid, uf, alt, w, g, Tn);
            std::swap(cur, alt);
        } else {  // `pre` (= cur) is no longer needed once the shortcut reader ran
            state_write(mid, uf, cur, w, g, Tn);
        }
    } else {
        // M-only block: the new state is `mid`
        if (mid == st_m) std::swap(cur, st_m);
    }
}

static void trace_state(Engine& E, int lid, int Tn, const char* what) {
    std::vector<float> h(static_cast<size_t>(Tn) * 3 * E.D);
    E.q.memcpy(h.data(), E.cur, h.size() * 4).wait();
    double s = 0;
    for (float v : h) s += std::fabs(v);
    const float* last = h.data() + static_cast<size_t>(Tn - 1) * 3 * E.D;
    std::fprintf(stderr, "TRACE %s lid=%d meanabs=%.6f last_s0=[%.5f %.5f %.5f %.5f] last_s1=[%.5f %.5f]\n", what, lid, s / h.size(), last[0], last[1], last[2], last[3], last[E.D], last[E.D + 1]);
}

void Engine::prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog) {
    if (n > 1 && !vexact) prompt_take(n);  // a prompt chunk: its rows back from the cache
    // a prompt chunk reuses the scratch slots (the server runs its middle chunks through here, not forward()): the last step's misses are
    // gone from the ring, and a 1-token last chunk (forward -> step_begin -> promote_step) must not admit them
    if (n > 1 && !vexact) hist_ready = false;
    pp_admit_now = pp_admit > 0 && pp_fresh && (want_logits || pp_last) && n > 1 && !vexact && ed_h && uniform_flags;
    if (pp_admit_now) ++tick_no;  // (the admitted slots: not victims of this prompt's later layers)
    if (!vexact) kv_need(past + n);
    q.memcpy(ids_d, ids, n * 4);
    const Tensor& te = T("tok_embeddings.weight");
    embed_rows(q, te.code, te.dev, ids_d, emb, n, D);
    if (te.fwht) fwht128(q, emb, static_cast<size_t>(n) * (D / 128));
    if (img_on) {
        const size_t have = img_rows.size() / static_cast<size_t>(D);
        for (int t = 0; t < n;) {
            if (ids[t] != kImgToken || img_next >= have) { ++t; continue; }
            int e = t;
            while (e < n && ids[e] == kImgToken && img_next + static_cast<size_t>(e - t) < have) ++e;
            q.memcpy(emb + static_cast<size_t>(t) * D, img_rows.data() + img_next * static_cast<size_t>(D), static_cast<size_t>(e - t) * D * 4);
            img_next += static_cast<size_t>(e - t);
            t = e;
        }
    }
    spread3(q, emb, cur, n, D);
    static const bool trace = std::getenv("NCVK_TRACE") != nullptr;
    if (trace) trace_state(*this, -1, n, "embed");
    // a decode step is recorded on the host while the device runs its first blocks: the stream is submitted every few blocks (an event
    // record submits it); otherwise the device waited for the whole step's recording (~2 ms on the rig's CPU)
    static const int flush_every = std::getenv("NCVK_FLUSH_EVERY") ? std::atoi(std::getenv("NCVK_FLUSH_EVERY")) : 4;
    const bool dma_step = dma && dma_submit && dma_ready(n);  // (dma_route submits)
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        if ((n == 1 || vexact) && !dma_step && flush_every > 0 && bi > 0 && bi % flush_every == 0) gpu::event_record(ev_flush[(bi / flush_every) % kFlushEv], q.s);
        cur_block = static_cast<int>(bi);
        run_block(static_cast<int>(bi), n, past);
        if (trace) { state_flush(); trace_state(*this, lids[bi], n, "block"); }
        if (tap_cb) { state_flush(); tap_cb(static_cast<int>(bi), n); }
    }
    past += n;
    if (chunk_cb) {
        state_flush();
        chunk_cb(past - n, n);
    }
    if (all_cb) {
        state_flush();
        // logits of every position of this chunk, 32 rows at a time (golden / KL runs)
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = static_cast<float>(sigm(hostf("wide_residual_readout.read_logit", s)));
        const Tensor& to = T("output.weight");
        std::vector<float> host(static_cast<size_t>(32) * V);
        for (int r0 = 0; r0 < n; r0 += 32) {
            const int nr = std::min(32, n - r0);
            wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nr, D, 1e-5f);
            if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nr) * (D / 128));
            mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nr);
            q.memcpy(host.data(), logits, static_cast<size_t>(nr) * V * 4).wait();
            all_cb(host.data(), past - n + r0, nr);
        }
        return;
    }
    if (want_logits) {
        const double t0 = now_s();
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = static_cast<float>(sigm(hostf("wide_residual_readout.read_logit", s)));
        const int r0 = n - nlog;
        if (vexact && n >= 2 && n <= kHistSlots && nlog == n && hfin_raw && vones) {
            // a verify window: every row's final hidden as the decode step forms it (kept unrotated in hfin_raw), then the rows' products
            state_read_rms(cur, a, reinterpret_cast<const float*>(T("norm.weight").dev), hfin_raw, n);
            const Tensor& to = T("output.weight");
            if (to.fwht) fwht128_flagged_src(q, false, hfin_raw, D, hfin, n, D / 128, vones);
            else q.memcpy(hfin, hfin_raw, sizeof(float) * static_cast<size_t>(n) * D);
            mm(to.code, to.dev, to.rows, to.cols, hfin, logits, n);
            tick("lm_head", t0);
            return;
        }
        if (n == 1) state_read_rms(cur, a, reinterpret_cast<const float*>(T("norm.weight").dev), hfin, 1);
        else wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nlog, D, 1e-5f);
        const Tensor& to = T("output.weight");
        if (!(to.fwht && nlog == 1 && gemv_fwht(q, to.code, to.dev, to.rows, to.cols, hfin, logits))) {
            if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nlog) * (D / 128));
            mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nlog);
        }
        tick("lm_head", t0);
    }
    state_flush();  // (a prompt chunk with no logits)
}

// The pipelined admissions: on by default where they were measured faster, a card with matrix cores and less than 14 GiB free after the
// fixed part (a big share of misses: the RX 9070 XT); NCVK_PROMO_PIPE=1 / 0 turns them on / off anywhere.  Only with the hits-first order on
// every decode layer, which issues them (moe_layer).  Compact, 2026-12-20, off -> on, the same tokens: RX 9070 XT 8 chats x 200 66.3 ->
// 66.8-66.9 tok/s, decode after a 4096-token prompt 62.1 -> 62.8-62.9, server 65.1-65.9 -> 65.7-66.4; RX 7900 XTX server 96.2-98.2 ->
// 95.3-97.0 (its bigger cache misses less: the larger ring costs more than it hides); RX 6900 XT chat 56.5-56.6 -> 56.5-56.6
bool promo_pipe_wanted(double free_gib_after_fixed) {
    auto env_is = [](const char* n, char c) { const char* e = std::getenv(n); return e && e[0] == c; };
    if (env_is("NCVK_HITS_FIRST", '0') || std::getenv("NCVK_NO_RING") || std::getenv("NCVK_NO_OVERLAP") || std::getenv("NCVK_SIMPLE_MOE") ||
        std::getenv("NCVK_NO_PROMOTE") || std::getenv("NCVK_NO_ASYNC"))
        return false;
    if (env_is("NCVK_PROMO_PIPE", '0')) return false;
    if (env_is("NCVK_PROMO_PIPE", '1')) return true;
    return strata::gpu::vulkan::device_has_coopmat(false, true) && free_gib_after_fixed > 0 && free_gib_after_fixed < 14.0;
}

void Engine::step_begin() {
    for (int g : {kLoanPrompt, kLoanPromptB, kLoanPromptC, kLoanRing}) loan_give(g);  // (the prompt chunk's rows and landing slots, after a prompt)
    if (wide_hold > 0) --wide_hold;
    else loan_give(kLoanWide);
    if (promo_h) std::memset(promo_h, 0, moe_lids.size() * promo_w * sizeof(CopyEnt));
    promo_fill = 1;
    if (dma) dma->check();
    promote_step();  // (reads the last step's half of the ring)
    if (cache_check_on > 1 && !ck_admitted.empty()) { q.wait(); cache_check("right after the admissions", &ck_admitted); }
    if (promo_pipe) {
        ring_half ^= 1;
        copy_slabs(q, promo_h, promo_n(), static_cast<uint32_t>(scratch_bytes));  // MoE layer 0's admissions (the others: moe_layer)
    }
}

void Engine::forward(const int32_t* ids, int n, std::vector<float>* out, int nlog) {
    kv_need(past + n);  // (before the admissions)
    if (n == 1) {
        step_begin();
    } else {
        hist_ready = false;  // a prompt chunk reuses the scratch slots: the last step's misses are gone from there
    }
    if (n == 1 && ring_cnt) q.memset(ring_cnt, 0, 4);
    int done = 0;
    while (done < n) {
        const int c = std::min(CH, n - done);
        const bool last = (done + c == n);
        prefill_chunk(ids + done, c, last, last ? std::min(nlog, std::min(c, o.logit_rows)) : 0);
        done += c;
    }
    if (out) {
        out->resize(static_cast<size_t>(std::min(nlog, o.logit_rows)) * V);
        q.memcpy(out->data(), logits, out->size() * 4).wait();
        if (dma) { dma->check(); dma->step_done(); }
    }
    if (n == 1 && hist_h && ed_h && uniform_flags) {  // the step's routed ids, read by the next step's promote_step
        q.memcpy(hist_h, hist_d, moe_lids.size() * 20 * 4);
        gpu::event_record(ev_hist, q.s);
        hist_ready = true;
        hist_win = false;
    }
    if (!out && n > 1) q.wait();  // a single token is followed by the argmax / logits read (one wait per token); the counters of the no-sync MoE are folded by fold_counters()
}

// A VERIFY WINDOW.  vt[0] is the last emitted token (not fed yet), vt[1..T) the drafts.  The window is a decode step for the expert cache:
// its preamble (admissions of the last step's misses), the miss ring from its start, and token 0's routed ids for the next admissions.
void Engine::verify(const int32_t* vt, int T) {
    if (T < 1 || T > kHistSlots || gdp_S_hist.empty() || !am_h) throw std::runtime_error("verify: a window needs Opts::spec and 1..8 tokens");
    kv_need(past + T);  // (before the admissions and the lent slots)
    if (T > kWideFrom) {
        loan_take(kLoanWide);
        wide_hold = 16;
    }
    step_begin();
    if (ring_cnt) q.memset(ring_cnt, 0, 4);
    win_pos0 = past;
    win_T = T;
    win_rows_moe = false;
    if (T > 1 && win_dedup) lend_begin(T);
    vexact = true;
    vlossy = o.lossy;
    record_hist = true;
    prefill_chunk(vt, T, true, T);
    vexact = false;
    vlossy = false;
    record_hist = false;
    argmax_rows(q, logits, V, am_d, T);
    q.memcpy(am_h, am_d, static_cast<size_t>(T) * 4);
    static const bool win_admit = !std::getenv("NCVK_WIN_ADMIT") || std::atoi(std::getenv("NCVK_WIN_ADMIT")) != 0;
    if (hist_h && ed_h && uniform_flags && (T == 1 || win_rows_moe) && (T == 1 || win_admit)) {
        // a grouped window recorded every token's experts (whist); a window of one token, or one item a token and expert, the step's.
        // NCVK_WIN_ADMIT=0: a window of more tokens admits nothing (a test)
        hist_win = T > 1 && whist_h && win_dedup;
        if (hist_win) q.memcpy(whist_h, whist_d, moe_lids.size() * 160 * 4);
        else q.memcpy(hist_h, hist_d, moe_lids.size() * 20 * 4);
        gpu::event_record(ev_hist, q.s);
        hist_ready = true;
    } else {
        hist_ready = false;
    }
    if (lend_live) {
        const size_t nb = moe_lids.size() * lend_c;
        q.memcpy(lend_cnt_h, lend_cnt_d, nb * 4);
        q.memcpy(lend_rec_h, lend_rec_d, nb * lend_stride * 4);
    }
    q.wait();
    if (dma) { dma->check(); dma->step_done(); }
    lend_end();
    if (win_stat && T > 1 && win_dedup && whist_d) {
        uint32_t c[16];
        q.memcpy(c, ring_cnt, sizeof c).wait();
        ws[0] += 1;
        ws[1] += static_cast<double>(T) * 10 * moe_lids.size();
        ws[2] += c[7] - ws_prev[7];
        ws[3] += c[0];
        ws[4] += c[6] - ws_prev[6];
        ws[5] += c[3] - ws_prev[3];
        ws[6] += c[6 + 8] - ws_prev[6 + 8];
        std::memcpy(ws_prev, c, sizeof c);
    }
}

// keep the window's tokens 0..n_acc: the GDP state after token n_acc (a copy from the history unless it is the last row), the position
void Engine::rollback(int n_acc) {
    if (n_acc < 0 || n_acc >= win_T) throw std::runtime_error("rollback: n_acc out of the window");
    if (n_acc < win_T - 1) copy_slabs(q, rb_ents + static_cast<size_t>(n_acc) * n_rb, n_rb, rb_max);
    past = win_pos0 + n_acc + 1;
}

// expert hit / lookup counters of the no-sync decode path (device side) into n_hit / n_miss
void Engine::fold_counters() {
    if (!async_ok) return;
    uint32_t c[2] = {0, 0};
    q.memcpy(c, cnt_d, 8).wait();
    if (c[1] == 0) return;
    q.memset(cnt_d, 0, 8).wait();
    n_hit += static_cast<long>(c[0]);
    n_miss += static_cast<long>(c[1] - c[0]);
    n_ram_hit += static_cast<long>(c[1] - c[0]);
}

// THE DECODE EXPERT CACHE.  The VRAM pool's slots are exact-size; every expert also has a copy in pinned RAM.  In a decode step a missed
// expert is copied from RAM into a slot of the step's VRAM scratch ring (nc_moe_prep + nc_copy) and computed from there.  After the step the
// host reads the step's routed ids and ring slots (hist_h): a resident expert's slot is stamped with the step, a missed one is admitted into
// the least recently used slot of its size that the step did not use, by a VRAM -> VRAM copy from its ring slot on the compute stream ahead
// of the next step's kernels.  The directory (pinned host memory, read by nc_moe_prep) is rewritten while the device is idle.
void Engine::init_cache() {
    exp_slot.assign(ents.size(), -1);
    // (seeding by prior per byte) the slots in the seeding order, the last seeded first: of the slots no step used yet, the cache evicts the coldest
    // seeds first (the slot index breaks the ties of the LRU sets); else the experts' order (layer 0 first)
    std::vector<int> gs;
    for (size_t g = 0; g < ents.size(); ++g) if (exp_dev[g]) gs.push_back(static_cast<int>(g));
    if (seed_mode != 0 && seed_rank.size() == ents.size())
        std::stable_sort(gs.begin(), gs.end(), [&](int a, int b) { return seed_rank[static_cast<size_t>(a)] > seed_rank[static_cast<size_t>(b)]; });
    for (int g : gs) {
        const int s = static_cast<int>(slots.size());
        slots.push_back(Slot{exp_dev[g], ents[g].body_bytes, static_cast<int>(g), 0});
        exp_slot[g] = s;
        lru[ents[g].body_bytes].insert({0, s});
    }
    if (gpu::event_create(&ev_hist) != gpu::kSuccess) throw std::runtime_error("event creation failed");
    max_promote = std::getenv("NCVK_PROMOTE_MAX") ? std::atoi(std::getenv("NCVK_PROMOTE_MAX")) : nstep;
    if (const char* e = std::getenv("NCVK_WIN_LEND_ADD")) lend_add = std::atof(e);
    else if (loans_measured()) lend_add = 0.5;
    if (const char* e = std::getenv("NCVK_CACHE_HEAT")) cache_heat = std::max(0.0, std::atof(e));
    else if (loans_measured()) cache_heat = 128;
    pp_admit = std::getenv("NCVK_PP_ADMIT") ? std::max(0, std::atoi(std::getenv("NCVK_PP_ADMIT"))) : 80;
    pp_admit_rows = std::getenv("NCVK_PP_ADMIT_ROWS") ? std::max(1, std::atoi(std::getenv("NCVK_PP_ADMIT_ROWS"))) : 32;
    pp_admit_pct = std::getenv("NCVK_PP_ADMIT_PCT") ? std::clamp(std::atoi(std::getenv("NCVK_PP_ADMIT_PCT")), 0, 100) : 50;
    std::fprintf(stderr, "[ncvk] decode expert cache: %zu slots in %zu size classes, up to %d admissions a step\n", slots.size(), lru.size(), max_promote);
}

// the lent slots' buffers (Opts::spec, the no-sync path's cache).  NCVK_WIN_LEND=K (default 24, 0: off) only sets the first guess of a
// layer's misses in a window of 8 rows (split over the size classes by their share of the cache); then each layer and class lends what it
// missed lately (a moving average) times NCVK_WIN_LEND_MARGIN (default 1.25), plus one
void Engine::lend_init() {
    const char* ev = std::getenv("NCVK_WIN_LEND");
    lend_k = ev ? std::max(0, std::min(80, std::atoi(ev))) : 24;
    if (lend_k == 0 || lru.empty() || slots.empty()) { lend_k = 0; return; }
    // the classes by size (up to 8, the biggest shares); a row of the table holds up to 80 slots (a window's pairs in a layer)
    std::vector<std::pair<size_t, uint32_t>> by;
    for (const auto& kv : lru) by.push_back({kv.second.size(), kv.first});
    std::sort(by.rbegin(), by.rend());
    for (size_t i = 0; i < by.size() && i < 8; ++i) {
        lend_bytes.push_back(by[i].second);
        lend_kc.push_back(80);
    }
    lend_stride = 80;
    lend_c = static_cast<int>(lend_bytes.size());
    const size_t L = moe_lids.size(), nb = L * lend_c, ne = nb * lend_stride;
    // how many misses a window row brings in a layer and class (a moving average of the counts nc_moe_vdedup.comp keeps), from the
    // classes' shares of the cache at the start: K a layer for a window of 8 rows
    lend_rate.assign(nb, 0.0);
    for (size_t li = 0; li < L; ++li)
        for (int c = 0; c < lend_c; ++c) lend_rate[li * lend_c + c] = lend_k / 8.0 * by[static_cast<size_t>(c)].first / slots.size();
    if (const char* m = std::getenv("NCVK_WIN_LEND_MARGIN")) lend_margin = std::max(0.5, std::atof(m));
    lend_tab = halloc<uint8_t>(128 + ne * 8);
    std::memset(lend_tab, 0, 128 + ne * 8);
    uint32_t* hd = reinterpret_cast<uint32_t*>(lend_tab);
    for (int c = 0; c < lend_c; ++c) { hd[c] = lend_bytes[c]; hd[8 + c] = static_cast<uint32_t>(lend_kc[c]); }
    hd[16] = static_cast<uint32_t>(lend_c);
    hd[17] = static_cast<uint32_t>(lend_stride);
    lend_cnt_d = dalloc<uint32_t>(nb);
    lend_cnt_h = halloc<uint32_t>(nb);
    lend_rec_d = dalloc<int32_t>(ne);
    lend_rec_h = halloc<int32_t>(ne);
    lent.assign(ne, Lent{-1, -1, 0});
    std::string cls;
    for (int c = 0; c < lend_c; ++c) cls += std::string(c ? ", " : " ") + std::to_string(lend_bytes[c] >> 10) + " KiB";
    std::fprintf(stderr, "[ncvk] verify windows: the expert cache lends slots to a window's misses (as many as a layer missed lately, classes%s)\n", cls.c_str());
}

// before a window (the device idle, the step's admissions done): lend the least recently used slots the last step did not use; their
// experts leave the directory (the window reads them from RAM if it needs them)
void Engine::lend_begin(int T) {
    lend_live = false;
    if (lend_k == 0) return;
    const int L = static_cast<int>(moe_lids.size());
    uint64_t* tab = reinterpret_cast<uint64_t*>(lend_tab + 128);
    for (int c = 0; c < lend_c; ++c) {
        auto& cls = lru[lend_bytes[c]];
        for (int li = 0; li < L; ++li)
            for (int j = 0; j < lend_stride; ++j) {
                const size_t b = (static_cast<size_t>(li) * lend_c + c) * lend_stride + j;
                Lent& le = lent[b];
                le = Lent{-1, -1, 0};
                tab[b] = 0;
                const double want = lend_rate[static_cast<size_t>(li) * lend_c + c] * T * lend_margin + lend_add;
                if (j >= std::min(lend_stride, static_cast<int>(want))) continue;
                ls_want += 1;
                auto it = cls.begin();
                while (it != cls.end() && (slots[it->second].used >= tick_no || (slots[it->second].expert >= 0 && !exp_host[slots[it->second].expert]))) ++it;  // (the last step's; no RAM copy: it stays)
                if (it == cls.end()) continue;
                const int s = it->second;
                Slot& sl = slots[s];
                le = Lent{s, sl.expert, it->first};
                cls.erase(it);
                tab[b] = addr(sl.ptr);
                const int gv = sl.expert;
                if (gv >= 0) {
                    exp_dev[gv] = nullptr;
                    exp_slot[gv] = -1;
                    ed_h[gv].ptr = addr(exp_host[gv]);
                    ed_h[gv].vram = 0;
                }
                sl.expert = -1;
                ls_lent += 1;
            }
    }
    q.memset(lend_cnt_d, 0, static_cast<size_t>(L) * lend_c * 4);
    const uint64_t a[3] = {addr(lend_tab), addr(lend_cnt_d), addr(lend_rec_d)};
    q.memcpy(ring_cnt + 8, a, sizeof a);
    lend_live = true;
}

// after a window (the device idle): a used slot keeps the expert that took it, an unused one gets its expert back (or stays free when the
// window admitted that expert elsewhere)
void Engine::lend_end() {
    if (!lend_live) return;
    lend_live = false;
    ls_win += 1;
    const int L = static_cast<int>(moe_lids.size());
    for (size_t b = 0; b < lend_rate.size(); ++b) {
        lend_rate[b] = 0.8 * lend_rate[b] + 0.2 * lend_cnt_h[b] / std::max(1, win_T);
        ls_demand += lend_cnt_h[b];
    }
    for (int pass = 0; pass < 2; ++pass)
        for (int li = 0; li < L; ++li)
            for (int c = 0; c < lend_c; ++c) {
                const size_t b = static_cast<size_t>(li) * lend_c + c;
                const int used = static_cast<int>(std::min<uint32_t>(lend_cnt_h[b], static_cast<uint32_t>(lend_kc[c])));
                auto& cls = lru[lend_bytes[c]];
                for (int j = 0; j < lend_kc[c]; ++j) {
                    Lent& le = lent[b * lend_stride + j];
                    if (le.slot < 0) continue;
                    Slot& sl = slots[le.slot];
                    if (pass == 0 && j < used) {  // taken: the slab of expert e of this layer is there now
                        const int e = lend_rec_h[b * lend_stride + j];
                        const int g = moe_lids.empty() ? 0 : li * 512 + e;
                        if (e < 0 || e >= 512 || exp_slot[g] >= 0) {  // (the cache's books and the card disagree: stop rather than compute wrong)
                            std::fprintf(stderr, "[ncvk] lent slot: layer %d class %d take %d of %d: expert %d is already cached\n", li, c, j, used, e);
                            throw std::runtime_error("lent slot: a bad record");
                        }
                        sl.expert = g;
                        sl.last = cache_key(g);
                        sl.used = tick_no;
                        cls.insert({sl.last, le.slot});
                        exp_slot[g] = le.slot;
                        exp_dev[g] = sl.ptr;
                        ed_h[g].ptr = addr(sl.ptr);
                        ed_h[g].vram = 1;
                        ls_used += 1;
                        if (cache_check_on > 0) ck_taken.push_back(le.slot);
                        le.slot = -1;
                    } else if (pass == 1 && j >= used) {  // not taken: its expert back, unless the window put that expert elsewhere
                        const int gv = le.expert;
                        if (gv >= 0 && exp_slot[gv] < 0) {
                            sl.expert = gv;
                            sl.last = le.last;
                            exp_slot[gv] = le.slot;
                            exp_dev[gv] = sl.ptr;
                            ed_h[gv].ptr = addr(sl.ptr);
                            ed_h[gv].vram = 1;
                        } else {
                            sl.expert = -1;
                            sl.last = 0;
                        }
                        cls.insert({sl.last, le.slot});
                        le.slot = -1;
                    }
                }
            }
    const uint64_t z[3] = {0, 0, 0};
    q.memcpy(ring_cnt + 8, z, sizeof z);  // (a window with nothing lent reads no table)
    if (cache_check_wanted() && !ck_taken.empty()) { cache_check("lend_end", &ck_taken); ck_taken.clear(); }
}

void Engine::cache_check(const char* where, const std::vector<int>* slots_only) {
    if (!ed_h) return;
    q.wait();
    static uint8_t* buf = nullptr;
    static size_t cap = 0;
    size_t bad = 0, checked = 0;
    auto fail = [&](const char* what, int s, int g) {
        if (bad++ < 8) std::fprintf(stderr, "[ncvk] CACHE-CHECK %s: slot %d (%u B) expert %d (layer %d id %d): %s\n", where, s, s >= 0 ? slots[static_cast<size_t>(s)].bytes : 0u, g, g / 512, g % 512, what);
    };
    std::vector<int> all;
    if (!slots_only) { all.resize(slots.size()); for (size_t s = 0; s < slots.size(); ++s) all[s] = static_cast<int>(s); }
    for (int s : slots_only ? *slots_only : all) {
        const Slot& sl = slots[static_cast<size_t>(s)];
        const int g = sl.expert;
        if (g < 0) continue;
        if (exp_slot[static_cast<size_t>(g)] != s) { fail("exp_slot disagrees", s, g); continue; }
        if (exp_dev[static_cast<size_t>(g)] != sl.ptr) { fail("exp_dev disagrees", s, g); continue; }
        if (ed_h[g].ptr != addr(sl.ptr) || ed_h[g].vram != 1) { fail("directory disagrees", s, g); continue; }
        const uint8_t* ref = exp_host[static_cast<size_t>(g)];
        if (!ref) continue;
        const size_t nb = ents[static_cast<size_t>(g)].body_bytes;
        if (nb > cap) { cap = std::max<size_t>(nb, 4u << 20); buf = halloc<uint8_t>(cap); }
        q.memcpy(buf, sl.ptr, nb).wait();
        ++checked;
        if (std::memcmp(buf, ref, nb) != 0) {
            size_t first = nb, last = 0, nd = 0;
            for (size_t i = 0; i < nb; ++i) if (buf[i] != ref[i]) { first = std::min(first, i); last = i; ++nd; }
            const unsigned bv = buf[first], rv = ref[first];
            q.wait();
            q.memcpy(buf, sl.ptr, nb).wait();  // read again: a lasting change, or a bad read
            size_t nd2 = 0;
            for (size_t i = 0; i < nb; ++i) nd2 += buf[i] != ref[i];
            char msg[420];
            std::snprintf(msg, sizeof msg, "CONTENTS DIFFER from the RAM copy: %zu bytes in [%zu, %zu] of %zu (w2_off %u), card %02x RAM %02x; read again: %zu bytes differ; "
                          "device address 0x%llx (pool offset 0x%llx), tick %llu",
                          nd, first, last, nb, ents[static_cast<size_t>(g)].w2_off, bv, rv, nd2,
                          static_cast<unsigned long long>(addr(sl.ptr) + first), static_cast<unsigned long long>(addr(sl.ptr) + first - addr(slots[0].ptr)),
                          static_cast<unsigned long long>(tick_no));
            fail(msg, s, g);
        }
    }
    if (!slots_only)
        for (size_t g = 0; g < exp_slot.size(); ++g)
            if (exp_slot[g] < 0 && exp_host[g] && (exp_dev[g] || ed_h[g].vram)) fail("not cached but the directory says VRAM", -1, static_cast<int>(g));
    if (!slots_only || bad) std::fprintf(stderr, "[ncvk] CACHE-CHECK %s: %zu slots compared, %zu bad\n", where, checked, bad);
    if (bad) throw std::runtime_error("cache check failed");
}

int Engine::lring_slots() {
    static const int n = std::max(0, std::min(10 * kHistSlots, env_or("NCVK_WIN_LRING", loans_measured() ? 12 : 10 * kHistSlots)));
    return n;
}

uint8_t* Engine::dalloc_loan(size_t n, const void* src, int group) {
    uint8_t* p = dalloc<uint8_t>(n);
    uint8_t* h = nullptr;
    if (src) {
        if (lg[group].on && !(h = halloc<uint8_t>(n))) throw std::runtime_error("pinned allocation failed (a copy of the drafter's weights)");
        if (h) std::memcpy(h, src, n);
        for (size_t c = 0; c < n; c += (256u << 20)) q.memcpy(p + c, (h ? h : static_cast<const uint8_t*>(src)) + c, std::min<size_t>(256u << 20, n - c));
        q.wait();
    }
    lg[group].loans.push_back(Loan{p, n, h});
    return p;
}

float* Engine::dalloc_rows(size_t rows, size_t per_row, size_t keep) {
    float* p = dalloc<float>(rows * per_row);
    const size_t at[4] = {0, kPromptB, kPromptC, rows};
    const int grp[3] = {kLoanPrompt, kLoanPromptB, kLoanPromptC};
    for (int i = 0; i < 3; ++i) {
        const size_t a = std::max(at[i], keep), b = i == 2 ? rows : std::min(at[i + 1], rows);
        if (b > a && (b - a) * per_row * 4 >= (4u << 20))
            lg[grp[i]].loans.push_back(Loan{reinterpret_cast<uint8_t*>(p + a * per_row), (b - a) * per_row * 4, nullptr});
    }
    return p;
}

void Engine::prompt_take(int rows) {
    // (64 rows early: a product's last tile may be written whole)
    loan_take(kLoanRing);
    loan_take(kLoanPrompt);
    if (rows > kPromptB - 64) loan_take(kLoanPromptB);
    if (rows > kPromptC - 64) loan_take(kLoanPromptC);
}

bool Engine::loan_ok() const { return ed_h && window_moe_rows_ok(); }

void Engine::loan_give(int g) {
    LoanGroup& G = lg[g];
    if (!G.on || G.cache || G.loans.empty() || !loan_ok()) return;
    if (G.slots.empty()) {
        // carve slots of the cache's size classes over the loans, each class about as often as the cache has it
        std::vector<uint32_t> cb;
        std::vector<double> have, got;
        for (const auto& kv : lru) { cb.push_back(kv.first); have.push_back(static_cast<double>(std::max<size_t>(1, kv.second.size()))); got.push_back(0); }
        if (cache_heat > 0) {  // (by use count: as often as the cache lacks experts of the class; the small ones are the most numerous and the least cached)
            std::map<uint32_t, double> lack;
            for (const auto& en : ents) lack[en.body_bytes] += 1;
            for (const auto& sl : slots) lack[sl.bytes] -= 1;
            for (size_t c = 0; c < cb.size(); ++c) have[c] = std::max(1.0, lack[cb[c]]);
        }
        for (const Loan& L : G.loans) {
            size_t off = 0;
            for (;;) {
                int best = -1;
                for (size_t c = 0; c < cb.size(); ++c) {
                    const size_t sz = (cb[c] + 255u) & ~static_cast<size_t>(255);
                    if (off + sz > L.bytes) continue;
                    if (best < 0 || (got[c] + 1) / have[c] < (got[static_cast<size_t>(best)] + 1) / have[static_cast<size_t>(best)]) best = static_cast<int>(c);
                }
                if (best < 0) break;
                G.slots.push_back(static_cast<int>(slots.size()));
                slots.push_back(Slot{L.ptr + off, cb[static_cast<size_t>(best)], -1, 0});
                got[static_cast<size_t>(best)] += 1;
                off += (cb[static_cast<size_t>(best)] + 255u) & ~static_cast<size_t>(255);
            }
        }
        size_t nb = 0;
        for (const Loan& L : G.loans) nb += L.bytes;
        if (g <= kLoanKv0) std::fprintf(stderr, "[ncvk] %s on loan to the expert cache: %zu slots over %.0f MiB\n", G.name, G.slots.size(), nb / 1048576.0);
    }
    ++loan_gives;
    for (int s : G.slots) {
        slots[s].expert = -1;
        slots[s].last = 0;
        lru[slots[s].bytes].insert({0, s});
    }
    if (G.fill) {
        // the most used experts the cache does not hold, each into an empty slot of its size (copied from the RAM tier, in stream order)
        if (prior_order.empty() && !prior.empty()) {
            prior_order.resize(ents.size());
            std::iota(prior_order.begin(), prior_order.end(), 0);
            std::stable_sort(prior_order.begin(), prior_order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
        }
        std::map<uint32_t, std::vector<int>> empty;
        for (int s : G.slots) empty[slots[s].bytes].push_back(s);
        size_t left = G.slots.size();
        for (int e : prior_order) {
            if (!left) break;
            if (exp_slot[e] >= 0 || exp_dev[e] || !exp_host[e]) continue;
            auto it = empty.find(ents[e].body_bytes);
            if (it == empty.end() || it->second.empty()) continue;
            const int s = it->second.back();
            it->second.pop_back();
            --left;
            Slot& sl = slots[s];
            q.memcpy(sl.ptr, exp_host[e], sl.bytes);
            sl.expert = e;
            exp_slot[e] = s;
            exp_dev[e] = sl.ptr;
            ed_h[e].ptr = addr(sl.ptr);
            ed_h[e].vram = 1;
        }
    }
    G.cache = true;
}

void Engine::loan_take(int g) {
    LoanGroup& G = lg[g];
    if (!G.cache) return;
    q.wait();
    const double t0 = now_s();
    for (int s : G.slots) {
        Slot& sl = slots[s];
        lru[sl.bytes].erase({sl.last, s});
        if (sl.expert >= 0) {
            const int e = sl.expert;
            exp_dev[e] = nullptr;
            exp_slot[e] = -1;
            ed_h[e].ptr = addr(exp_host[e]);
            ed_h[e].vram = 0;
        }
        sl.expert = -1;
        sl.last = 0;
    }
    bool copied = false;
    for (const Loan& L : G.loans)
        if (L.host) {
            for (size_t c = 0; c < L.bytes; c += (256u << 20)) q.memcpy(L.ptr + c, L.host + c, std::min<size_t>(256u << 20, L.bytes - c));
            copied = true;
        }
    if (copied) {
        q.wait();
        loan_ms = 1e3 * (now_s() - t0);
    }
    ++loan_takes;
    G.cache = false;
}

// THE CACHE'S ORDER.  The victim is the slot with the lowest key.  cache_heat = 0: the step that used it last (LRU).  Else how often its
// expert was used, a use counting half as much every 0.7 * cache_heat tokens: the sum over the uses of exp((t_use - t) / cache_heat).
// Every expert's sum shrinks by the same factor from token to token, so the log of sum exp(t_use / cache_heat) keeps the order and only
// changes at a use.  An expert keeps its sum while it is out of the cache.  What is cached changes no reply, only the time.
void Engine::heat_add(int g) {
    if (cache_heat <= 0) return;
    if (heat.empty()) heat.assign(ents.size(), 0.0);
    const double x = heat_now / cache_heat + 1.0, h = heat[static_cast<size_t>(g)];  // (0: never used)
    heat[static_cast<size_t>(g)] = h <= 0 ? x : std::max(x, h) + std::log1p(std::exp(-std::fabs(x - h)));
}

uint64_t Engine::cache_key(int g) const {
    if (cache_heat <= 0) return tick_no;
    const double h = heat.empty() ? 0.0 : heat[static_cast<size_t>(g)];
    return static_cast<uint64_t>((h > 0 ? h : heat_now / cache_heat + 1.0) * 1048576.0);
}

void Engine::promote_step() {
    if (!ed_h || !hist_ready) return;
    const double t0 = now_s();
    hist_ready = false;
    gpu::event_synchronize(ev_hist);
    if (cache_check_wanted() && !ck_admitted.empty()) { cache_check("admitted", &ck_admitted); ck_admitted.clear(); }
    ++tick_no;
    heat_now += hist_win ? win_T : 1;
    // the last step's routing: stamp the hits, collect the misses that went through the scratch ring (their slab is in VRAM there now)
    std::vector<std::pair<int, int>> miss;  // (expert, scratch slot)
    const int nl = static_cast<int>(moe_lids.size());
    const int hw = hist_win ? 80 : 10;  // a window's record: [layer][80 ids, 80 slots]; a step's: [layer][10 ids], then [layer][10 slots]
    for (int li = 0; li < nl; ++li)
        for (int j = 0; j < hw; ++j) {
            const int e = hist_win ? whist_h[li * 160 + j] : hist_h[li * 10 + j];
            if (e < 0 || e >= 512) continue;
            const int g = li * 512 + e;
            const int s = exp_slot[g];
            if (s >= 0) {
                if (slots[s].used == tick_no) continue;
                heat_add(g);
                auto& cls = lru[slots[s].bytes];
                cls.erase({slots[s].last, s});
                slots[s].last = cache_key(g);
                slots[s].used = tick_no;
                cls.insert({slots[s].last, s});
            } else {
                const int k = hist_win ? whist_h[li * 160 + 80 + j] : hist_h[nl * 10 + li * 10 + j];
                if (k >= 0 && k < nstep) miss.push_back({g, k});
                if (k >= 0) heat_add(g);
            }
        }
    // admit them: the LRU slot of the same size the step did not use; the copy runs on the compute stream ahead of the next step's kernels,
    // so the directory can point to the slot at once (the device is idle now)
    int admitted = 0;
    for (const auto& mk : miss) {
        if (admitted >= max_promote) break;
        const int g = mk.first;
        auto it = lru.find(ents[g].body_bytes);
        if (it == lru.end() || it->second.empty()) continue;
        auto vi = it->second.begin();
        while (vi != it->second.end() && slots[vi->second].used >= tick_no) ++vi;
        if (vi == it->second.end()) continue;  // every slot of the class was used by the last step
        const auto victim = *vi;
        const int s = victim.second;
        Slot& sl = slots[s];
        const int gv = sl.expert;
        if (gv >= 0) {
            if (!exp_host[gv]) { it->second.erase(victim); continue; }  // no RAM copy: it stays (and leaves the candidates)
            exp_dev[gv] = nullptr;
            exp_slot[gv] = -1;
            ed_h[gv].ptr = addr(exp_host[gv]);
            ed_h[gv].vram = 0;
        }
        it->second.erase(victim);
        sl.expert = g;
        sl.last = cache_key(g);
        sl.used = tick_no;
        it->second.insert({sl.last, s});
        exp_slot[g] = s;
        exp_dev[g] = sl.ptr;
        const uint8_t* src = scratch[0] + static_cast<size_t>(ring_base() + mk.second) * scratch_bytes;
        if (cache_check_on > 0 && exp_host[g]) {  // (NCVK_CACHE_CHECK) the ring slot holds the expert's bytes before it is admitted
            static uint8_t* rb = nullptr;
            static size_t rcap = 0;
            const size_t nb = ents[static_cast<size_t>(g)].body_bytes;
            if (nb > rcap) { rcap = std::max<size_t>(nb, 4u << 20); rb = halloc<uint8_t>(rcap); }
            q.memcpy(rb, src, nb).wait();
            if (std::memcmp(rb, exp_host[g], nb) != 0) {
                size_t first = nb, last = 0, nd = 0;
                for (size_t i = 0; i < nb; ++i) if (rb[i] != exp_host[g][i]) { first = std::min(first, i); last = i; ++nd; }
                std::fprintf(stderr, "[ncvk] CACHE-CHECK ring slot %d (expert %d, layer %d id %d, %s step) differs before its admission: %zu bytes in [%zu, %zu] of %zu (w2_off %u)\n",
                             mk.second, g, g / 512, g % 512, hist_win ? "window" : "plain", nd, first, last, nb, ents[static_cast<size_t>(g)].w2_off);
                throw std::runtime_error("cache check failed (ring)");
            }
        }
        if (promo_pipe) {
            CopyEnt* row = promo_h + static_cast<size_t>(g / 512) * promo_w;
            int c = 0;
            while (c < promo_w && row[c].bytes) ++c;
            if (c < promo_w) row[c] = CopyEnt{addr(src), addr(sl.ptr), static_cast<uint32_t>((sl.bytes + 15) & ~static_cast<size_t>(15)), 0};
            else q.memcpy(sl.ptr, src, sl.bytes);  // (a layer has at most 10 misses a step, 80 a window: not reached)
            promo_fill = std::max(promo_fill, c + 1);
        } else {
            q.memcpy(sl.ptr, src, sl.bytes);
            if (cache_check_on > 0 && exp_host[g]) {  // (NCVK_CACHE_CHECK) the slot right after the copy, and the ring slot again
                static uint8_t* rb2 = nullptr;
                static size_t rcap2 = 0;
                const size_t nb = ents[static_cast<size_t>(g)].body_bytes;
                if (nb > rcap2) { rcap2 = std::max<size_t>(nb, 4u << 20); rb2 = halloc<uint8_t>(rcap2); }
                for (int pass = 0; pass < 2; ++pass) {
                    q.memcpy(rb2, pass ? src : sl.ptr, nb).wait();
                    size_t nd = 0, first = nb;
                    for (size_t i = 0; i < nb; ++i) if (rb2[i] != exp_host[g][i]) { ++nd; first = std::min(first, i); }
                    if (nd) std::fprintf(stderr, "[ncvk] CACHE-CHECK right after the admission copy: %s of expert %d differs: %zu bytes, first %zu (card %02x RAM %02x), slot %p ring %p\n",
                                         pass ? "the ring slot" : "the cache slot", g, nd, first, rb2[first], exp_host[g][first], static_cast<const void*>(sl.ptr), static_cast<const void*>(src));
                }
            }
        }
        ed_h[g].ptr = addr(sl.ptr);
        ed_h[g].vram = 1;
        ++admitted;
        if (cache_check_on > 0) ck_admitted.push_back(s);
    }
    n_promoted += admitted;
    if (o.prof) { prof.t["promote_host"] += now_s() - t0; prof.n["promote_host"] += 1; }
}

uint8_t* Engine::take_slot(int g, const std::vector<std::vector<int32_t>>* busy) {
    if (!ed_h || exp_slot[g] >= 0) return nullptr;
    auto it = lru.find(ents[g].body_bytes);
    if (it == lru.end()) return nullptr;
    const int layer = g / 512;
    if (adm_layer != layer || adm_tick != tick_no || adm_bytes != ents[g].body_bytes) {
        // the victims of this layer's admissions, oldest first: free slots and slots of this layer's experts that the chunk does not read
        // (an expert of another layer may be one that a later layer of this prompt chunk would have hit)
        adm_layer = layer; adm_tick = tick_no; adm_bytes = ents[g].body_bytes;
        // and only the oldest pp_admit_pct percent of the layer's slots: the newer ones hold the last answer's experts (a regenerated
        // answer reads them again)
        adm_victims.clear(); adm_vi = 0;
        int n_layer = 0;
        for (const auto& v : it->second) { const int gv = slots[v.second].expert; if (gv >= 0 && gv / 512 == layer) ++n_layer; }
        const int old_n = n_layer * pp_admit_pct / 100;
        int seen = 0;
        for (const auto& v : it->second) {
            if (static_cast<int>(adm_victims.size()) >= pp_admit) break;
            if (slots[v.second].used >= tick_no) continue;
            const int gv = slots[v.second].expert;
            if (gv >= 0 && gv / 512 == layer && ++seen > old_n) break;
            if (gv < 0 || (gv / 512 == layer && exp_host[gv] && !(busy && !(*busy)[static_cast<size_t>(gv % 512)].empty())))
                adm_victims.push_back(v.second);
        }
    }
    if (adm_vi >= adm_victims.size()) return nullptr;
    const int s = adm_victims[adm_vi++];
    Slot& sl = slots[s];
    it->second.erase({sl.last, s});
    const int gv = sl.expert;
    if (gv >= 0) {
        exp_dev[gv] = nullptr;
        exp_slot[gv] = -1;
        ed_h[gv].ptr = addr(exp_host[gv]);
        ed_h[gv].vram = 0;
    }
    sl.expert = g;
    heat_add(g);
    sl.last = cache_key(g);
    sl.used = tick_no;
    it->second.insert({sl.last, s});
    exp_slot[g] = s;
    exp_dev[g] = sl.ptr;
    ed_h[g].ptr = addr(sl.ptr);
    ed_h[g].vram = 1;
    return sl.ptr;
}

int32_t Engine::next_token_greedy() {
    // argmax of the last logits row (row index = number of rows computed - 1 is handled by the caller: nlog==1 -> row 0)
    argmax_rows(q, logits, V, am_d, 1);
    int32_t r;
    q.memcpy(&r, am_d, 4).wait();
    if (dma) { dma->check(); dma->step_done(); }
    return r;
}

}  // namespace ncvk
