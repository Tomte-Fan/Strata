#pragma once
// ncvk_serve.hpp - the Strata engine line protocol (stdin/stdout) on the ncvk runtime, with conversation prefix reuse.
//
//   out:  INFO ...            once, then  READY <max_ctx> stop
//   in :  GEN <max_new> [temperature=F] [top_p=F] [min_p=F] [top_k=N] [seed=N] [prefill=1] [predict=ids] <comma separated token ids>
//         STOP | QUIT | EXIT
//   out:  RESUME <n>          prompt tokens served from the cache (only when n > 0)
//         PP <done> <total> <ms> <tok/s>
//         T <id>              one per generated token
//         DONE <gen> <prompt_tokens> <pp_ms> <tg_ms> <finish> <mtp_acc> <mtp_drafted> <reused> <expert_hits> <expert_lookups> <pred_drafted> <pred_accepted>
//         ERR <code>
//
// Same lines as the ncx (CUDA) serve loop. The attention KV (keys, values, indexer keys) is positional and append-only, so a prefix of
// length L is reused by setting past = L. The recurrent GDP state cannot be rolled back, so the engine keeps checkpoints of it (host RAM) at
// every 4096 prompt tokens, the end of each prompt and the end of each generation; a request resumes from the checkpoint with the longest
// token prefix common to the new prompt (it must leave >= 1 token to forward, to get logits). A checkpoint is dropped when a later request
// overwrote the KV beyond its common prefix.
//
// Drafting (--dmtp5 SHARD, or --spec 1 for the lookup alone): INFO says mtp=1 when the DMTP-5 drafter is loaded.  A greedy request
// (temperature <= 0) runs the speculative cycle of ncvk_spec.hpp: the answer is the plain greedy one (a verify window gives the decode
// step's bits), more tokens a step where drafts are accepted.  A sampled request decodes one token a step.  The drafter's window is filled
// as the prompt's chunks run, and a checkpoint keeps it (with its position and h_prev), so a resumed request drafts with the whole window.
// DONE's <mtp_acc> <mtp_drafted> count the DMTP-5 drafts; the lookup's are on stderr ("[ncvk] spec: ...").
#include "ncvk_engine.hpp"

namespace ncvk {

struct ServeOpts {
    bool prefix_cache = true;
    int max_ckpts = 8;
    std::string vision;       // the Vision pack (--vision): the engine reads pictures
    bool vision_cpu = false;  // --vision-mode cpu: on the processor, else on the card
};

// returns the process exit code
int run_serve(Engine& e, const ServeOpts& so);

}  // namespace ncvk
