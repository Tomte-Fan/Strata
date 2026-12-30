# AMD Radeon on Linux: the Vulkan engine

Strata has a second engine for AMD Radeon RX 6000, 7000 and 9000 cards on Linux. It runs through Vulkan and the Mesa
RADV driver that every Linux distribution ships, so it needs no ROCm installation. It runs the same models and
features as the [HIP engine](AMD_HIP.md): the MTP draft layer, the DFlash2 drafter, the expert cache, KV streaming and
the server. On the three cards it was measured on, its replies decode faster than the HIP engine's (7-20% with a
drafter, 14-20% without). With the build of 2026-12-25 it reads prompts faster too,
except that a 16K prompt on an RX 9070 XT was 2% slower (numbers below).

There is no ready-made package yet. You build it from a source checkout and add the build to Strata (below).
Windows and macOS are not supported.

## What it needs

- Linux on x86-64 with an RX 6000 (gfx1030), RX 7000 (gfx1100) or RX 9000 (gfx1201) card. Measured on an RX 6900 XT,
  an RX 7900 XTX and an RX 9070 XT. Other cards of these families should work but were not tested.
- Mesa RADV 26.2 or newer (measured: 26.2.8 and 26.3.2 on Fedora 45, 26.3.1 to 26.3.3 on CachyOS). The kernel's amdgpu driver, as for
  any desktop.
- To build: the [Vulkan SDK](https://vulkan.lunarg.com/sdk/home) 1.4 (for `glslc`), CMake 3.20 or newer, Ninja and a
  C++20 compiler (built with GCC 14 and GCC 16).
- RAM for the experts the card does not hold, as with the HIP engine. On a computer with 64 GB of RAM, see
  [GTT limit](#the-gtt-limit-64-gb-computers) below.

## Build and use it

From the top of a source checkout, with the SDK's `bin` folder on your `PATH`:

```sh
cmake -S engine/vulkan -B engine/vulkan/build -G Ninja
ninja -C engine/vulkan/build strata
strata components add-build engine/vulkan/build --backend vulkan
```

`add-build` checks that the engine runs on this computer and uses it from then on
([SOURCE_INSTALL.md](SOURCE_INSTALL.md#using-an-engine-you-built-with-strata-launch)). `strata launch`, the server and
the app (Settings > Engine) then start it like any other engine. `strata components use newest` goes back to the
released engines.

The engine picks the first AMD card. To choose another one, set `HIP_VISIBLE_DEVICES` as for the HIP engine (the
numbering is the same), or `STRATA_VULKAN_RENDER_NODE=renderD129` for a render node. To use several cards for one
model, see [Two or more cards](#two-or-more-cards).

## Speed

Measured on 2026-12-09 with Qwen3.8-Flash-Next IQ3_S (native-experts pack) against the HIP engine built from the same
main (0.1.78, built for each card) on the same computers, one engine at a time. The RX 7900 XTX and the RX 6900 XT are
in one computer (EPYC 7453, 152 GB, Fedora 45, Mesa 26.2.8, Fedora's ROCm packages for HIP); the RX 9070 XT is in
another (Ryzen 7 7800X3D, 62 GB, CachyOS, Mesa 26.3.1), whose desktop it also draws.

Decode, six prompts of 256 new tokens each, two rounds alternating Vulkan and HIP (the lowest and highest round):

| tok/s, Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| DFlash2 | 80.3-80.4 / 69.7-69.9 | 106.1-107.7 / 99.2-101.5 | 61.8-63.8 / 52.3-52.5 |
| MTP | 75.7-76.5 / 67.8-68.0 | 94.8-95.6 / 82.2-82.8 | 53.9-54.3 / 47.1-47.2 |
| no drafter | 54.0-55.2 / 47.9-48.2 | 62.9 / 52.3 | 37.4-38.9 / 31.7-32.1 |

The server, measured with `terminal/tools/strata_bench.py` (DFlash2, a 32K context; two runs of the suite per card and
engine, alternating; medians over the requests of both runs):

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| chat decode, tok/s | 74.9 / 72.7 | 112.7 / 97.7 | 68.4 / 63.5 |
| 4K prompt, tok/s | 1,962 / 801 | 2,101 / 1,392 | 446 / 478 |
| 16K prompt, tok/s | 2,133 / 875 | 2,296 / 2,129 | 473 / 509 |
| agent session: first token of a turn, s | 1.28 / 2.32 | 1.08 / 1.28 | 4.05 / 3.86 |
| agent session: decode, tok/s | 85.4 / 90.9 | 123.2 / 114.6 | 73.6 / 66.8 |

So: replies decode faster on every card: 7-20% with a drafter and 14-20% without one in the decode runs, and 3% (RX
9070 XT) to 15% (RX 7900 XTX) in the server's chat test. Prompts are faster on the RX 9070 XT (about 2.4 times the
tokens a second at 4K and 16K) and the RX 7900 XTX (51% more at 4K, 8% at 16K), and 7% slower on the RX 6900 XT. The
first token of an agent turn (about 1,640 new tokens) comes 45% sooner than with HIP on the RX 9070 XT and 16% sooner
on the RX 7900 XTX, and 5% later on the RX 6900 XT. In the agent session the RX 9070 XT's replies decode 6% slower
than with HIP: its expert cache held 4,363 slots against HIP's 4,810, because this engine keeps 1,280 MiB free after
the cache (HIP 700) and counts the VRAM the desktop holds. The RX 6900 XT's HIP engine needs the rocBLAS note in
[AMD_HIP.md](AMD_HIP.md) on a distribution whose rocBLAS ships the RX 6000 kernels only for `gfx10-3-generic` (Fedora
45; see [RDNA2](AMD_HIP.md#rdna2-gfx1030)): the server does it by itself, the decode runs above set
`ROCBLAS_TENSILE_LIBPATH`.

Through `strata launch` on 2026-12-25, against the released HIP engine 0.1.94 (the one Strata 0.2.43 and
0.2.44 install, the package for each card), on the same two computers (now Mesa 26.3.2 on the first and 26.3.3 on the second): upstream's
benchmark (`terminal/tools/strata_bench.py`, Terminal 0.1.95 from this branch), the same IQ3_S pack and the same
arguments for both engines (a 32K context, int8 KV; DFlash2 on the RX 7900 XTX and the RX 6900 XT, the MTP at `--spec 4`
on the RX 9070 XT), four starts in the order HIP, Vulkan, Vulkan, HIP, medians of the two starts of each engine:

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| chat decode, tok/s | 67.1 / 61.8 | 109.5 / 89.0 | 64.5 / 53.4 |
| 4K prompt, tok/s | 2,598 / 1,901 | 2,422 / 1,784 | 1,110 / 909 |
| 16K prompt, tok/s | 3,305 / 3,369 | 3,441 / 3,210 | 1,198 / 1,151 |
| agent decode, tok/s | 87.8 / 72.1 | 113.2 / 102.6 | 71.7 / 56.3 |
| agent first token, s | 1.2 / 1.2 | 0.9 / 1.0 | 2.3 / 2.4 |

Replies decode faster on every card: 9% (RX 9070 XT) to 23% (RX 7900 XTX) in chat, 10% to 27% in the agent session. A 4K
prompt reads 22-37% faster. A 16K prompt reads 7% faster on the RX 7900 XTX, 4% faster on the RX 6900 XT and 2% slower on
the RX 9070 XT. One of the RX 7900 XTX's two 4K numbers was low (2,123 and 2,721 tok/s; see [Limits](#limits)).

### Qwen4-35B-A3B

The engine runs Qwen4-35B-A3B when it is built for that model's shape: add `-DSTRATA_GEOMETRY=q4_lite` to the `cmake`
line above (a build runs one model family, as with the HIP engine). Its expert files in K-quant and IQ1 / IQ2 formats
run too (the Unsloth and ISTA-DASLab builds).

Measured on 2026-12-17 with Unsloth's UD-Q4_K_XL against the released HIP engine 0.1.83 (Strata 0.2.33, the package
for each card), on the two computers above (Mesa 26.3.2 on both). Prompt in one chunk, then 256 new tokens; two rounds
alternating Vulkan and HIP (the lowest and highest round):

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| 16-token prompt, ms | 94-105 / 125-128 | 78-79 / 232-240 | 170-193 / 405-409 |
| 961-token prompt, ms | 367-368 / 440-441 | 237-240 / 441-447 | 880-887 / 912-940 |
| 3,965-token prompt, ms | 882-884 / 899-910 | 740 / 927-930 | 1,988-1,991 / 1,996-2,003 |
| decode, no drafter, tok/s | 77.9-78.0 / 65.4-66.6 | 86.6 / 60.9-61.0 | 58.8-58.9 / 47.1-47.5 |
| decode, MTP, tok/s | 117.7-120.1 / 92.8-94.2 | 130-131 / 94-98 | 86.4-86.5 / 71.0-71.1 |

So every prompt and every decode measured is faster than with HIP. The closest is the RX 6900 XT's 3,965-token prompt,
under 1% apart. On the RX 6900 XT the prompt's dense products use the card's FP16 dot instruction (`v_dot2_f32_f16`,
through RADV's `VK_VALVE_shader_mixed_float_dot_product`), with FP32 sums as rocBLAS uses there, and its expert products
a tile of 128 threads, so two workgroups share a compute unit. Both also apply to Flash-Next on that card: its IQ3_S
prompts there went from 2,711-2,730 to 1,959-1,971 ms at 961 tokens and from 8,476-9,245 to 4,332-4,341 ms at 3,965
tokens (the same build with `STRATA_VK_PFGEMM_BIG=0 STRATA_VK_MMQ_BIG=0`, 2026-12-17; not yet measured against HIP).

DFlash2 runs for Qwen4-35B-A3B too: the RadixArk drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, the pack Strata's setup makes from it)
with `--draft-tap block-input`. Decode of 256 tokens after a short chat prompt and after a 961-token prompt, 2026-12-17, two
rounds (tok/s). The HIP column is 0.1.83 with 0.2.33's arguments and its Compact `.strata` build, so its files differ from
Vulkan's UD-Q4_K_XL:

| tok/s | Vulkan DFlash2 | Vulkan MTP | HIP DFlash2 |
|---|---|---|---|
| RX 9070 XT, chat | 129.3-131.5 (`--spec 4`) | 114.5-115.3 (`--spec 3`) | 128.5 (`--spec 6`) |
| RX 9070 XT, 961 tokens | 147.9-148.1 (`--spec 4`) | 131.1 (`--spec 4`) | 117.1 |
| RX 7900 XTX, chat | 154.8-155.2 (`--spec 8`) | 146.1-146.6 (`--spec 4`) | 120.7-136.0 (`--spec 5`) |
| RX 7900 XTX, 961 tokens | 164.2-164.5 (`--spec 8`) | 152.2-152.5 (`--spec 4`) | 116.0-118.6 |
| RX 6900 XT, chat | 101.2-102.2 (`--spec 8`) | 91.3-91.6 (`--spec 3`) | 78.1-79.3 (`--spec 6`) |
| RX 6900 XT, 961 tokens | 105.8-105.9 (`--spec 8`) | 101.8-101.9 (`--spec 4`) | 88.2-90.1 |

Each Vulkan figure is the drafter at its fastest window of those measured (DFlash2 4, 6 and 8; MTP 2, 3 and 4), with
`--draft-conf 0.35`.

To use it from Strata, build a second copy for Qwen4 and add it the same way:

```sh
cmake -S engine/vulkan -B engine/vulkan/build-q4 -G Ninja -DSTRATA_GEOMETRY=q4_lite
ninja -C engine/vulkan/build-q4 strata
strata components add-build engine/vulkan/build-q4 --backend vulkan
```

`add-build` asks the build which model it was made for (`strata --geometry`) and keeps it as the engine for
Qwen4-35B-A3B. The engine for the other models stays as it is. It also asks whether the build reads Strata's own
Compact, Balanced and Ultra files (`strata --expert-support 150,150,2048,512`). A build from this release does, and
`strata launch` then offers Qwen4 as it does with the HIP engine: the `.strata` files first, Compact by default, then
the GGUF builds. A build without them (configured with `-DSTRATA_Q4S=OFF`, or an older one) is offered the GGUF builds
only (UD-Q4_K_XL first). From the command line: `strata launch --family qwen4-35b-a3b --model Compact` or
`--model UD-Q4_K_XL`.
Drafting Auto uses DFlash2 on this engine, with window 6 on RX 9000 cards and 8 on RX 7000 and RX 6000 cards (the
fastest windows in the table above, except that on the RX 9070 XT window 6 was faster than 4 over six chat prompts and the 961-token
prompt on 2026-12-19: 132.3-133.6 tok/s against 129.6-131.3, mean of the seven). Setup downloads the drafter (0.79 GB) with the model. With several requests at
once, Auto uses the MTP. With the HIP engine nothing changes: Auto is the MTP there.

Checked on 2026-12-17 on the RX 9070 XT: `strata launch --family qwen4-35b-a3b --model UD-Q4_K_XL` installed the
model and the drafter and served it with DFlash2. The same chat request (300 new tokens, twice) decoded at 138.8-142.9
tok/s through the server, and at 114.6-120.2 tok/s with `--drafting mtp`.

Measured again on 2026-12-19 against the released HIP engine 0.1.85 (Strata 0.2.35), six short chat prompts of 256 new
tokens each, mean tok/s. On the RX 9070 XT both engines read the same UD-Q4_K_XL file:

| RX 9070 XT, UD-Q4_K_XL on both | Vulkan | HIP 0.1.85 |
|---|---|---|
| DFlash2, window 6 | 130.0 | 129.6 |
| DFlash2, window 8 | 131.7 | 133.6 |
| MTP, `--spec 4` | 118.8 | 118.0 |

So on the same file the two engines are within 1.5% of each other there. HIP reads its own Compact `.strata` build
faster: 138.2 tok/s with DFlash2 at window 6 (Vulkan's best on UD-Q4_K_XL: 131.3, window 8). Each engine's Auto
(Vulkan's was DFlash2 at window 4 then, now 6; HIP: the MTP at `--spec 4` on Compact) gave 126.6 and 120.4. On the RX 7900 XTX and the
RX 6900 XT (one round each of a short chat prompt and a 961-token prompt, 256 tokens), Vulkan with UD-Q4_K_XL was ahead
of HIP 0.1.85 with Compact in every prompt and every decode measured, except decode without a drafter on the RX 7900
XTX: 88.3-88.5 against HIP's 79.2-89.9 tok/s.

The DFlash2 drafter's attention in 16-bit numbers and its draft head in Q4_0, 2027-01-01, Compact, a 32K context. The attention is on
by default, the Q4_0 head on cards with matrix cores (`STRATA_DF2_ATTN_F16=0` and `STRATA_DF2_HEAD_Q4=0` turn them off). They change
the drafts only: with fixed window sizes (`STRATA_DETERMINISTIC=1`) 24 of 24 replies on the RX 9070 XT were the same with both on,
with both off and without drafting.

| Chat / sampled, tok/s | Before | Attention | Attention and head | HIP 0.1.100 |
|---|---|---|---|---|
| RX 9070 XT | 160.4 / 157.3 | 161.0 / 158.5 | **164.1 / 162.4** | 117.4 / 115.5 |
| RX 7900 XTX | 171.1 / 168.4 | 172.7 / 170.4 | **173.0 / 168.8** | 157.1 / 157.5 |
| RX 6900 XT | 124.5 / 120.4 | **125.0 / 121.5** | 124.5 / 122.4 | 90.2 / 90.6 |

The bold ones are the defaults. Each engine drafts with its own default: DFlash2 on Vulkan, the MTP on HIP. On the RX 7900 XTX and the
RX 6900 XT the gain is 1% or less.

### Qwen4-35B-A3B from Strata's Compact file

Since 2026-12-19 the Qwen4 build reads Strata's `.strata` files, with the same kernels' work split as HIP: the prompt's
experts in tiles on the matrix cores (RX 7000 and 9000) or with the FP16 dot instruction (RX 6000), decode on their own
kernels. Measured on 2026-12-19 against the released HIP engine 0.1.85 (its package for each card), the same Compact
files and arguments. Prompt time in ms, the whole prompt including the refill of the expert slots it lends:

| Prompt, ms | RX 9070 XT, Vulkan / HIP | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| 961 tokens | 350-365 / 430-432 | 331 / 599-611 | 669-676 / 1,352-1,355 |
| 3,965 tokens | 1,321-1,328 / 1,377-1,379 | 986-1,013 / 1,396 | 2,314-2,340 / 4,179-4,231 |
| 16K tokens | 4,296 / 4,626 | 3,917 / 4,813 | 8,784 / 15,873 |

Decode of 256 tokens, mean tok/s over six chat prompts (RX 6900 XT: over four; the first two ran on a cold page cache
for both engines):

| tok/s | Vulkan DFlash2 | Vulkan MTP `--spec 4` | HIP DFlash2 | HIP MTP |
|---|---|---|---|---|
| RX 9070 XT | 155.3 (window 6), 159.6 (8) | 137.1 | 138.2 (window 6) | 120.6 (`--spec 4`) |
| RX 7900 XTX | 176.2 (window 8) | 152.0 | 153.3 (window 5) | 140.1 (`--spec 4`) |
| RX 6900 XT | 134.5 (window 8) | 106.4 | 95.7 (window 6) | 83.2 (`--spec 3`) |

So Compact is faster than UD-Q4_K_XL on this engine too (the RX 9070 XT's DFlash2 at window 6: 155.3 against 130.0
tok/s), and every prompt and decode above is faster than with HIP. The answers are not HIP's bit for bit. After 22
prompts of 100 to 3,900 tokens, the next-token distribution differs from HIP's by a mean KL divergence of 0.21, with the
same top token in 19 of 22. HIP against itself, with the prompt in 512-token pieces, differs by 0.32 (8 prompts). Only
the Compact file was tested; Balanced and Ultra were not.

Through `strata launch` on 2026-12-25 (the same benchmark and computers as for Flash-Next above, against the HIP
engine 0.1.94), Compact with a 32K context and the same draft depth for both engines (`--spec 4` on the RX 9070 XT and
the RX 7900 XTX, `--spec 3` on the RX 6900 XT):

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| chat decode, tok/s | 134.9 / 108.2 | 147.1 / 142.8 | 102.2 / 81.5 |
| 4K prompt, tok/s | 5,861 / 5,256 | 5,491 / 4,742 | 2,041 / 1,998 |
| 16K prompt, tok/s | 6,340 / 5,903 | 6,061 / 5,389 | 2,097 / 2,016 |
| agent decode, tok/s | 244.2 / 226.8 | 271.5 / 255.4 | 213.6 / 146.9 |
| agent first token, s | 0.4 / 0.4 | 0.4 / 0.4 | 1.0 / 1.0 |

All of it is as fast as with HIP or faster. On the RX 7900 XTX the chat decode is about level: HIP's two starts gave 134.1
and 151.5 tok/s, Vulkan's 146.1 and 148.0.

The Qwen4 engine keeps 1,280 MiB of video memory free on every card (below that, the draft layer was pushed out of
video memory on a 24 GB card that also drives a display, and decode got slower). Strata never asks it for less: the app
passes a larger number when its own rule wants more (1,536 MiB on a 16 GB card that drives a display) and no number
otherwise, and serve drops the 512 MiB that setup writes for the GGUF builds. A number you set yourself is kept as it is.

### NemoChonk-Nano-95B-A7B

NemoChonk has an engine program of its own, `strata-nemochonk`, as on the other backends. Build it with the switch
below and add its folder the same way:

```sh
cmake -S engine/vulkan -B engine/vulkan/build-nc -G Ninja -DSTRATA_VK_NEMOCHONK=ON
ninja -C engine/vulkan/build-nc strata-nemochonk
strata components add-build engine/vulkan/build-nc/nemochonk --backend vulkan
```

`add-build` keeps it as the engine for NemoChonk-Nano-95B-A7B only. `strata launch --family nemochonk` then runs the
model on it. It reads Strata's `.strata` files (Compact and Ultra) and speaks the same server protocol as the HIP
engine. It does not read the GSQ-RCO GGUF builds: Strata does not offer them with this engine, and says so when one is
named (they need the HIP engine). It reads pictures on the card (`--vision cpu` for the
processor, `--vision off` for none): `strata launch` downloads the 1.7 GB picture file as with the HIP engine. A build added before
2026-12-28 reads none, and Strata turns pictures off on it. It keeps 0.6 GiB of the card's memory
free beside its expert cache, or 0.2 GiB on the three cards below when no other program uses the card's memory as it
starts (`--reserve-gib X` changes that). It reads a prompt 4,096 tokens at a time, the RX 6900
XT 2,048 (`--chunk N` sets it); between prompts the buffers for that hold experts. A card this was not measured on, with less than 14 GiB free
once the model's fixed part is loaded, reads 1,024 at a time and keeps the buffers.

It drafts, and a drafted reply is the plain reply bit for bit: a verify window runs 2 to 8 drafted tokens through the
model at once, each row with the plain step's arithmetic. There are two drafters. DMTP-5 (`--dmtp5 FILE`) reads the
same DMTP5 file as the HIP engine; it uses all 512 of the file's experts on a card with 22 GiB or more, and the 64 most
used on a smaller one. Lookup (`--spec 1`) drafts from earlier text of the conversation and needs no file. With
DMTP-5 the server drafts every request; with lookup alone only greedy ones (temperature 0). What `strata launch` starts
when nothing is said:

| Card | Drafting by default |
|---|---|
| RX 7900 XTX (gfx1100, 24 GB) and RX 9070 XT (gfx1201, 16 GB) | lookup, then DMTP-5; lookup only while the DMTP5 file is not there |
| RX 6900 XT (gfx1030, 16 GB) | lookup only, so nothing is downloaded |
| other cards | none |

The 16 GB rule goes by the chip, so it also takes in the RX 9070 and the RX 6800, 6800 XT and 6950 XT, which were not
measured. `--mtp on` adds DMTP-5 on any card (a 1 GiB download); `--mtp off` turns drafting off. `--dmtp5-lossy` (off
by default) checks a window's rows in one pass with int8 activations, as the HIP engine's DMTP-5 did when this was written (0.1.88); its replies are
then not the plain replies. The drafting goes by the card each start runs on, not the card setup ran on: a computer
with an RX 7900 XTX and an RX 6900 XT drafts with DMTP-5 on the first and lookup alone on the second, from one setup.
A `--mtp on|off` given to setup or `strata launch`, or the app's Draft layer switch, holds on every card.

On 2027-01-01 and 02, against the HIP engine 0.1.101 (Strata 0.2.49), through `strata launch` with a 32K context and each
engine's default drafting: three chat questions of 200 tokens (greedy), fifteen of 160 tokens at temperature 0.7, and new
prompts of 2,451 and 9,821 tokens (the median of three), in tok/s; a range is two or three starts:

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| chat | 102.0-102.1 / 102.4-102.6 | 149.0-149.5 / 148.8-151.5 | 67.3 / 58.7 |
| sampled chat | 91.2-91.5 / 90.3-90.4 | 134.4-135.3 / 128.5-136.7 | 64.6 / 55.6 |
| 2,451-token prompt | 2,893-2,897 / 2,815-2,817 | 2,695-2,704 / 2,413-2,441 | 1,074 / 904 |
| 9,821-token prompt | 3,161-3,165 / 3,000-3,006 | 2,908-2,912 / 2,519-2,540 | 1,197 / 854 |

With a 128K context the RX 9070 XT chats at 100.2 tok/s and samples at 88.0 (HIP 102.2 and 90.6).

Chat had been 7-12% behind on the RX 9070 XT and the RX 7900 XTX, because it waited for experts that were not on the card.
Since then more of them stay there, with the same replies (813 turns compared on the RX 9070 XT):

- the expert that was used least often lately makes room, no longer the one not used for the longest time
  (`NCVK_CACHE_HEAT=128`, in tokens; `0` goes back)
- the unused part of the KV cache is lent to experts in steps of 2,048 positions, no longer 8,192 (`NCVK_KV_BAND`)
- buffers of long drafted windows are lent until one comes (`NCVK_WIDE_LOAN=0` turns it off), and the landing slots for missed
  experts are fewer (`NCVK_WIN_LRING`, `NCVK_RING_STEP`)
- less video memory is kept free (above)

Together with these, chat went from 85.7 to 100.2 tok/s with a 128K context on the RX 9070 XT.

A sampled reply no longer copies whole rows of scores to the processor: the card picks the entries that can be among the 512
largest, and the processor draws from those. 2,000 draws gave the same tokens as from the whole rows. Sampled chat on the
RX 7900 XTX: 123.0 -> 129.9-130.3 tok/s. `NCVK_GPU_CANDS=0` turns it off, `2` compares both.

Measured on 2026-12-29 with the Compact file and a 32K context, against the released HIP engine 0.1.96 (the one Strata
0.2.44 installs, the package for each card), each engine with its default drafting: DMTP-5 on the RX 7900 XTX on both
engines; on the RX 9070 XT lookup alone on the Vulkan engine (`--spec 1`) and DMTP-5 on the HIP engine; on the RX 6900 XT
lookup alone on the Vulkan engine and the HIP engine's own lookup drafting. The computers are the two above. Upstream's
benchmark: `strata launch` (Terminal 0.1.96 from this branch) and `terminal/tools/strata_bench.py`, four starts in the
order HIP, Vulkan, Vulkan, HIP, medians of the two starts of each engine. On the RX 9070 XT the two HIP starts are from
earlier the same day: one of the two beside the Vulkan starts ran far below the other (4K prompt 2,532 and 3,153 tok/s),
on a computer whose kernel had begun to stall on pinned memory. The other one read the 16K prompt at 3,250 tok/s:

| Vulkan / HIP | RX 9070 XT | RX 7900 XTX | RX 6900 XT |
|---|---|---|---|
| chat decode, tok/s | 77.6 / 91.3 | 125.0 / 129.1 | 63.0 / 55.0 |
| 4K prompt, tok/s | 2,817 / 3,115 | 2,783 / 2,538 | 1,361 / 817 |
| 16K prompt, tok/s | 2,614 / 3,020 | 2,638 / 2,667 | 1,335 / 808 |
| agent decode, tok/s | 196.2 / 197.8 | 280.7 / 318.1 | 165.4 / 154.4 |
| agent first token, s | 0.9 / 0.8 | 0.9 / 0.9 | 1.7 / 2.5 |

On the RX 6900 XT the Vulkan engine is faster at all of it. On the RX 7900 XTX it reads the 4K prompt 10% faster, the 16K
prompt 1% and chat 3% slower, and agent turns decode 12% slower. On the RX 9070 XT agent turns decode
about as fast as with HIP, and the Vulkan engine reads the 4K prompt 10% and the 16K prompt 13% slower and chats 15%
slower. The agent figure is the median of 15 turns, and a turn is either mostly drafted or hardly at all, so it moves with the number of
drafted turns.

A window's missed experts over the copy queue, 2026-12-29: the layer is routed before its mixer runs, and the card's copy
(SDMA) queue brings the missed experts in while the mixer, the shared expert and the experts already on the card are
computed. Before, shaders copied them after the mixer. It is on for the RX 6900 XT: agent decode in the benchmark
above 128.4 -> 165.4 tok/s, the engine's own agent sessions (48 turns a run) 82.4 -> 93.8-94.2 with the same replies.
On the RX 9070 XT it is on for plain steps too (`NCVK_DMA=3`): those sessions 92.5 -> 106.2-107.4, with the same replies.
On the RX 7900 XTX it was off at first: 6 of about 1,700 replayed turns gave another reply with it and 2 of about 1,400
without it. The cause was not found; that card has a faulty bit in its video memory. On 2027-01-02, 3,207 greedy turns with it
and 1,104 without all gave the same replies, and it is on there too: chat 147 -> 149.5 tok/s, sampled chat 130 -> 135.
`NCVK_DMA=0` turns it off, `NCVK_DMA=1` turns it on for another card.

Prompts on the RX 9070 XT, 2026-12-29: a prompt is read 4,096 tokens at a time, no longer 2,048, so an expert that is not on
the card is copied once where it was copied twice. The other steps take 1,024 of those tokens at a time (`NCVK_PP_SLICE`),
which keeps the expert cache at 7.2 GiB (7.4 before). A layer is also routed before its mixer runs, as HIP does, and its
missed experts are copied meanwhile. In the benchmark above, both runs with DMTP-5 drafting: 4K prompt 2,372 -> 2,715 tok/s,
16K 2,303 -> 2,545, first token of an agent turn 1.1 -> 0.9 s. The replies were the same in the engine's own test: 192 agent
turns, and prompts of 4,000 and 16,000 tokens with a 32K and a 128K context. `NCVK_PP_EARLY=0` turns it off;
`NCVK_PP_EARLY=1` turns it on for another card, where it was not measured.

On 2026-12-25, against HIP 0.1.94 (Strata 0.2.43), the Vulkan engine then read prompts 23-31% faster on all three cards; its own
numbers were the same within 3%.

On 2026-12-23, against HIP 0.1.91 (Strata 0.2.40), the engine's own test client against the real server (`--ram-gib 40`, decode
tok/s after the first token, medians of 2-3 runs): greedy chat, sampled chat (temperature 0.7), a 4-turn conversation,
regenerate (greedy, then sampled), stop and resume (two cases), and an 8,599-token prompt:

| Vulkan / HIP | RX 7900 XTX | RX 9070 XT | RX 6900 XT |
|---|---|---|---|
| greedy chat | 114.5 / 118.0 | 75.5 / 73.2 | 62.7 / 52.6 |
| sampled chat | 96.2 / 83.1 | 75.2 / 63.9 | 60.6 / 52.7 |
| conversation | 207.4 / 183.5-198.8 | 108.9 / 109.3 | 93.8 / 50.7 |
| regenerate | 174.7 / 174.2 | 98.6 / 111.0 | 79.0 / 50.7 |
| sampled regenerate | 93.1 / 79.5 | 71.2 / 59.6 | 57.6 / 50.4 |
| stop and resume | 156.5 / 156.2, 113.0 / 114.1 | 81.7 / 78.6, 75.5 / 73.3 | 68.9 / 46.5, 61.8 / 52.9 |
| long prompt | 159.2 / 132.1 | 89.3 / 84.6 | 75.4 / 49.4 |

The two benchmarks send different prompts and give the engines different amounts of RAM; which of the two causes the
difference was not measured. The RX 7900 XTX in these runs has one faulty bit in its video memory (a HIP-only memory
test found it too), so its server runs count for speed only. The drafted replies were the plain replies bit for bit in
the engine's own tests on all three cards.

Without drafting:

measured on 2026-12-20 with the Compact file, one engine at a time, a 32K context, against the released HIP engine
0.1.85 (the package for each card). Strata 0.2.35 had no Linux HIP NemoChonk engine for the RX 9070 XT: its HIP column is the
same engine built from main (1503ce9f3) for gfx1201, run with the system's ROCm.

| Vulkan / HIP | RX 7900 XTX | RX 6900 XT | RX 9070 XT |
|---|---|---|---|
| 4,096-token prompt, tok/s | 1,978-1,982 / 1,552-1,566 | 970-975 / 380-381 | 1,410-1,415 / 568-625 |
| decode after it (64 tokens), tok/s | 91.8-92.2 / 75.3-75.4 | 54.3 / 48.8 | 62.8 / 62.2 |
| chat, 8 prompts of 200 tokens, mean tok/s | 96.5-96.6 / 76.1-76.3 | 56.5-56.6 / 49.8 | 66.9 / 65.1-65.2 |
| through the server, 4 prompts of 256 tokens, tok/s | 96.9-98.5 / 77.2-77.4 | 56.0-56.2 / 49.7-49.8 | 65.7-66.4 / 63.7-64.3 |

The first three rows are the engines' own benchmarks, two runs each. The server row is `strata launch` from a 0.2.35
package, the four prompts twice in each of two starts; the RX 9070 XT's HIP build was added with `strata components
add-build`. The RX 6900 XT reads the prompt with the FP16 dot instruction, as for Qwen4 above. In these runs the RX 6900 XT and RX
9070 XT read the prompt 1,024 tokens at a time (now 4,096, above), the RX 7900 XTX 2,048. On the RX 9070 XT, 2,048 reads the 4,096-token
prompt at 1,792-1,810 tok/s but keeps 3,009 experts on the card instead of 3,394, and the decode after it falls to
60.4-60.5 tok/s. The next-token predictions were compared position by position with the HIP engine's (run on the RX 7900
XTX): the top token agreed in 99.0% of 1,739 decode positions on the RX 7900 XTX and the RX 6900 XT, the KL divergence
under 0.001; in the prompt, measured on 2026-12-19, in 99.3-99.4% of 6,739 positions on each of the three cards. Every
change of 2026-12-20 gave the same tokens as the build before it on each card. Only the Compact file and one card at a
time were tested.

Decode, where it differs from the HIP engine: a missed expert is copied over PCIe into a slot on the card (a 16 GB
card misses about 55-70 of a step's 280), and that copy is most of a step on a PCIe 4.0 card. The Vulkan engine copies
it in three parts (the first product's weights, then the two halves of the second's) and computes beside each part
what does not need it: the shared expert and the experts already on the card first, the missed experts' first product
while their second part comes in. Chat, 8 prompts of 200 tokens, against the order before (2026-12-20, the same
tokens): RX 9070 XT 62.0 -> 66.1-66.5 tok/s, RX 7900 XTX 91.8-92.6 -> 96.2-96.5, RX 6900 XT 52.4-52.9 -> 56.5-56.6.
`NCVK_HITS_FIRST=0` turns it off.

On the RX 9070 XT the copies that move a step's missed experts into the card's cache also run during the next step,
beside its PCIe copies, instead of before it (~0.45 ms a step). Against the build without it (2026-12-20, the same
tokens): chat 66.3 -> 66.8-66.9 tok/s, decode after a 4,096-token prompt 62.0-62.1 -> 62.8-62.9, through the server
65.1-65.9 -> 65.7-66.4. On the RX 7900 XTX it was not faster (through the server 96.2-98.2 -> 95.3-97.0) and on the RX
6900 XT it made no difference, so it is on only on a card with matrix cores and less than 14 GiB free after the model's
fixed part. `NCVK_PROMO_PIPE=1` or `0` turns it on or off.

Prompts, 2026-12-28 (the same tokens as the build before in every comparison, a 32K context):

- the sparse attention works out two of the 16 heads in one group, so a key and a value are read once for both. An
  8,048-token prompt: RX 7900 XTX 1,790 -> 1,886 tok/s, RX 6900 XT 683 -> 796 (one run each).
  `NCVK_DSA_HG=1` goes back, `4` takes four heads.
- the RX 6900 XT reads the prompt 2,048 tokens at a time, no longer 1,024: the same prompt 725-726 -> 1,071-1,073
  tok/s, sampled chats 61.1-61.5 -> 60.6-60.8 tok/s, an 8-turn conversation 61.9-62.1 -> 60.8-61.2 (two runs each).
  With a 128K context 715 -> 1,055 and 60.2 -> 59.4 (one run each). `--chunk 1024` goes back.
- the RX 7900 XTX reads the prompt 4,096 tokens at a time, no longer 2,048: the same prompt 1,945 -> 2,304-2,314 tok/s (HIP 0.1.96:
  2,331). The 200 tokens after it come at 136-138 tok/s instead of 144-145, once: the prompt and a reply of 943 tokens take 8.26 s
  instead of 8.84 s. A conversation 121-122 -> 119-121 tok/s. With a 128K context the prompt 1,845 -> 2,212 (one run each).
  `--chunk 2048` goes back. The RX 6900 XT stays at 2,048: with a 128K context it gained 6% of the prompt for 4% of
  a conversation. On the RX 9070 XT the conversation then fell from 70.5 to 57.8 tok/s; it reads 4,096 since its prompts run
  in slices (above).

The tables of 2026-12-23 and 2026-12-20 above were measured before this.

Later turns of an agent session, 2026-12-28: with the reasoning off, a prompt ends in an empty reasoning block that the
same turn leaves out once a reply follows it. The engine kept a restart point only after that block and at every 4,096
tokens, so a next turn read the conversation again from the last 4,096 border. It now keeps one right before the block,
as the HIP engine does. A session of five prompts, about 1,850 new tokens each from the second on, 32K context, the
same replies before and after; seconds to the first token of prompts 2 to 5 (2,277 to 7,809 tokens):

| | before | with the restart point | now | HIP |
|---|---|---|---|---|
| RX 7900 XTX, DMTP-5 | 1.53, 2.32, 1.07, 2.13 | 1.14, 1.36, 1.09, 1.12 | 0.98, 0.99, 0.99, 1.03 | 0.95, 1.04, 0.93, 0.95 |
| RX 6900 XT, lookup | 2.69, 4.06, 1.82, 3.65 | 1.93, 2.17, 1.92, 1.95 | 1.74, 1.75, 1.73, 1.79 | 2.43, 2.68, 2.50, 2.53 |
| RX 9070 XT, lookup | | 1.83, 2.10, 1.82, 1.90 | 1.21, 1.24, 1.24, 1.28 | |

"Now" adds four things: a restart point is copied to its own memory beside the next work (about 30 -> 10 ms, two a turn),
a few tokens past a 4,096 border no longer get a prompt step of their own (up to 190 ms), a layer's independent expert
products run beside each other and its shared expert runs while the processor sorts the tokens (about 0.95 -> 0.89 s for
1,844 tokens on the RX 7900 XTX), and the RX 9070 XT read the prompt 2,048 tokens at a time, no longer 1,024 (now 4,096, above). A few
turns on the RX 7900 XTX and the RX 6900 XT took 0.5 to 0.9 s longer, with the build before too; the cause is not known.

HIP is the released engine 0.1.96 on the same computer. HIP and the older columns are one session each; "now" was the same within
0.02 s in three sessions apart from such a turn on the RX 7900 XTX and the RX 6900 XT, and is one session on the RX 9070 XT. `NCVK_PRE_TAIL=0` turns the restart point off.

Pictures, 2026-12-28 (the engine's own protocol, Compact, `--vision NemoChonk-Nano-95B-A7B-Vision.strata`): the card reads them
in the prompt's buffers, so they take no video memory, and the weights wait in 1.6 GiB of RAM. `--vision-mode cpu` reads them
on the processor with the exact arithmetic instead (EPYC 7453, 24 threads):

| Picture | RX 7900 XTX | RX 6900 XT | Processor |
|---|---|---|---|
| 560 x 392 (280 tokens) | 0.20 s | 0.28 s | 4.5-5.0 s |
| 1400 x 980 (1,750 tokens) | 1.6 s | 2.2-2.6 s | 49 s |
| 1540 x 1540 (3,025 tokens, the largest) | 4.0-4.1 s | on the processor | 107 s |

The first token of a question about the small picture comes after 0.7 s on the RX 7900 XTX and 0.9 s on the RX 6900 XT (the
first request after a start: 1.7 and 1.1 s), about the large one after 2.6 and 4.3 s. The card's rows point the same way as the processor's: cosine 0.9993 to
0.99996 on average over a picture's tokens, 0.85 for the worst single token (made-up test pictures with large empty areas). A
picture of more than 2,560 tokens (5,120 with 4,096-row prompt chunks, 1,280 with 1,024) goes to the processor. The same picture again resumes from
the kept prompt; another picture under the same words does not.

A short turn after a kept prompt, 2026-12-28: the prompt's expert products use tiles of 16 or 32 rows where 64 are not needed
(cards with matrix cores), with the same replies: 20 new tokens 146 -> 135 ms, 64 202 -> 185 ms on the RX 7900 XTX.
Up to 32 new tokens run with the reply's own products instead (`NCVK_PP_WIN=0` turns that off). A reply can differ from the one
with it off (the first token was the same in 48 of 48, the first eight in 41 of 48 on the RX 7900 XTX and 42 of 48 on the RX 6900 XT):

| New tokens, ms | 8 | 20 | 32 |
|---|---|---|---|
| RX 7900 XTX, off / on | 104 / 43 | 148 / 83 | 163 / 117 |
| RX 6900 XT, off / on | 138 / 76 | 264 / 164 | 305 / 278 |

Long prompts, 2026-12-30: the attention, the state mixer and the indexer of a prompt can run on the card's matrix cores. This is on
by default on the RX 9070 XT and the RX 7900 XTX (`NCVK_PP_CM=0` turns it off) and off elsewhere (`NCVK_PP_CM=31` turns it on). The
RX 6900 XT has no matrix cores and uses only the two parts that need none, with the same replies (2027-01-01: a 71,316-token prompt
1,074 -> 1,113 tok/s, a 9,821-token one 1,196 -> 1,200). The products use 16-bit numbers, so a reply can differ slightly from the one with it off.
Prompt tok/s through the server at `--context 128k`, off -> on, and HIP 0.1.99 on the same day:

| Prompt tokens | 2,451 | 9,821 | 22,643 | 71,316 |
|---|---|---|---|---|
| RX 9070 XT, off -> on | 2,600 -> 2,890 | 2,540 -> 3,160 | 2,480 -> 3,220 | 2,120 -> 3,155 |
| RX 9070 XT, HIP | 2,710 | 2,955 | 2,900 | 2,860 |
| RX 7900 XTX, off -> on | 2,345 -> 2,590 | 2,420 -> 2,840 | 2,385 -> 2,900 | 2,155 -> 2,795 |
| RX 7900 XTX, HIP | 2,270 | 2,450 | 2,380 | 2,505 |

The speed of the reply itself is the same with it on or off.

Sampled replies, 2026-12-28: the pick of the 512 likeliest tokens takes 0.19 ms a token instead of 0.47 (EPYC 7453). RX
7900 XTX, 8 chats of 160 tokens: 97.1-97.2 -> 99.0-100.1 tok/s, RX 6900 XT 60.7-61.0 -> 61.3-61.6.

Sampled replies (temperature above 0) are drafted too when DMTP-5 is loaded (`NCVK_SPEC_SAMPLED=0` turns that off, `=1`
turns it on for lookup alone, where it brought nothing). Each drafted token is checked with the reply's own random
numbers, so a seed gives the same reply with it and without it. RX 7900 XTX, 8 chats of 160 tokens and two seeds:
temperature 0.7 99.4 -> 107.7 tok/s, temperature 1.0 98.5 -> 104.9, all 32 replies the same. RX 9070 XT, 2026-12-29, 32
such chats and a three-turn code chat: 75.0 and 74.9 -> 82.0 and 81.8 tok/s, all 35 replies the same.

RX 9070 XT, 2026-12-29, 32K context, lookup alone -> DMTP-5: greedy chat 77.4 -> 87.9 tok/s (3 and 11 runs), a whole agent
session 143.8 -> 150.3 while its median turn went from 198.0 to 187.4, temperature 0.7 chat 74.4 -> 80.9.

How it gets there, so the numbers can be checked:

- **Matrix cores.** On RX 7000 and 9000 cards the prompt's products run on the cards' matrix cores through
  `VK_KHR_cooperative_matrix`: the expert products in FP16 for every expert format of the Flash-Next and Qwen4 files
  (each token's activations scaled to stay in FP16's range in the down rows), int8 for any other; the dense
  products in FP16 (BF16 operands are turned into FP16 as they load, which is exact for the values these products see).
  RX 6000 cards have no matrix cores and keep the plain kernels.
- **Experts sorted on the card.** On RX 7000 and 9000 cards with the IQ3_S pack, the card itself sorts each layer's
  tokens by expert, and the FLOAT16 products read the sorted lists directly; RX 6000 cards sort them on the CPU while
  the card waits. The prompt's expert copies are marked with an event every 16 experts, not every one: on Vulkan each
  event is a separate submit to the card. The CPU share is off on these cards, because the card is faster from 1,000
  tokens up. It is off on the RX 6800 / 6900 too: with it, a Flash-Next prompt of 1,899 tokens took 2.86 s on an
  RX 6900 XT, without it 2.10 s. The ring that streams the prompt's experts holds 384 of them, not 512: the slots are lent from the expert
  cache and refilled after every prompt, and the larger ring did not read faster.
- **Large copies in pieces.** A copy to or from ordinary memory goes in 8 MiB pieces, so the CPU's part of one piece
  runs while the card copies the next. The server's conversation checkpoint after each prompt (112 MB) takes 16 ms on
  the RX 7900 XTX, as with HIP; it took about 100 ms in one piece.
- **Prompt attention in one pass** per query and KV head, on every card.
- **Decode** keeps whole verify windows on the GPU with one submit each, and waits for the CPU's expert rows on the
  GPU itself (`VK_AMD_device_coherent_memory`), not through host callbacks.

Landing slots, 2027-01-01: on the RX 9070 XT a reply keeps 16 of the 192 slots that missed experts are copied into, and the
others hold experts until the next prompt needs them (`NCVK_RING_STEP=512` keeps them all). The step from 192 to 64 took chat from
89.4-89.7 to 91.3-91.4 tok/s, with the same replies and the same prompt speed. On the RX 6900 XT 64 changed nothing (63.8 either way)
and 16 was slower (67.3 -> 62.3), so it keeps its slots.

## Pictures

The engine folder carries two picture readers: `strata-vision`, on the CPU, and `strata-vision-vulkan`, on the card
through Vulkan. Neither needs ROCm. Strata picks one by the card's memory, as for every engine: the GPU reader on a card
with 24 GB or more, the CPU reader below that. `--vision gpu` or `--vision cpu` chooses for yourself. If the GPU reader
does not start, the server reads pictures on the CPU and says so in its log.

The GPU reader runs on the engine's card, chosen the same way (`HIP_VISIBLE_DEVICES`, `STRATA_VULKAN_RENDER_NODE`). It
keeps about 1.2 GB of VRAM. It starts before the engine, so the engine leaves that room free.

Time to read one picture with Qwen3.8-Flash-Next's picture tower. The RX 7900 XTX and RX 6900 XT are in one computer
(Fedora, EPYC 7453); the RX 9070 XT is in another (CachyOS, Ryzen 7 7800X3D):

| Picture | RX 9070 XT | RX 7900 XTX | RX 6900 XT | CPU reader (7800X3D / EPYC) |
|---|---|---|---|---|
| 320 x 240 (80 image tokens) | 0.02 s | 0.02 s | 0.06 s | 0.29 s / 0.4 s |
| 896 x 896 photo (784 image tokens) | 0.16 s | not measured | not measured | 4.1 s / not measured |
| 1,600 x 1,200, read at 972 image tokens | 0.26-0.29 s | 0.25 s | 0.79 s | 5.5 s / 7.9 s |

On a card under 24 GB the reader's 1.2 GB comes out of the expert cache. On the RX 9070 XT (16 GB) the cache had 15%
fewer slots and text replies were about 6% slower (74 against 79 tok/s, one run each), which is why such a card keeps
the CPU reader unless you ask for `--vision gpu`.

The RX 7000 and 9000 cards do the products on their matrix cores. The RX 6000 cards have none and use plain kernels.
The GPU reader's output matches the CPU reader's (cosine similarity 0.99999 or higher on all three cards).

## The GTT limit (64 GB computers)

The experts that do not fit in the card live in pinned system memory that the GPU reads directly. The kernel lets the
GPU map at most half of the RAM by default (the GTT limit), and the IQ3_S pack's experts take 46.84 GiB. On a computer
with 64 GB of RAM the engine then backs only part of them for the GPU, says so at start, and copies the rest through
the CPU, which is much slower. Raise the limit with a kernel parameter, for example 56 GiB on a 64 GB computer:

```
ttm.pages_limit=14680064
```

(pages of 4 KiB). Add it to the kernel command line in your boot loader and reboot. Computers with 128 GB of RAM or
more do not need it.

## Switches

Every one of these is a measurement or rollback switch; the defaults are the measured best.

| Switch | Effect |
|---|---|
| `STRATA_VK_COOPMAT=0` | no matrix cores (the plain kernels, as on RX 6000) |
| `STRATA_VK_MMQ_CM=0` | the prompt's expert products on the plain int8 kernel |
| `STRATA_VK_MMQ_H11=0` | the prompt's gate/up and down products on the matrix cores in int8, not FLOAT16 |
| `STRATA_VK_MMQ_H11_DOWN=0` | only the prompt's down products in int8; gate/up stay in FLOAT16 |
| `STRATA_VK_H11_FMT=0` | RX 7000 and 9000: the prompt's fused expert products on the one FLOAT16 kernel for every format, not the format's own copy of it (the same results; the format's copy is about 4% faster on a 16K prompt's experts) |
| `STRATA_VK_H11_PF=0` / `=1` | RX 7000 and 9000: the prompt's fused expert products load the next step's weights and inputs before the current step's products (the same results). On by default for IQ4_NL, IQ3_S, IQ2_S and Q2_0 experts, about 1-2.5% faster on their 16K-prompt products (RX 7900 XTX, RX 9070 XT); `=0` turns it off, `=1` also takes it for IQ3_XXS and IQ4_XS (IQ3_XXS measured slower) |
| `STRATA_VK_FUSED=0` | RX 7000 and 9000: the prompt's experts sorted by expert on the CPU, as on RX 6000, not on the card |
| `STRATA_PREFILL_COPY_EVENT_EVERY=1`, `STRATA_PREFILL_COPY_WAIT_DEDUPE=0` | an event for every expert the prompt streams (the default is one for every 16th, and one wait per release) |
| `STRATA_PREFILL_CPU_SHARE=auto` | The CPU takes some of a short prompt's experts (off by default on RX 7000, RX 9000 and the RX 6800 / 6900) |
| `STRATA_PREFILL_RING=512` | RX 7000 and 9000: the prompt's 512-slot expert ring (the default is 384) |
| `STRATA_VK_STAGE_PIECE_MIB=0` | a large copy to or from ordinary (unpinned) memory in one piece, not 8 MiB pieces |
| `STRATA_VK_FILL_SDMA=0` | the expert cache's refills on the compute queue, not the copy engines |
| `STRATA_VK_STAGE_PACK_MIB=0` | each small upload in a staging buffer of its own, not shared ones of 8 MiB. The refill of the slots a 3,965-token Qwen4 Compact prompt lends then takes 468 ms on an RX 9070 XT, not 177-196 (2026-12-19) |
| `STRATA_VK_STAGE_FLUSH_MIB=N` | a long run of uploads (that refill) is handed to the card every N MiB (default 128; `=0`: at the end). On the RX 9070 XT: 8 MiB 263 ms, 32 177, 128 144-145, at the end 177 |
| `STRATA_VK_STAGE_THREADS=N` | the copies of the refill into staging memory on N worker threads (default 4; `=0`: on the engine's own thread, 157-158 ms instead of 144-145) |
| `STRATA_VK_STAGE_UP_CACHED=1`, `=0` | uploads staged in cached memory on every card, or on none (default: RX 9000 only, where a 3,965-token Compact prompt took 1,380 ms, not 1,469) |
| `STRATA_VK_Q4S_MM=0` | Qwen4 Compact: the prompt's experts on the decode kernels, not in tiles (the 961-token prompt on an RX 9070 XT: 905-918 ms, not 436) |
| `STRATA_VK_Q4S_MM_CHECK=N` | Qwen4 Compact: for the first N expert calls of a prompt, the tiles against the decode kernels (a diagnostic: prints how far apart they are) |
| `STRATA_VK_GEMM_CM=0`, `STRATA_VK_GEMM_CM_BF16=0` | the prompt's dense products (all, or the BF16 ones) on the plain kernel |
| `STRATA_VK_GEMM_CMG=0` / `=1` | RX 7000 and 9000: the prompt's dense matrix-core products (and the hyper-connection down and up) on the kernels of before, which wait for each step's loads, not the ones that load the next step while the current one multiplies (the same bits either way). A 16K Flash-Next prompt through the server on an RX 7900 XTX: 3,222-3,228 tokens/s with `=0`, 3,419-3,433 with the new kernels (HIP 0.2.37 the same day: 3,382). One-shot on an RX 9070 XT: 4,839-4,885 ms with `=0`, 4,685-4,737 ms with the new kernels (2026-12-23). `=1` uses them on any card with FLOAT16 matrices |
| `STRATA_VK_PROMPT_ATTN=0` | the prompt's attention through the decode kernels |
| `STRATA_VK_PA_CM=0` | RX 7000 and 9000: the prompt's attention on the plain kernel, not the matrix cores (the default for Qwen4; `=1` uses the matrix cores for Flash-Next too, which measured no faster there) |
| `STRATA_VK_PA_F16=0` | RX 6000: the prompt's attention over fp16 K/V (the default) on the plain kernel of before, which reads every key four times. On an RX 6900 XT a 16K prompt's attention then takes 2,838-2,856 ms, not 1,764 (2026-12-18, two runs each); `=1` uses the new kernel on RX 7000 and 9000 too, where it measured slower |
| `STRATA_VK_PA_R=0` | RX 7000 and 9000, Qwen4: the prompt's attention on the matrix-core kernel of before, not the one built for the card's operand order |
| `STRATA_VK_PF_FLOOR=0` | RX 7000 and 9000, Qwen4: a prompt streams every expert the card does not hold from 1,024 tokens, not from the card's own floor, and the CPU share stays off; RX 7900 XTX, Flash-Next: from 1,024 tokens, not from 512 |
| `STRATA_VK_PFGEMM_BIG=0` | RX 6000: the prompt's dense products on the 64-wide tile, not the 128 one (`=1`: the 128 tile at any size) |
| `STRATA_VK_BIG_SPLIT=0` | RX 6000: a dense product of few 128 tiles over a long k (the hyper-connection down, the router) in one piece, not in up to 8 slices of k. On an RX 6900 XT a 16K prompt's down+silu then takes 1,382-1,446 ms, not 1,144-1,146, and the prompt 14.89-14.96 s, not 14.68 (2026-12-18, two runs each); `=N` takes N slices |
| `STRATA_VK_GEMM_THIN_N=0` | the prompt's products of at most 8 columns (the hyper-connection mix) on the tiles of a long prompt, not the dot shape. On an RX 6900 XT a 16K prompt's inject then takes 394-397 ms, not 103, and the prompt 14.95-14.98 s, not 14.68; on an RX 7900 XTX (as the build before) inject 142 ms, not 52-58, and the prompt 5.84-5.90 s, not 5.81-5.83 (2026-12-18, two runs each) |
| `STRATA_VK_UPMIX=0` | the prompt's hyper-connection up projection and the stream mix as two passes, not one (the same bits either way). On a 16K Flash-Next prompt the two stages then take 375 ms, not 213, on an RX 7900 XTX; 439, not 212, on an RX 9070 XT; and 638, not 337, on an RX 6900 XT (2026-12-22) |
| `STRATA_VK_HCDOWN=0` | RX 7000 and 9000: the prompt's hyper-connection down and inject as two products over the same rows, not one. On a 16K Flash-Next prompt down+silu and inject then take 266 ms, not 189, on an RX 7900 XTX, and 257, not 182, on an RX 9070 XT (2026-12-22). `STRATA_VK_HCD_WGS=N` sets how many workgroups a short prompt's product is cut into (default 256) |
| `STRATA_VK_GRW4=0` | the hyper-connection write and the next norm with 4-byte loads, not 16-byte ones (the same bits). On a 16K Flash-Next prompt "hc write" then takes 276 ms, not 267, on an RX 7900 XTX; 403, not 394, on an RX 9070 XT; and 431, not 407, on an RX 6900 XT (2026-12-22) |
| `STRATA_VK_COMB4=0` / `=1` | the prompt's MoE combine one element a thread (`=0`), or a token a workgroup with 16-byte rows (`=1`; the same bits either way). The second is on by default for Qwen4 on an RX 9000 card: on a 16K Qwen4 prompt the whole prompt then takes 2,894 ms, not 2,923, on an RX 9070 XT. On an RX 7900 XTX and an RX 6900 XT it was no faster, so it is off there (2026-12-22). Where the experts' rows are FP16 (`STRATA_PF_DM16`, below) the combine takes the 16-byte form unless `=0` |
| `STRATA_PF_DM16=0` / `=1` | the prompt's fused experts write their rows for the MoE combine as FP16 (`=1`) or FP32 (`=0`, the default). `=1` is taken only by the Flash-Next build on RX 7000 and 9000 cards, as HIP does on RX 7000: half the bytes written and read, a 16K prompt about 2-3% faster (RX 7900 XTX, RX 9070 XT, 2026-12-22). It is off by default because the first answer's scores move by up to 0.68 (top-1 the same on 2K, 8K and 16K prompts; they already differ from HIP's by up to 1.56) |
| `STRATA_VK_BF16_DOT2=0` | RX 6000: the prompt's BF16 products (the hyper-connection read, the router) on the 128 tile in FP32, not turned to FP16 for the FP16 dot instruction. On an RX 6900 XT a 16K prompt then takes 14.66-14.67 s, not 14.18-14.20, and a 4K one 3.77 s, not 3.67 (2026-12-18, two runs each) |
| `STRATA_VK_MIXDOT=0` | RX 6000: the 128 tile in FP32, without the FP16 dot instruction |
| `STRATA_VK_MMQ_BIG=0` | RX 6000: the prompt's expert products on the 256-thread tile (`=1`: the 128-thread one at any size) |
| `STRATA_I8_DEFER=0` | RX 6000, Flash-Next: an expert that no token of the prompt picked cuts the open group of expert products short again, as before. On the server, an RX 6900 XT then reads the 4K prompt at 767-770 tokens a second, not 874-878 (2026-12-18, two runs each) |
| `STRATA_VK_HOST_UNCACHED=0` | no device-uncached host memory (the hand-off waits go through host callbacks) |
| `STRATA_VK_GTT_RESERVE_MIB=N` | GTT left free for later allocations (default 6144) |
| `STRATA_VULKAN_RENDER_NODE=renderD12N` | the card to run on, or several in the order of the split: `renderD129,renderD128` |
| `STRATA_SPLIT_OVERLAP=0` | several cards: strictly one after the other (see [Two or more cards](#two-or-more-cards)) |
| `STRATA_VK_IDLE_SUSPEND_S=N` | a server lets the card power down N seconds after its last request (default 60; see [At idle](#at-idle)) |
| `STRATA_VK_KEEP_AWAKE=1`, `=0` | keep the card awake for the whole run (no power saving at idle), or never (the card may then power down during the start too) |
| `STRATA_PREFILL_ROUTED_STREAM=0` | RX 7000 and 9000: a prompt copies every expert it streams, in order, without the routed stream (see below the table) |
| `STRATA_VK_RS_COLD=N` | with the routed stream: an expert counts as rarely used when the earlier prompts predict fewer than N of the chunk's tokens for it (default 3) |

The routed stream is on by default on the RX 7000 and 9000 cards: a prompt copies each layer's rarely used experts only
after the layer has picked its experts, and skips those no token picked. It learns which experts are rarely used from
the prompts before it, so it starts with the second prompt of a conversation (or the second chunk of a long one). The
results are the same bits: the same first logits at every prompt size measured. Measured on 2026-12-08 against the same
build with `STRATA_PREFILL_ROUTED_STREAM=0` (Qwen3.8-Flash-Next IQ3_S, two runs each):

| Without / with the routed stream | RX 9070 XT | RX 7900 XTX |
|---|---|---|
| server, agent turns of real source code and documents (1,500-2,150 new tokens), turns 2-8, ms | 1,639-1,720 / 1,409-1,564 | 1,386-1,430 / 1,159-1,309 |
| server, agent turns of random words (about 1,650 new tokens), turns 2-6, ms | 1,660-1,666 / 1,154-1,180 | 1,402-1,404 / 1,038-1,070 |
| 6,000 tokens in chunks of 2,000, ms | 4,557-4,607 / 4,131-4,227 | 3,706-3,708 / 3,365-3,367 |
| 8,000 tokens in chunks of 4,000, ms | 4,062-4,067 / 3,918-3,962 | within the noise |

The first turn of a conversation, and a prompt read in one chunk, take the same time either way. The RX 6900 XT does
not use it (its prompt experts do not run on the fused kernels); `STRATA_PREFILL_ROUTED_STREAM=1` changes nothing
measurable there.

A server's replies stay the same when the draft windows follow a fixed cost table: measured over eight turns on the
RX 9070 XT with `STRATA_SPEC_FIXED=1`, the table `--deterministic` uses (a server with `"draft_costs": true` uses its
own once it has learned one). Without a fixed table, which is the default on Linux, the draft policy picks each
window's size from measured times. A faster prompt can change one window, and with it which missed
experts the CPU computes instead of the card. The two round their sums differently, so a reply can change after a few
tokens, as it can with any change in speed. On the RX 9070 XT this changed 2 of 8 replies at about the 20th token.

## At idle

A server lets the card power down (amdgpu's runtime suspend) when it has had no request for 60 seconds. While it starts
and while a request runs, the engine keeps the card awake: a card that powered down in the middle of the start
sometimes faulted on the RX 7900 XTX. The HIP engine keeps the card awake for as long as it runs.

What it saves, measured on 2026-12-09 at the wall on the computer with the RX 7900 XTX and the RX 6900 XT: about 150 W
with the RX 7900 XTX powered down at idle, against 175-180 W with it held awake. The RX 6900 XT in that computer never
powered down, with or without Strata. What it costs: the first request after the card powered down waits for it to
wake up, about 1.7 s more on the RX 7900 XTX (a short chat took 2.4-2.8 s instead of 0.5-0.9 s; 60 wake-ups, no
fault). A request within the 60 seconds finds the card awake. `STRATA_VK_IDLE_SUSPEND_S=N` changes the 60 seconds,
and `STRATA_VK_KEEP_AWAKE=1` keeps the card awake for the whole run.

## Two or more cards

One model can run across several Radeon cards, also of different families: each card runs some of the layers and holds
their experts (a layer split, [MULTI_GPU.md](MULTI_GPU.md)). Name the cards:

```sh
strata launch --gpu 0,1
```

The numbers are HIP's, as for one card. Strata puts the faster card last. To name render nodes yourself instead, set
`STRATA_VULKAN_RENDER_NODE=renderD129,renderD128` (first card first) and give the engine `--layer-split auto`.

**A second card adds memory, not speed.** If the model already runs well on your fastest card, use that card alone.
Measured on 2026-12-27 on one computer (EPYC 7453, 152 GB, Mesa 26.2.8). Lowest and highest of two to four starts:

| | RX 7900 XTX alone | with an RX 6900 XT |
|---|---|---|
| Flash-Next IQ3_S (DFlash2), chat reply, tok/s | 104-105 | 94 |
| the same, code reply, tok/s | 129-132 | 134-139 |
| the same, first token of a 16K prompt, s | 5.0 | 7.7-7.8 |
| Flash-Next UD-Q4_K_XL (DFlash2), chat reply, tok/s | 68-79 | 73-74 |
| the same, code reply, tok/s | 97-104 | 99-103 |
| the same, first token of a 16K prompt, s | 6.0 in two starts, 11.3 and 13.0 in two | 8.1-8.2 |
| Qwen4-35B-A3B, chat reply, tok/s | 116 | 75-78 |
| the same, first token of a 16K prompt, s | 3.0 | 4.0-4.2 |

This computer has a lot of fast RAM, so the experts that one card does not hold cost little here. A computer with
less RAM or fewer CPU cores was not measured.

- The next card's work is queued before the card in front of it has finished (`STRATA_SPLIT_OVERLAP`). This is on by
  default here; `STRATA_SPLIT_OVERLAP=0` runs the cards strictly in turn. Qwen4 chat went from 65 to 73 tok/s with
  the same text, Flash-Next chat from 68 to 89.
- Each card keeps its layers' experts in RAM pages of its own, so both copy at full speed (27 GB/s each). The token
  table is held in RAM once per card (322 MiB for IQ3_S).
- `--pipeline-windows` is switched off on a split (the log says so), and `--parallel` runs one group of requests at a
  time: with two windows in flight on one card the engine stopped with a GPU error.
- NemoChonk runs on one card. `--peer-device` is not supported.
- Tested with these two cards only, one of each. Not tested: two equal cards, RX 9000 cards in a split, three or more
  cards, pictures on a split.

## Messages you can ignore

- `WARNING: radv is not a conformant Vulkan implementation, testing use only.` RADV prints this for some cards; it does
  not affect the engine.
- `ATTENTION: default value of option radv_device_coherent_memory overridden by environment.` The engine turns this
  RADV option on for itself (it is what lets the GPU wait for the CPU without host callbacks).

## Limits

- Linux only. Several cards: see [Two or more cards](#two-or-more-cards) for what works and what does not.
- Several requests at once (`--parallel 2` or more) run, but a request is drafted only while it runs alone: the engine
  has no per-request drafters. So Auto uses the MTP with `--parallel`, and `--drafting dflash2 --parallel N` does too
  (Strata says so). For one conversation at a time leave `--parallel` out: Auto then uses DFlash2, about 12% faster
  than the MTP on the RX 7900 XTX (table above). Speed with several requests was not
  compared with HIP. The first 0.1.96 build (c88eb397c) stopped with SIGABRT as soon as two requests overlapped.
- With a large context, the engine may keep part of the conversation (its K/V) in RAM without being asked
  (`STRATA_KV_AUTO_RESIDENT`). That copy is pinned whole at the start, as with `--kv-resident`. The step-by-step
  pinning of the HIP engine (`STRATA_KV_HOST_LAZY`) is not supported and is ignored, so this uses more RAM than HIP.
- Tested with Qwen3.8-Flash-Next (the IQ3_S native-experts pack and Unsloth's UD-Q4_K_XL), Qwen4-35B-A3B (Unsloth's
  UD-Q4_K_XL and UD-IQ4_XS, ISTA-DASLab's GSQ-RCO-Q3_K_XL and GSQ-RCO-IQ2_S, Strata's Compact) and NemoChonk-Nano-95B-A7B
  (Compact).
  Other models were not tested.
- Qwen4-35B-A3B: of Strata's own files only Compact was tested (Balanced and Ultra were not); there are no card tests
  for its kernels yet.
- NemoChonk-Nano-95B-A7B: no GSQ-RCO GGUF builds (Compact and Ultra only). On the RX 9070 XT the HIP engine
  is faster at it since Strata 0.2.44, in prompts, chat and agent turns; on the RX 7900 XTX in agent turns (table above).
- KV formats: FP16 and int8 everywhere; q4_0 and the mixed K8V4 run the older attention kernels in the prompt.
- RX 6900 XT prompts were 7% slower than with the HIP engine in the runs of 2026-12-09 (no matrix cores; the plain
  kernels and the CPU-sorted path); through `strata launch` on 2026-12-25 they were 4-22% faster (Flash-Next, above).
- On a 16 GB card that also draws the desktop (the RX 9070 XT above), the expert cache is about 10% smaller than
  HIP's, and in the runs of 2026-12-09 replies in a long agent session decoded 6% slower than with HIP. In
  the runs of 2026-12-25, with the MTP, they decoded 22% faster (Flash-Next, above).
- On the RX 7900 XTX, about one 4K prompt in five read at two thirds of the usual speed in one series of runs (the
  gate/up products took 1,043 ms of GPU time, not 431), with this build and the one before it. The next 16 runs were
  all normal. On 2026-12-25 one of two starts read the 4K prompt at 2,123 tok/s, the
  other at 2,721. The cause was not found.
