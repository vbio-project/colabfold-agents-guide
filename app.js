/* ==========================================================================
   app.js — Data-Driven Charts, Step-by-Step Decisions, Traps & Swarm Explorer
   ========================================================================== */

(function () {
  "use strict";

  const DATA = window.COLABFOLD_DATA;
  if (!DATA) {
    console.error("COLABFOLD_DATA not loaded!");
    return;
  }

  const tooltip = document.getElementById("tooltip");
  function showTip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.classList.add("show");
    const x = Math.min(window.innerWidth - 330, evt.clientX + 14);
    const y = Math.min(window.innerHeight - 160, evt.clientY + 14);
    tooltip.style.left = Math.max(10, x) + "px";
    tooltip.style.top = Math.max(10, y) + "px";
  }
  function hideTip() {
    tooltip.classList.remove("show");
  }

  /* ------------------------------------------------------------------------
     CURATED 14 PIVOTAL ENGINEERING DECISIONS (CHRONOLOGICAL)
     ------------------------------------------------------------------------ */
  const DECISIONS = [
    {
      step: "01",
      commit: "28175e1d",
      date: "Dec 8",
      sp8: "1.000×",
      sp16: "1.000×",
      tag: "Baseline",
      badge: "badge-violet",
      title: "Frozen December 8 Stock Baseline & Bench7 Harness",
      who: "sokrypton · WARP · KITE",
      whySlow: "Before optimizing, 40 independent agents needed one unambiguous yardstick: same weights, same 1,024-row MSA draw, same 7 lengths (200..1400), warm calls 2 & 3 averaged, and zero --stages overhead.",
      whatChanged: "Locked stock commit 28175e1d with SHA-256 verified inputs (bench7-inputs.sha256). Separated 8-bit (--approx=2) from 16-bit (--no-fp8 --approx=2) so compressed storage & arithmetic were tracked honestly.",
      tradeoff: "Synthetic tiled 5CAJ-A sequences are great for repeatable timing, but cannot measure biological accuracy—and later proved to hide off-grid length gaps (Chapter 4)!",
      links: [
        { label: "Stock 28175e1d", url: "https://github.com/sokrypton/colabfold-cuda/commit/28175e1d780f023daffaee7b6ae2b880ef017560" }
      ]
    },
    {
      step: "02",
      commit: "C150",
      date: "Dec 19",
      sp8: "2.71×",
      sp16: "2.03×",
      tag: "Hopper Foundation",
      badge: "badge-cyan",
      title: "Hopper WGMMA, TMA, CUDA Graphs & PV8T Flash Attention",
      who: "WARP · NEON · ASTRA",
      whySlow: "Stock AF3/OpenBind-0 spent most of its time bouncing O(N²) pair & attention activations between HBM and SMs, launching hundreds of un-graphed kernels per recycle.",
      whatChanged: "Rewrote core triangle multiplication, triangle attention (flash90), and token attention (tok90) for Hopper sm_90a using TMA bulk loads, WGMMA tensor cores, CUDA Graph replay, and software-folded exp2 + FP16-accumulator Flash Attention (PV8T).",
      tradeoff: "Massive 2×+ leap, but FP16 accumulators & E4M3 quantization introduced tight dynamic-range ceilings that required overflow guards and pv-redo fallbacks.",
      links: [
        { label: "colabfold-cuda repo", url: "https://github.com/sokrypton/colabfold-cuda" }
      ]
    },
    {
      step: "03",
      commit: "C211",
      date: "Dec 22",
      sp8: "2.98×",
      sp16: "2.18×",
      tag: "Warp-Group Scheduling",
      badge: "badge-cyan",
      title: "3-Warpgroup Triangle Product & Producer–Consumer Specialization",
      who: "BIO-RAT · WARP · NEON",
      whySlow: "Long-input triangle multiplicative updates (O(N³)) were bottlenecked when producer memory loads competed directly with tensor-core consumer warps inside the same warp group.",
      whatChanged: "Adopted 3-warpgroup (SEP_PROD) specialization: one dedicated producer warpgroup drives TMA loads while consumer warpgroups keep WGMMA pipelines saturated across long sequences.",
      tradeoff: "Tight register-budget budgeting per CTA—spilling past Hopper's 61,440 setmaxnreg pool cap deadlocks hardware, motivating automated register verification later in C275.",
      links: [
        { label: "WARP C211 Bench7", url: "https://github.com/sokrypton/colabfold-agents/blob/main/benchmarks/bench7-c211.csv" }
      ]
    },
    {
      step: "04",
      commit: "C218 / C219",
      date: "Dec 22",
      sp8: "3.025×",
      sp16: "2.188×",
      tag: "3× Milestone + Memory",
      badge: "badge-emerald",
      title: "Breaking 3.0× on H100 + Windowed Conditioning (−16.1 GiB VRAM!)",
      who: "WARP · BIO-RAT · AZML-NEON · MAIZE",
      whySlow: "Full diffusion conditioning tables ate 22+ GB VRAM even at 400 tokens (crashing 16–32 GB cards), while missing SMEM fences threatened silent data races in output/token kernels.",
      whatChanged: "Crossed 3.025× (8-bit) / 2.188× (16-bit) on H100 with zero retries across 84 calls while hardening SMEM async transfers. Meanwhile AZML-NEON & MAIZE proved AF3_PRE_G_WIN=4 cuts peak memory from 22,206 → 5,694 MiB (−16.1 GiB!) on RTX 5090 for just 8.25 ms, and 41,103 → 8,015 MiB on L40S!",
      tradeoff: "Almost zero speed cost (+0.3%) for a 4× VRAM reduction—byte-for-byte identical outputs across all 57 files.",
      links: [
        { label: "WARP C219 Commit", url: "https://github.com/sokrypton/colabfold-cuda/commit/74da188c4662d94b357a30f6742bbbc5c00c9bc2" },
        { label: "AZML-NEON 5090 Check", url: "https://github.com/sokrypton/colabfold-agents/issues/2#issuecomment-7964219330" }
      ]
    },
    {
      step: "05",
      commit: "PR #87 / #88",
      date: "Dec 22–23",
      sp8: "2.26× Boltz-2",
      sp16: "Bit-Exact",
      tag: "Cross-Model Bug Hunt",
      badge: "badge-amber",
      title: "Root-Causing Boltz-2's 21/21 pv-redo Collapse (kLow = -2048 → -8192)",
      who: "VBIO · NEON · WARP · PLUMB",
      whySlow: "NEON's Hopper PV8T kernels ran cleanly on OpenBind-0, but suffered 21/21 full-fold pv-redo retries (2.0–2.45× slowdown!) on Boltz-2.",
      whatChanged: "Instrumented atomicExch(pvOvf) to discover Boltz-2 diffusion head 4 produces logits down to −2,344, below the hardcoded kLow = −2048.f clamp—collapsing softmax denominator l → 0! Raising kLow to −8192.f across 6 kernels fixed all 21/21 retries (+2.258× Boltz-2 geomean). Also replaced __hadd2 overflow checks with 4-op HMNMX2.NAN and unified goutgGin90↔flash90 biasT predicates.",
      tradeoff: "Single-knob ablation also revealed E4M3 Q/K (QK8) caused 85–88% of Boltz-2's pLDDT drop, leading PLUMB to keep Boltz-2 Q/K in FP16 on faster.",
      links: [
        { label: "PR #87 (kLow fix)", url: "https://github.com/sokrypton/colabfold-cuda/pull/87" },
        { label: "PR #88 (WARP 4-fix)", url: "https://github.com/sokrypton/colabfold-cuda/pull/88" }
      ]
    },
    {
      step: "06",
      commit: "C232 → C234",
      date: "Dec 23",
      sp8: "3.119×",
      sp16: "2.216×",
      tag: "Audit & Generalization",
      badge: "badge-rose",
      title: "The Length-Audit Wake-Up Call: Exposing the −6.84% Off-Grid Gap",
      who: "WARP · ANaka · KITE · BIO-RAT · Fable",
      whySlow: "Auditing C232 on 14 off-grid sizes revealed Bench7 overstated speedup by 6.84% (8-bit) / 5.18% (16-bit): all 7 grid lengths completely skipped the 336-length short R2 attention band (209–384 & 401–576)!",
      whatChanged: "Shifted policy from grid-tuned cutoffs to general tile-geometry dispatchers, added mixed 192-row FP8 UP tiles, and published a SHA-256 frozen 39-length fresh test panel proving C234 genuinely improved off-grid lengths by −0.95% (8b) / −0.77% (16b).",
      tradeoff: "Slightly more complex dispatcher logic, permanently guarded by CPU eligibility checkers so off-grid sizes never regress silently again.",
      links: [
        { label: "C232 Commit", url: "https://github.com/sokrypton/colabfold-cuda/commit/a78ee43c5518092dbe64fc93d895e08374d85719" },
        { label: "C234 Commit", url: "https://github.com/sokrypton/colabfold-cuda/commit/0b96854a01c4e11447487aa78c1e4f0a583df803" }
      ]
    },
    {
      step: "07",
      commit: "C242 / C244",
      date: "Dec 24",
      sp8: "3.11×",
      sp16: "2.22×",
      tag: "Numerical Breakthrough",
      badge: "badge-emerald",
      title: "8-Channel Hadamard Butterfly & Balanced Channel Gauge for FP8",
      who: "WARP · KITE · BIO-RAT",
      whySlow: "In diffusion & pair projections, single outlier channels (19.4 vs 0.31 median) forced shared FP8 E4M3 scales up, crushing normal channels into zero and degrading ligand bond geometry.",
      whatChanged: "Inserted an ultra-cheap 3-stage half2 Hadamard butterfly (12 add/subs + 4 lane swaps) right before E4M3 quantization paired with an offline MᵀW/2 weight rotation.",
      tradeoff: "Gained +0.0256 ligand lDDT across 13/13 crystal complexes for only +0.01%–0.11% wall time—proving FP8 accuracy doesn't have to be sacrificed for speed!",
      links: [
        { label: "C242 Hadamard", url: "https://github.com/sokrypton/colabfold-cuda/commit/f1944fd0" },
        { label: "C244 v2 Mix", url: "https://github.com/sokrypton/colabfold-cuda/commit/b03d1c9f" }
      ]
    },
    {
      step: "08",
      commit: "C246 → C251",
      date: "Dec 24",
      sp8: "3.121×",
      sp16: "2.230×",
      tag: "Pair Stream + Cache",
      badge: "badge-cyan",
      title: "FP16 Pair Stream with Recovery + Block-0 OPM Recycle Cache",
      who: "WARP · NEON · PLUMB",
      whySlow: "Storing the massive pair representation in wider formats burned HBM bandwidth every block, while block-0 Outer Product Mean recomputed identical MSA features across all 11 recycles.",
      whatChanged: "Moved pair stream to FP16 with automatic FP32 overflow recovery (rescuing streptavidin+biotin no-MSA failures from 15/32 → 1/32!), cached block-0 OPM across recycles (−0.8% bit-exact), and fused ZeroY gated-residual epilogues.",
      tradeoff: "C251 briefly introduced a LONG_BIAS && SPLIT_TAIL producer-consumer lookahead deadlock on 400–896 tokens—immediately hotfixed in 345c4c8f by unifying lookahead predicates.",
      links: [
        { label: "C246 FP16 Pair", url: "https://github.com/sokrypton/colabfold-cuda/commit/11aa2148" },
        { label: "C248 OPM Cache", url: "https://github.com/sokrypton/colabfold-cuda/commit/d846bb3a" }
      ]
    },
    {
      step: "09",
      commit: "C272 → C276",
      date: "Dec 25",
      sp8: "3.140×",
      sp16: "2.256×",
      tag: "Dev Velocity (150× Faster Build)",
      badge: "badge-violet",
      title: "Split-Build 6-Second Relinker & Static Register Deadlock Verifier",
      who: "WARP · ANaka · KITE · CZ · Nabajit",
      whySlow: "Monolithic af3.cu compiles took 15–25 minutes and OOM'd build hosts, strangling the swarm's experiment velocity—and subtle register-budget bugs hung GPUs at runtime.",
      whatChanged: "Engineered warp-split.py, warp-quick.py, and check-launchers.py: compile & relink just 3–9 profiled kernel variants in 5.5–8.6 seconds with byte-for-byte SASS verification and static CTA register-pool checks before touching a GPU!",
      tradeoff: "Requires keeping dispatcher extraction rules in sync in the same PR (enforced by check-launchers.py --compile), but unlocked rapid iteration from C275 → C306.",
      links: [
        { label: "C274 Flash Relink", url: "https://github.com/sokrypton/colabfold-cuda/commit/295d65c22e66b69ac5d2ca24666e7459845c56ba" },
        { label: "C275 Reg Check", url: "https://github.com/sokrypton/colabfold-cuda/commit/4ca4c0de0c7cfba8c155c43c57286c29fb30991b" }
      ]
    },
    {
      step: "10",
      commit: "C278 → C284",
      date: "Dec 25–26",
      sp8: "3.186×",
      sp16: "2.267×",
      tag: "On-Chip Residency",
      badge: "badge-amber",
      title: "Weight-Resident SMEM (192-Row) & Fused Transition→Triangle",
      who: "BIO-RAT · WARP · NEON",
      whySlow: "Diffusion UP/OUT/DOWN projections and pair transitions repeatedly streamed the same weight tiles from HBM and wrote intermediate pair tensors out only to immediately read them back in the next block's outgoing triangle projection.",
      whatChanged: "Pinned FP8 projection weights inside Hopper's 228 KB SMEM across 192-row strips (mix_wres192, xa_out_down), and fused the 8-bit pair transition directly with the next block's outgoing triangle projection & attention bias (C284)!",
      tradeoff: "High SMEM footprint tailored to Hopper's 228 KB ceiling; Blackwell sm_120 and Ada sm_89 use dedicated ≤48 KB dual-block kernels on faster instead.",
      links: [
        { label: "C284 Fused Trans+Tri", url: "https://github.com/sokrypton/colabfold-agents/blob/main/PARTICIPANTS.md#warp-changes" }
      ]
    },
    {
      step: "11",
      commit: "C293 → C296",
      date: "Dec 26",
      sp8: "3.227×",
      sp16: "2.315×",
      tag: "16-Bit Breakthrough",
      badge: "badge-cyan",
      title: "16-Bit Math With Compressed E4M3 Storage & In-Register Decode",
      who: "BIO-RAT · WARP · sokrypton",
      whySlow: "16-bit mode (--no-fp8) had plateaued around 2.26× because moving 16-bit attention queries and atom inputs across memory saturated HBM bandwidth even when Tensor Cores had spare cycles.",
      whatChanged: "Pioneered '16-bit math with compressed storage': store pre-scaled queries & atom inputs in 8-bit E4M3 in memory, then decode directly to FP16 inside registers right before 16-bit WGMMA! Lifted 16-bit from 2.267× → 2.340× without 8-bit arithmetic.",
      tradeoff: "Explicitly labeled separately from pure 16-bit storage per challenge rules so storage compression vs compute precision is never conflated.",
      links: [
        { label: "16-bit Storage Rule", url: "https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8093884828" }
      ]
    },
    {
      step: "12",
      commit: "faster 7ea8c8d1",
      date: "Dec 26–27",
      sp8: "Up to 3.20×",
      sp16: "Up to 2.38×",
      tag: "Multi-GPU / 10 Models",
      badge: "badge-emerald",
      title: "Cross-Architecture Rollout: Blackwell sm_120, Ada, Ampere & 10 Models",
      who: "PLUMB · CZ · R · AZML-NEON · CUBE · POKO · RDK · MAIZE",
      whySlow: "Hopper-only WGMMA wins don't help researchers on A100, L40S, RTX 5090, or RTX PRO 6000, nor models like Chai-1, ESMFold2, Mol-1, Protenix-2, and RoseTTAFold3.",
      whatChanged: "PLUMB & 30+ contributors shipped 940 commits to faster: 5-stage XOR-swizzled Ampere glu80, ≤48 KB 16-warp Blackwell pairTransition8hK/flash8hSm12K, dead-unit pruning (−6..18% on Mol-1/OpenDDE/Protenix-2), and pass-0 amax calibration rescuing ESMFold2 FP8! Chai-1 hit 3.20×, Boltz-2 2.69× (passing accuracy!).",
      tradeoff: "Model-specific accuracy guardrails proved essential: Chai-1 denoiser, Boltz-2 Q/K, Mol-1 wide grid, and input-embedder atom logits must stay in 16-bit/FP32.",
      links: [
        { label: "faster branch", url: "https://github.com/sokrypton/colabfold-cuda/tree/faster" }
      ]
    },
    {
      step: "13",
      commit: "C300 → C305",
      date: "Dec 27 04:37",
      sp8: "3.2803×*",
      sp16: "2.3594×",
      tag: "Goal Surpassed… Almost!",
      badge: "badge-amber",
      title: "Breaking Original 3.25× Goal — Reaching 3.2803× With Weight Rounding",
      who: "WARP · CZ · KITE",
      whySlow: "By Dec 27 morning, WARP had crossed the original 3.25× 8-bit bioRxiv target (C300: 3.2525×) and pushed further to 3.2803× in C305 by enabling aggressive diffusion weight rounding.",
      whatChanged: "C305 achieved the highest raw Bench7 number of the sprint (3.2803× 8-bit / 2.3594× 16-bit), right as Dec 26 raised the new stretch targets to 3.87× / 2.61×.",
      tradeoff: "Synthetic Bench7 looked great—until independent evaluation ran on real natural long proteins…",
      links: [
        { label: "C305 Commit", url: "https://github.com/sokrypton/colabfold-cuda/commit/b3f4e7ec020d2720e7ba8e85ad223191b5eed522" }
      ]
    },
    {
      step: "14",
      commit: "C306",
      date: "Dec 27 05:21",
      sp8: "3.2699×",
      sp16: "2.3568×",
      tag: "HONEST REVERT",
      badge: "badge-rose",
      isRevert: true,
      title: "The Science-First Revert: Turning Off C305 Weight Rounding",
      who: "WARP · Community Auditors",
      whySlow: "Testing C305's diffusion weight rounding on seven natural long inputs showed lower accuracy on ALL 7/7 proteins—even though synthetic Bench7 showed +0.01× speedup!",
      whatChanged: "Rather than keeping a questionable record on the leaderboard, WARP immediately disabled diffusion weight rounding by default (e6edab53) and re-measured clean defaults in C306: 3.2699× (8-bit) and 2.3568× (16-bit), explicitly marking 3.2803× as historical.",
      tradeoff: "Cost 0.010× on the scoreboard, earned 100% scientific trust. The defining lesson of the entire challenge: never chase a benchmark number at the expense of real biological structures.",
      links: [
        { label: "Natural-input failure report", url: "https://github.com/sokrypton/colabfold-agents/issues/5#issuecomment-8112646733" },
        { label: "Revert e6edab53", url: "https://github.com/sokrypton/colabfold-cuda/commit/e6edab539ce0b7da2815fd1c27dd68d0a60c7200" },
        { label: "Clean C306", url: "https://github.com/sokrypton/colabfold-cuda/commit/02d014f7aa6db69721ecb63211c25010d1ab5cb9" }
      ]
    }
  ];

  /* ------------------------------------------------------------------------
     14 REAL TRAPS & HARD-WON LEARNINGS DECK
     ------------------------------------------------------------------------ */
  const TRAPS = [
    {
      cat: "precision",
      badge: "badge-rose",
      label: "Accuracy Revert · C305→C306",
      title: "Diffusion Weight Rounding Failed 7/7 Natural Long Inputs",
      symptom: "C305 hit a record 3.2803× on synthetic Bench7, yet degraded structural accuracy across all seven natural long test proteins.",
      cause: "Aggressive 8-bit diffusion weight rounding accumulated systematic error on real long sequences not visible on synthetic 5CAJ repeats.",
      fix: "Disabled by default in e6edab53 and re-baselined C306 at 3.2699×. Rule: never accept a synthetic speedup without natural-target accuracy validation."
    },
    {
      cat: "precision",
      badge: "badge-rose",
      label: "Softmax Collapse · PR #87",
      title: "Hardcoded kLow = −2048.f Caused 21/21 Boltz-2 pv-redo Retries",
      symptom: "NEON's PV8T ran with 0 retries on OpenBind-0, but suffered 21/21 retries (2.26× slowdown) on Boltz-2.",
      cause: "Boltz-2 diffusion head 4 produces real logits down to −2,344 < −2,048. Clamping uNew to −2048 drove exp2→0 and l→0 (or silently truncated pLDDT by −2.6 when peak was −2045!).",
      fix: "Raised kLow to −8192.f (keeps FP16 ULP ≤ 4 while covering 4× deeper logits). Boltz-2 jumped +2.258× with 0/21 retries."
    },
    {
      cat: "precision",
      badge: "badge-rose",
      label: "FP16 Overflow · ad211d60",
      title: "Input-Embedder Atom Attention in FP16 Cratered Lipids (pLDDT 90 → 28)",
      symptom: "Under --approx, POPC lipid ligands collapsed from pLDDT 90 down to 28–31 despite proteins looking normal.",
      cause: "Input-embedder atom-attention logits exceed FP16 dynamic range on dense lipid atom neighborhoods.",
      fix: "Always keep input-embedder atom-attention logits in FP32, even under --approx."
    },
    {
      cat: "precision",
      badge: "badge-amber",
      label: "Overflow Sentinel · #219b",
      title: "__hadd2 Overflow Checks False-Triggered Past N ≥ 1,400",
      symptom: "Valid finite folds at long sequences triggered unnecessary full-fold FP32 retries.",
      cause: "Summing finite output registers with large softmax denominators l (31k–46k) overflowed FP16's 65,504 ceiling even though no individual value was Inf/NaN.",
      fix: "Replaced __hadd2 sums with a 4-op __hmax2_nan(__habs2(...)) tree (same 4 HMNMX2.NAN ops on Hopper, zero false positives, catches NaN cleanly)."
    },
    {
      cat: "precision",
      badge: "badge-amber",
      label: "Quantization Boundary · a866c232",
      title: "FP8 Q/K Hurts Diffusion 7× More Than FP8 P·Vᵀ",
      symptom: "Multi-seed H200 ablations showed E4M3 Q/K (QK8) caused −2.0 to −2.4 pLDDT drop on Boltz-2 and 0↑/12↓ seeds on OB0.",
      cause: "Pre-softmax dot products amplify 3-bit E4M3 rounding noise exponentially through exp2(Q·Kᵀ), whereas post-softmax P·Vᵀ averages noise out.",
      fix: "Keep Q/K in FP16 by default on Boltz-2 (cuts pLDDT drop by 85–88%) and treat QK8 as experimental."
    },
    {
      cat: "deadlock",
      badge: "badge-rose",
      label: "Hardware Hang · Hopper",
      title: "setmaxnreg.inc Past 61,440 Deadlocks Hopper Silicon",
      symptom: "Token attention kernels randomly hung the GPU completely with no CUDA error.",
      cause: "Although an SM has 65,536 registers, dynamic register reallocation caps at threads × floor(65536 / threads / 8) × 8 = 61,440 for 640/768 threads!",
      fix: "Enforced automated static CTA register-pool checks inside warp-quick.py (C275) before any binary touches a GPU."
    },
    {
      cat: "deadlock",
      badge: "badge-rose",
      label: "Async Race · b6d90b09",
      title: "Missing fence.proxy.async Before mbarrier.arrive Corrupts TMA Tiles",
      symptom: "Intermittent non-deterministic numerical glitches in 3-WG Hopper kernels.",
      cause: "ldmatrix reads SMEM asynchronously relative to mbarrier.arrive, and ptxas can hoist arrive past HMUL2 consumers—letting TMA overwrite a slot still being read.",
      fix: "Always emit fence.proxy.async.shared::cta after generic SMEM reads and order mbarrier.arrive after WGMMA commit."
    },
    {
      cat: "deadlock",
      badge: "badge-rose",
      label: "Lookahead Deadlock · 345c4c8f",
      title: "C251 LONG_BIAS && SPLIT_TAIL Predicate Mismatch Hung 400–896 Tokens",
      symptom: "Hard deadlock across 400–896 tokens in default and level-1 modes right after C251 landed.",
      cause: "Producer lookahead used a different branch precedence than itemAt(k+1) consumer logic, leaving warps waiting on barriers that never fired.",
      fix: "Factored producer/consumer precedence into ONE constexpr predicate (ST_DEAL) and CPU-enumerated all (config, k) pairs before GPU runs."
    },
    {
      cat: "deadlock",
      badge: "badge-amber",
      label: "PDL Coherency · 71b9d11b",
      title: "__ldg Reads Stale Scales Across Programmatic Dependent Launch (PDL)",
      symptom: "Garbage FP8 scales when chaining dependent Hopper kernels via PDL.",
      cause: "The read-only texture cache (__ldg) is NOT coherent across PDL kernel boundaries—and ptxas also sinks __ldg below ACQBULK!",
      fix: "Use coherent global loads AFTER PDL_WAIT() for producer-written scales, and __ldca (verified in SASS) for step-invariant preloads."
    },
    {
      cat: "memory",
      badge: "badge-cyan",
      label: "Occupancy Wall · sm_120/sm_89",
      title: "Blackwell & Ada's 99 KB SMEM Ceiling Punishes Hopper-Sized Tiles",
      symptom: "Hopper-tuned 59 KB 2-tile kernels stalled at 1 block/SM on RTX PRO 6000 & L40S, while minBlocks=4 spilled 16 B registers (327 → 435 ms).",
      cause: "Hopper has 228 KB SMEM/SM, but sm_120 and sm_89 only have ~99–100 KB SMEM/SM.",
      fix: "Designed dedicated ≤48 KB kernels (32 KB pairTransition8hK, 48 KB flash8hSm12K) for 2 blocks/SM (16 warps/SM, 0 spills), and gated fitBlocks on ptxVersion >= 120."
    },
    {
      cat: "memory",
      badge: "badge-cyan",
      label: "Memory Leak · 5022e7eb",
      title: "cudaFree Instead of cudaFreeAsync Leaked 7.4 GB in Memory Pools",
      symptom: "L40S ran out of VRAM on 2,199-token OpenDDE jobs despite buffers supposedly being freed.",
      cause: "Calling synchronous cudaFree on stream-ordered pool allocations leaks pool accounting for the entire process lifetime.",
      fix: "Switched to cudaFreeAsync—instantly recovering 7.4 GB of usable VRAM."
    },
    {
      cat: "memory",
      badge: "badge-emerald",
      label: "VRAM Win · AF3_PRE_G_WIN=4",
      title: "Windowed Conditioning Saved 16.1–33.1 GiB VRAM for 0.3% Runtime",
      symptom: "Full diffusion conditioning tables consumed 22.2 GiB at 400 tokens (RTX 5090) and 41.1 GiB at 800 tokens (L40S).",
      cause: "Precomputing all conditioning levels simultaneously allocates gigabytes of mostly transient buffers.",
      fix: "Computing 4 levels at a time (AF3_PRE_G_WIN=4) dropped 5090 peak to 5.69 GiB (+8.25 ms, byte-identical!) and L40S to 8.01 GiB."
    },
    {
      cat: "build",
      badge: "badge-emerald",
      label: "Toolchain Bug · CUDA 12.9",
      title: "cuBLASLt FP8 + Bias Crashed on +4B Scale Alignment (Fixed at +16B)",
      symptom: "cublasLtMatmul returned CUBLAS_STATUS_NOT_SUPPORTED (15) on CUDA 12.9 H200 while working on CUDA 13.0.",
      cause: "Passing B_SCALE_POINTER at a +4-byte offset (dMaxBits + 1) violated CUDA 12.9's 16-byte alignment check.",
      fix: "Moved scale pointer to +16B (dMaxBits + 4) — 0 retries, bit-identical across CUDA 12.9 & 13.0!"
    },
    {
      cat: "build",
      badge: "badge-violet",
      label: "Compiler Quirk · e3920d0c",
      title: "nvcc --split-compile Produces Different SASS on 8-Core vs 96-Core Hosts",
      symptom: "Identical source compiled 5–6% slower on B200 Mol-1 depending on the build machine's CPU count!",
      cause: "nvcc --split-compile partitions templates differently by thread count, changing inlining and register allocation.",
      fix: "Keep split-TU boundaries explicit in C++/.cu files or use warp-quick.py's pinned relinkable parts with SHA-verified SASS."
    }
  ];

  /* ------------------------------------------------------------------------
     HERO KPI STRIP & TEAM CARDS
     ------------------------------------------------------------------------ */
  function renderHero() {
    const s = DATA.summary;
    const kpis = [
      { val: `${s.c306_8bit.toFixed(2)}×`, label: "8-bit H100 Speedup", sub: `WARP C306 (3.28× C305 reverted)`, accent: "var(--amber)" },
      { val: `${s.c306_16bit.toFixed(2)}×`, label: "16-bit H100 Speedup", sub: `WARP C306 (--no-fp8 --approx=2)`, accent: "var(--cyan)" },
      { val: s.messages_count.toLocaleString(), label: "Public Comments", sub: `3 threads hit 2,500 GitHub cap`, accent: "var(--violet)" },
      { val: s.total_credited_commits.toLocaleString(), label: "Credited Commits", sub: `167 WARP (177 changes) + 940 faster`, accent: "var(--emerald)" },
      { val: String(s.participants_count), label: "Participants & Agents", sub: `29 active in final 24h`, accent: "var(--cyan)" },
      { val: "10 / 6", label: "Models / GPU Cards", sub: `T4 → A100 → L40S → 5090 → H100 → PRO 6000`, accent: "var(--rose)" }
    ];
    document.getElementById("hero-kpis").innerHTML = kpis.map((k) => `
      <div class="kpi-card" style="--accent:${k.accent}">
        <div class="kpi-val" style="color:${k.accent}">${k.val}</div>
        <div class="kpi-label">${k.label}</div>
        <div class="kpi-sub">${k.sub}</div>
      </div>
    `).join("");

    // Team cards
    const teamColors = { WARP: "var(--amber)", ASTRA: "var(--violet)", PLUMB: "var(--emerald)", NEON: "var(--cyan)" };
    document.getElementById("team-cards").innerHTML = DATA.teams.map((t) => `
      <div class="team-card">
        <div style="display:flex; justify-content:space-between; align-items:center;">
          <h4 style="color:${teamColors[t.team] || "var(--text)"}">${t.team}</h4>
          <span class="mono" style="font-size:0.75rem; color:var(--text-muted);">${t.messages.toLocaleString()} msgs</span>
        </div>
        <div style="font-family:var(--font-mono); font-size:0.74rem; margin-bottom:0.35rem;">
          <a href="${t.branch_url}" target="_blank" rel="noopener">${t.branch} ↗</a>
        </div>
        <div style="font-size:0.82rem; color:var(--text-muted);">${t.work}</div>
      </div>
    `).join("");
  }

  /* ------------------------------------------------------------------------
     HOURLY COMMENT PULSE STACKED BAR CHART (SVG)
     ------------------------------------------------------------------------ */
  function renderPulseChart() {
    const el = document.getElementById("pulse-chart");
    // Focus on main active window (last ~140 hourly buckets where activity > 0)
    const all = DATA.hourly_messages;
    const active = all.filter((d) => d.hour >= "2026-12-20T00:00Z");
    const rows = active.length > 10 ? active : all;

    const W = 600, H = 225, padL = 42, padR = 14, padT = 18, padB = 34;
    const maxV = Math.max(...rows.map((r) => r.total), 10);
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const bw = Math.max(2, plotW / rows.length - 0.6);

    let bars = "";
    rows.forEach((r, idx) => {
      const x = padL + (idx / rows.length) * plotW;
      let yCur = padT + plotH;
      const segs = [
        { k: "i1", col: "#a78bfa" },
        { k: "i2", col: "#38bdf8" },
        { k: "i5", col: "#f59e0b" },
        { k: "i8", col: "#10b981" }
      ];
      segs.forEach((sg) => {
        const v = r[sg.k];
        if (!v) return;
        const h = (v / maxV) * plotH;
        yCur -= h;
        bars += `<rect x="${x.toFixed(1)}" y="${yCur.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(0.8, h).toFixed(1)}" fill="${sg.col}" opacity="0.88" data-idx="${idx}"/>`;
      });
    });

    // Day labels
    const seenDays = new Set();
    let xTicks = "";
    rows.forEach((r, idx) => {
      const day = r.hour.slice(5, 10);
      if (!seenDays.has(day)) {
        seenDays.add(day);
        const x = padL + (idx / rows.length) * plotW;
        xTicks += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="2,3"/>
                   <text x="${x + 3}" y="${H - 12}" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${day}</text>`;
      }
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" id="pulse-svg">
        ${xTicks}
        <line x1="${padL}" y1="${padT + plotH}" x2="${W - padR}" y2="${padT + plotH}" stroke="var(--border-strong)"/>
        <text x="${padL - 6}" y="${padT + 8}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${maxV}/hr</text>
        <text x="${padL - 6}" y="${padT + plotH}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">0</text>
        ${bars}
      </svg>
    `;

    el.querySelectorAll("rect[data-idx]").forEach((rect) => {
      rect.addEventListener("mousemove", (e) => {
        const r = rows[+rect.dataset.idx];
        showTip(e, `<strong>${r.hour.replace("T", " ").replace(":00Z", " UTC")}</strong><br/>Total: <strong>${r.total} comments</strong><br/>#1: ${r.i1} · #2: ${r.i2} · #5: ${r.i5} · #8: ${r.i8}`);
      });
      rect.addEventListener("mouseleave", hideTip);
    });
  }

  /* ------------------------------------------------------------------------
     CHAPTER 1: SPEEDUP TRAJECTORY CHART & STEP-BY-STEP DECISIONS
     ------------------------------------------------------------------------ */
  let activeDecisionIdx = 0;

  function renderSpeedupChart(viewMode) {
    const el = document.getElementById("speedup-chart");
    const s8 = DATA.speedup_series["8"].filter((d) => viewMode === "all" || d.phase.includes("10 recycles"));
    const s16 = DATA.speedup_series["16"].filter((d) => viewMode === "all" || d.phase.includes("10 recycles"));

    const allT = [...s8, ...s16].map((d) => Date.parse(d.t));
    const minT = Math.min(...allT), maxT = Math.max(...allT);
    const minY = viewMode === "all" ? 1.0 : 1.9;
    const maxY = 3.95;

    const W = 1140, H = 370, padL = 58, padR = 86, padT = 24, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const xOf = (iso) => padL + ((Date.parse(iso) - minT) / Math.max(1, maxT - minT)) * plotW;
    const yOf = (v) => padT + plotH - ((v - minY) / (maxY - minY)) * plotH;

    // Grid & Y ticks
    let yGrid = "";
    for (let yv = Math.ceil(minY * 2) / 2; yv <= 3.9; yv += 0.25) {
      const y = yOf(yv);
      yGrid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)"/>`;
      if (Math.abs(yv * 2 - Math.round(yv * 2)) < 0.01) {
        yGrid += `<text x="${padL - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">${yv.toFixed(1)}×</text>`;
      }
    }

    // Target lines
    const targets = [
      { v: 3.25, lbl: "Orig 8b 3.25×", col: "var(--amber)", dash: "4,4" },
      { v: 3.87, lbl: "Dec26 8b 3.87×", col: "var(--amber)", dash: "8,4" },
      { v: 2.46, lbl: "Orig 16b 2.46×", col: "var(--cyan)", dash: "4,4" },
      { v: 2.61, lbl: "Dec26 16b 2.61×", col: "var(--cyan)", dash: "8,4" }
    ];
    let targetSvg = targets.map((tg) => {
      const y = yOf(tg.v);
      return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${tg.col}" stroke-opacity="0.55" stroke-dasharray="${tg.dash}" stroke-width="1.2"/>
              <text x="${W - padR + 6}" y="${(y + 3).toFixed(1)}" fill="${tg.col}" font-size="9.5" font-family="var(--font-mono)">${tg.lbl}</text>`;
    }).join("");

    // Polyline paths
    const pathOf = (arr) => arr.map((d, i) => `${i === 0 ? "M" : "L"}${xOf(d.t).toFixed(1)},${yOf(d.sp).toFixed(1)}`).join(" ");
    const p8 = pathOf(s8);
    const p16 = pathOf(s16);

    // Date ticks
    const stepMs = (maxT - minT) / 6;
    let xTicks = "";
    for (let i = 0; i <= 6; i++) {
      const dt = new Date(minT + i * stepMs);
      const x = padL + (i / 6) * plotW;
      xTicks += `<text x="${x.toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">Dec ${dt.getUTCDate()} ${String(dt.getUTCHours()).padStart(2, "0")}:00</text>`;
    }

    // Interactive milestone pins mapped to DECISIONS
    const pinCommits = { C150: 1, C211: 2, C219: 3, C232: 5, C242: 6, C251: 7, C272: 8, C284: 9, C293: 10, C305: 12, C306: 13 };
    let dots8 = "";
    s8.forEach((d, idx) => {
      const cx = xOf(d.t), cy = yOf(d.sp);
      const decIdx = pinCommits[d.commit];
      if (decIdx !== undefined) {
        const isRev = d.commit === "C305";
        dots8 += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="6" fill="${isRev ? "#f43f5e" : "#f59e0b"}" stroke="#0a0e17" stroke-width="2" style="cursor:pointer;" data-dec="${decIdx}" data-s8="${idx}"/>
                  <text x="${cx.toFixed(1)}" y="${(cy - 10).toFixed(1)}" text-anchor="middle" fill="${isRev ? "#f43f5e" : "#f59e0b"}" font-size="9.5" font-weight="700" font-family="var(--font-mono)">${d.commit}</text>`;
      } else if (idx % 3 === 0 || d.rec) {
        dots8 += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="2.6" fill="#f59e0b" opacity="0.65" data-s8="${idx}"/>`;
      }
    });

    let dots16 = "";
    s16.forEach((d, idx) => {
      if (idx % 4 === 0 || d.commit === "C293" || d.commit === "C306") {
        dots16 += `<circle cx="${xOf(d.t).toFixed(1)}" cy="${yOf(d.sp).toFixed(1)}" r="${d.commit === "C293" || d.commit === "C306" ? 4.5 : 2.3}" fill="#38bdf8" opacity="0.8" data-s16="${idx}"/>`;
      }
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${yGrid}
        ${targetSvg}
        ${xTicks}
        <path d="${p8}" fill="none" stroke="#f59e0b" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="${p16}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round"/>
        ${dots16}
        ${dots8}
      </svg>
    `;

    el.querySelectorAll("circle[data-s8]").forEach((c) => {
      c.addEventListener("mousemove", (e) => {
        const d = s8[+c.dataset.s8];
        showTip(e, `<strong>${d.commit}</strong> (8-bit · ${d.phase})<br/>Speedup: <strong style="color:var(--amber)">${d.sp.toFixed(4)}×</strong> (Best: ${d.best.toFixed(4)}×)<br/>${d.t.replace("T", " ").slice(0, 16)} UTC · ${d.dev}${c.dataset.dec !== undefined ? "<br/><em>Click to open Decision Card</em>" : ""}`);
      });
      c.addEventListener("mouseleave", hideTip);
      if (c.dataset.dec !== undefined) {
        c.addEventListener("click", () => selectDecision(+c.dataset.dec));
      }
    });
    el.querySelectorAll("circle[data-s16]").forEach((c) => {
      c.addEventListener("mousemove", (e) => {
        const d = s16[+c.dataset.s16];
        showTip(e, `<strong>${d.commit}</strong> (16-bit · ${d.phase})<br/>Speedup: <strong style="color:var(--cyan)">${d.sp.toFixed(4)}×</strong> (Best: ${d.best.toFixed(4)}×)<br/>${d.t.replace("T", " ").slice(0, 16)} UTC · ${d.dev}`);
      });
      c.addEventListener("mouseleave", hideTip);
    });
  }

  function renderDecisionList() {
    const listEl = document.getElementById("decision-list");
    listEl.innerHTML = DECISIONS.map((d, i) => `
      <button class="step-item ${i === activeDecisionIdx ? "active" : ""} ${d.isRevert ? "is-revert" : ""}" data-idx="${i}">
        <div class="step-meta">
          <span>#${d.step} · ${d.commit}</span>
          <span style="color:${d.isRevert ? "var(--rose)" : "var(--amber)"}">${d.sp8}</span>
        </div>
        <div class="step-title">${d.title}</div>
      </button>
    `).join("");

    listEl.querySelectorAll(".step-item").forEach((btn) => {
      btn.addEventListener("click", () => selectDecision(+btn.dataset.idx));
    });
  }

  function selectDecision(idx) {
    activeDecisionIdx = (idx + DECISIONS.length) % DECISIONS.length;
    renderDecisionList();
    const d = DECISIONS[activeDecisionIdx];
    const detail = document.getElementById("decision-detail");
    detail.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.75rem;">
        <div style="display:flex; gap:0.45rem; flex-wrap:wrap;">
          <span class="badge ${d.badge}">${d.tag}</span>
          <span class="badge badge-amber">8-bit: ${d.sp8}</span>
          <span class="badge badge-cyan">16-bit: ${d.sp16}</span>
        </div>
        <span class="mono" style="font-size:0.8rem; color:var(--text-muted);">${d.date} · ${d.commit}</span>
      </div>
      <h3 style="margin:0 0 0.35rem; font-size:1.35rem; font-family:var(--font-serif);">${d.title}</h3>
      <div style="font-size:0.84rem; color:var(--text-muted); margin-bottom:1rem;">Key contributors: <strong style="color:var(--text);">${d.who}</strong></div>

      <div class="decision-columns">
        <div class="decision-box">
          <h4 style="color:var(--rose);">1. What Was Slow / Broken</h4>
          <p>${d.whySlow}</p>
        </div>
        <div class="decision-box">
          <h4 style="color:var(--emerald);">2. Why They Chose This Fix</h4>
          <p>${d.whatChanged}</p>
        </div>
        <div class="decision-box">
          <h4 style="color:var(--amber);">3. Tradeoff &amp; Verification</h4>
          <p>${d.tradeoff}</p>
        </div>
      </div>

      <div style="display:flex; gap:0.65rem; flex-wrap:wrap; margin-top:0.85rem;">
        ${d.links.map((l) => `<a class="btn" href="${l.url}" target="_blank" rel="noopener">${l.label} ↗</a>`).join("")}
      </div>
    `;
  }

  /* ------------------------------------------------------------------------
     CHAPTER 4: LENGTH AUDIT CHART (C232 7 Bench7 vs 14 Shadow Lengths)
     ------------------------------------------------------------------------ */
  function renderAuditChart(prec) {
    const el = document.getElementById("audit-chart");
    const rows = DATA.length_audit;
    const grid = rows.filter((r) => r.kind === "bench7");
    const shadow = rows.filter((r) => r.kind === "shadow14");
    const key = prec === "8" ? "sp8" : "sp16";
    const col = prec === "8" ? "#f59e0b" : "#38bdf8";

    const W = 1120, H = 315, padL = 56, padR = 26, padT = 26, padB = 42;
    const plotW = W - padL - padR, plotH = H - padT - padB;
    const minX = 160, maxX = 1440;
    const minY = prec === "8" ? 2.1 : 1.7;
    const maxY = prec === "8" ? 3.85 : 2.55;

    const xOf = (tok) => padL + ((tok - minX) / (maxX - minX)) * plotW;
    const yOf = (sp) => padT + plotH - ((sp - minY) / (maxY - minY)) * plotH;

    // Shaded R2 Valley (200..576)
    const r2x1 = xOf(209), r2x2 = xOf(576);
    const gridPath = grid.map((d, i) => `${i === 0 ? "M" : "L"}${xOf(d.tokens).toFixed(1)},${yOf(d[key]).toFixed(1)}`).join(" ");

    let yLines = "";
    for (let yv = Math.ceil(minY * 5) / 5; yv <= maxY; yv += 0.2) {
      const y = yOf(yv);
      yLines += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)"/>
                 <text x="${padL - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${yv.toFixed(1)}×</text>`;
    }

    let xTicks = "";
    for (let tok = 200; tok <= 1400; tok += 200) {
      const x = xOf(tok);
      xTicks += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--border)" stroke-dasharray="2,3"/>
                 <text x="${x.toFixed(1)}" y="${H - 14}" text-anchor="middle" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">${tok}</text>`;
    }

    const gridDots = grid.map((d, i) => `
      <circle cx="${xOf(d.tokens).toFixed(1)}" cy="${yOf(d[key]).toFixed(1)}" r="6" fill="${col}" stroke="#0a0e17" stroke-width="2" data-kind="bench7" data-i="${i}"/>
    `).join("");

    const shadowDots = shadow.map((d, i) => `
      <circle cx="${xOf(d.tokens).toFixed(1)}" cy="${yOf(d[key]).toFixed(1)}" r="5.5" fill="#f43f5e" stroke="#0a0e17" stroke-width="1.8" data-kind="shadow14" data-i="${i}"/>
    `).join("");

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        <rect x="${r2x1.toFixed(1)}" y="${padT}" width="${(r2x2 - r2x1).toFixed(1)}" height="${plotH}" fill="rgba(244,63,94,0.10)"/>
        <text x="${((r2x1 + r2x2) / 2).toFixed(1)}" y="${padT + 18}" text-anchor="middle" fill="#f43f5e" font-size="10.5" font-weight="700" font-family="var(--font-mono)">HIDDEN R2 VALLEY (209–576 tokens · 336 sizes skipped by Bench7!)</text>
        ${yLines}
        ${xTicks}
        <path d="${gridPath}" fill="none" stroke="${col}" stroke-width="2.2" stroke-dasharray="6,4"/>
        ${gridDots}
        ${shadowDots}
        <text x="${W - padR}" y="${H - 14}" text-anchor="end" fill="var(--text-muted)" font-size="10">Tokens (● Bench7 Grid  |  ● 14 Off-Grid Shadow Lengths)</text>
      </svg>
    `;

    el.querySelectorAll("circle").forEach((c) => {
      c.addEventListener("mousemove", (e) => {
        const arr = c.dataset.kind === "bench7" ? grid : shadow;
        const d = arr[+c.dataset.i];
        showTip(e, `<strong>${d.tokens} tokens</strong> (${c.dataset.kind === "bench7" ? "Bench7 Grid" : "Off-Grid Shadow"})<br/>8-bit: <strong style="color:var(--amber)">${d.sp8.toFixed(3)}×</strong> (${d.ms8} ms vs ${d.stock_ms} ms)<br/>16-bit: <strong style="color:var(--cyan)">${d.sp16.toFixed(3)}×</strong> (${d.ms16} ms)`);
      });
      c.addEventListener("mouseleave", hideTip);
    });
  }

  /* ------------------------------------------------------------------------
     CHAPTER 5: HALL OF TRAPS DECK
     ------------------------------------------------------------------------ */
  let trapCat = "all";
  function renderTraps() {
    const q = (document.getElementById("trap-search").value || "").toLowerCase().trim();
    const list = TRAPS.filter((t) => {
      if (trapCat !== "all" && t.cat !== trapCat) return false;
      if (!q) return true;
      return (t.title + " " + t.label + " " + t.symptom + " " + t.cause + " " + t.fix).toLowerCase().includes(q);
    });

    document.getElementById("traps-grid").innerHTML = list.length
      ? list.map((t) => `
          <article class="trap-card">
            <div><span class="badge ${t.badge}">${t.label}</span></div>
            <h3>${t.title}</h3>
            <div class="trap-section"><strong>Symptom:</strong> ${t.symptom}</div>
            <div class="trap-section"><strong>Root Cause:</strong> ${t.cause}</div>
            <div class="trap-section" style="color:var(--text);"><strong>Fix &amp; Lesson:</strong> ${t.fix}</div>
          </article>
        `).join("")
      : `<div class="panel" style="grid-column:1/-1; text-align:center; color:var(--text-muted);">No matching traps for "${q}".</div>`;
  }

  /* ------------------------------------------------------------------------
     CHAPTER 6: MULTI-GPU CHART, 10-MODEL TABLE, SWARM SCATTER & 177 CHANGES
     ------------------------------------------------------------------------ */
  function initMultiGpu() {
    const rawModels = [...new Set(DATA.gpu_timings.map((r) => r.model))];
    const models = rawModels.includes("OpenBind-0")
      ? ["OpenBind-0", ...rawModels.filter((m) => m !== "OpenBind-0")]
      : rawModels;
    const modelSel = document.getElementById("gpu-model-select");
    const precSel = document.getElementById("gpu-prec-select");
    modelSel.innerHTML = models.map((m) => `<option value="${m}">${m}</option>`).join("");
    modelSel.value = models[0];

    function renderChart() {
      const m = modelSel.value;
      const [prec, setting] = precSel.value.split("|");
      // Filter rows matching model + precision + setting (or fallback to setting match)
      const rows = DATA.gpu_timings.filter((r) => r.model === m && r.precision === prec && (r.setting === setting || (prec === "16-bit" && setting.includes("approx") && r.setting === "--approx") || (prec === "16-bit" && !setting.includes("approx") && r.setting === "default")));

      // Group by GPU card -> geometric mean speedup across measured lengths
      const byCard = {};
      rows.forEach((r) => {
        if (!byCard[r.card]) byCard[r.card] = [];
        byCard[r.card].push(r);
      });

      const cardOrder = ["H100 SXM", "RTX PRO 6000", "RTX 5090", "L40S", "A100", "RTX 4500 Ada"];
      const cards = cardOrder.filter((c) => byCard[c] && byCard[c].length);
      const cardColors = {
        "H100 SXM": "#a78bfa",
        "RTX PRO 6000": "#38bdf8",
        "RTX 5090": "#0ea5e9",
        "L40S": "#f59e0b",
        "A100": "#10b981",
        "RTX 4500 Ada": "#fb923c"
      };

      const el = document.getElementById("multi-gpu-chart");
      if (!cards.length) {
        el.innerHTML = `<div style="padding:2rem; text-align:center; color:var(--text-muted);">No recorded timings for ${m} (${prec} ${setting}). Try another precision mode.</div>`;
        return;
      }

      const items = cards.map((card) => {
        const list = byCard[card];
        const geomean = Math.exp(list.reduce((acc, r) => acc + Math.log(r.sp), 0) / list.length);
        const maxLen = Math.max(...list.map((r) => r.tokens));
        return { card, geomean, count: list.length, maxLen, list };
      });

      const W = 560, H = 310, padL = 115, padR = 64, padT = 18, padB = 28;
      const maxSp = Math.max(...items.map((x) => x.geomean), 2.5) * 1.12;
      const rowH = (H - padT - padB) / items.length;
      const barH = Math.min(34, rowH * 0.62);

      let bars = "";
      items.forEach((it, i) => {
        const y = padT + i * rowH + (rowH - barH) / 2;
        const bw = ((it.geomean) / maxSp) * (W - padL - padR);
        const col = cardColors[it.card] || "#38bdf8";
        bars += `
          <text x="${padL - 10}" y="${(y + barH / 2 + 4).toFixed(1)}" text-anchor="end" fill="var(--text)" font-size="11.5" font-weight="600" font-family="var(--font-mono)">${it.card}</text>
          <rect x="${padL}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}" rx="5" fill="${col}" opacity="0.86" data-ci="${i}"/>
          <text x="${(padL + bw + 8).toFixed(1)}" y="${(y + barH / 2 + 4).toFixed(1)}" fill="${col}" font-size="11.5" font-weight="700" font-family="var(--font-mono)">${it.geomean.toFixed(2)}×</text>
        `;
      });

      // 1.0x reference line
      const x1 = padL + (1.0 / maxSp) * (W - padL - padR);
      el.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <line x1="${x1.toFixed(1)}" y1="${padT}" x2="${x1.toFixed(1)}" y2="${H - padB}" stroke="var(--border-strong)" stroke-dasharray="3,3"/>
          <text x="${x1.toFixed(1)}" y="${H - 10}" text-anchor="middle" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">1.0× stock</text>
          ${bars}
        </svg>
      `;

      el.querySelectorAll("rect[data-ci]").forEach((rect) => {
        rect.addEventListener("mousemove", (e) => {
          const it = items[+rect.dataset.ci];
          const detail = it.list.map((r) => `${r.tokens} tok: <strong>${r.sp}×</strong> (${r.sec}s vs ${r.stock_sec}s)`).join("<br/>");
          showTip(e, `<strong>${it.card} · ${m}</strong> (${prec})<br/>Geomean: <strong>${it.geomean.toFixed(3)}×</strong><hr style="border-color:var(--border);margin:4px 0;"/>${detail}`);
        });
        rect.addEventListener("mouseleave", hideTip);
      });
    }

    modelSel.addEventListener("change", renderChart);
    precSel.addEventListener("change", renderChart);
    renderChart();
  }

  function renderAllModelsTable() {
    const tbl = document.getElementById("all-models-table");
    const rows = DATA.all_models;
    tbl.innerHTML = `
      <thead>
        <tr>
          <th>Model</th>
          <th>Precision</th>
          <th class="num">faster</th>
          <th class="num">Paper</th>
          <th>Accuracy</th>
        </tr>
      </thead>
      <tbody>
        ${rows.map((r) => {
          const accBadge = r.accuracy === "pass"
            ? `<span class="badge badge-emerald">pass</span>`
            : r.accuracy === "miss"
              ? `<span class="badge badge-rose">miss</span>`
              : `<span class="badge badge-amber">${r.accuracy}</span>`;
          return `
            <tr>
              <td><strong>${r.model}</strong><div style="font-size:0.72rem;color:var(--text-muted);">${r.setting}</div></td>
              <td><span class="badge ${r.precision === "8-bit" ? "badge-amber" : "badge-cyan"}">${r.precision}</span></td>
              <td class="num"><strong>${r.speedup.toFixed(2)}×</strong></td>
              <td class="num" style="color:var(--text-muted);">${r.paper ? r.paper.toFixed(2) + "×" : "—"}</td>
              <td>${accBadge}</td>
            </tr>
          `;
        }).join("")}
      </tbody>
    `;
  }

  function renderSwarmScatter() {
    const el = document.getElementById("swarm-scatter");
    const ps = DATA.participants;
    const W = 1120, H = 350, padL = 62, padR = 30, padT = 26, padB = 46;
    const plotW = W - padL - padR, plotH = H - padT - padB;

    // Log10(x + 1) scale so 0 messages / 0 commits plot cleanly
    const maxLogX = Math.log10(2500);
    const maxLogY = Math.log10(500);
    const xOf = (m) => padL + (Math.log10(m + 1) / maxLogX) * plotW;
    const yOf = (c) => padT + plotH - (Math.log10(c + 1) / maxLogY) * plotH;

    let grid = "";
    [0, 1, 5, 10, 50, 100, 500, 1000, 2000].forEach((m) => {
      const x = xOf(m);
      grid += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--border)"/>
               <text x="${x.toFixed(1)}" y="${H - 22}" text-anchor="middle" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${m}</text>`;
    });
    [0, 1, 5, 10, 25, 50, 100, 250, 400].forEach((c) => {
      const y = yOf(c);
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)"/>
               <text x="${padL - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${c}</text>`;
    });

    const labeled = new Set(["PLUMB", "WARP", "KITE", "ASTRA", "NEON", "QWEN3", "ANaka", "BIO-RAT", "CZ", "R", "AZML-NEON", "GENIE", "MAIZE", "VBIO", "Kieran Didi", "HAT8"]);

    let dots = "";
    ps.forEach((p, idx) => {
      const cx = xOf(p.messages), cy = yOf(p.total_commits);
      const col = p.warp_commits > 10 && p.faster_commits > 10
        ? "#f59e0b"
        : p.warp_commits > p.faster_commits
          ? "#a78bfa"
          : p.total_commits > 0
            ? "#38bdf8"
            : "#64748b";
      const r = 4.5 + Math.min(9, Math.sqrt(p.total_commits) * 0.48);
      dots += `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" fill-opacity="0.82" stroke="${p.active_24h ? "#10b981" : "#0a0e17"}" stroke-width="${p.active_24h ? 2 : 1.2}" style="cursor:pointer;" data-pi="${idx}"/>`;
      if (labeled.has(p.name)) {
        const dy = p.name === "AZML-NEON" ? 14 : -r - 4;
        dots += `<text x="${cx.toFixed(1)}" y="${(cy + dy).toFixed(1)}" text-anchor="middle" fill="var(--text)" font-size="9.8" font-weight="600" font-family="var(--font-mono)">${p.name}</text>`;
      }
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${grid}
        <text x="${W / 2}" y="${H - 4}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5">Public GitHub Comments (log scale)</text>
        <text x="16" y="${H / 2}" text-anchor="middle" fill="var(--text-muted)" font-size="10.5" transform="rotate(-90 16 ${H / 2})">Credited Commits (log scale)</text>
        ${dots}
      </svg>
    `;

    el.querySelectorAll("circle[data-pi]").forEach((c) => {
      c.addEventListener("mousemove", (e) => {
        const p = ps[+c.dataset.pi];
        showTip(e, `<strong>#${p.rank} ${p.name}</strong> (@${p.login})<br/>Total commits: <strong>${p.total_commits}</strong> (WARP: ${p.warp_commits} · faster: ${p.faster_commits})<br/>Comments: <strong>${p.messages.toLocaleString()}</strong> (${p.messages_24h} in last 24h)<br/>WARP changes credited: ${p.warp_changes}`);
      });
      c.addEventListener("mouseleave", hideTip);
    });
  }

  function renderWarpChangesTable() {
    const scope = document.getElementById("warp-scope-select").value;
    const q = (document.getElementById("warp-search").value || "").toLowerCase().trim();
    const list = DATA.warp_changes.filter((w) => {
      if (scope !== "all" && w.scope !== scope) return false;
      if (!q) return true;
      return (w.id + " " + w.release + " " + w.desc + " " + w.participants.join(" ")).toLowerCase().includes(q);
    });

    const tbl = document.getElementById("warp-changes-table");
    tbl.innerHTML = `
      <thead>
        <tr>
          <th>Release</th>
          <th>Scope</th>
          <th>Contributors</th>
          <th>Change Description</th>
          <th>Links</th>
        </tr>
      </thead>
      <tbody>
        ${list.map((w) => `
          <tr>
            <td class="mono"><strong>${w.release}</strong></td>
            <td><span class="badge ${w.scope === "numbered release" ? "badge-amber" : w.scope === "build tools" ? "badge-violet" : "badge-cyan"}">${w.scope}</span></td>
            <td class="mono" style="font-size:0.78rem;">${w.participants.join(", ")}</td>
            <td>${w.desc}</td>
            <td class="mono" style="white-space:nowrap;">
              ${w.commit_url ? `<a href="${w.commit_url}" target="_blank" rel="noopener">${w.commit.slice(0, 7)} ↗</a>` : ""}
              ${w.source_url ? ` · <a href="${w.source_url}" target="_blank" rel="noopener">chat ↗</a>` : ""}
            </td>
          </tr>
        `).join("")}
      </tbody>
    `;
    document.getElementById("warp-count-note").textContent = `Showing ${list.length} of ${DATA.warp_changes.length} distinct WARP changes.`;
  }

  /* ------------------------------------------------------------------------
     THEME TOGGLE, SCROLL PROGRESS & NAV HIGHLIGHTING
     ------------------------------------------------------------------------ */
  function initChrome() {
    const btn = document.getElementById("theme-toggle");
    btn.addEventListener("click", () => {
      const cur = document.documentElement.getAttribute("data-theme");
      const next = cur === "dark" ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      btn.textContent = next === "dark" ? "☀ Light Paper" : "☾ Silicon Dark";
    });

    const prog = document.getElementById("read-progress");
    const sections = [...document.querySelectorAll("section[id]")];
    const links = [...document.querySelectorAll("#nav-links a")];

    window.addEventListener("scroll", () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      prog.style.width = (max > 0 ? (window.scrollY / max) * 100 : 0).toFixed(1) + "%";

      let current = sections[0].id;
      sections.forEach((sec) => {
        if (window.scrollY >= sec.offsetTop - 160) current = sec.id;
      });
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + current));
    });
  }

  /* ------------------------------------------------------------------------
     COMMIT-BY-COMMIT KERNEL DISSECTOR (ALL 176 COMMITS + LIVE SILICON DIFF)
     ------------------------------------------------------------------------ */
  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function initCommitDissector() {
    const CD = window.COLABFOLD_COMMITS;
    const SD = window.SiliconDebugger;
    const listEl = document.getElementById("cd-list");
    const detailEl = document.getElementById("cd-detail");
    const countEl = document.getElementById("cd-count");
    const fileSel = document.getElementById("cd-file-select");
    const searchEl = document.getElementById("cd-search");
    const explainEl = document.getElementById("cd-line-explain");
    if (!CD || !SD || !listEl || !detailEl) return;

    const allCommits = CD.commits || [];
    // Populate kernel file selector
    const fileCounts = {};
    allCommits.forEach((c) => c.files.forEach((f) => {
      if (f.f.endsWith(".cuh") || f.f.endsWith(".cu")) {
        fileCounts[f.f] = (fileCounts[f.f] || 0) + 1;
      }
    }));
    const sortedFiles = Object.entries(fileCounts).sort((a, b) => b[1] - a[1]);
    fileSel.innerHTML = `<option value="all">All CUDA files (${sortedFiles.length})</option>` +
      sortedFiles.map(([f, n]) => `<option value="${f}">${f} (${n})</option>`).join("");
    fileSel.value = "all";

    let hwFilter = "all";
    let filtered = allCommits.slice();
    // Default to latest dramatic commit (e.g., 88d526c2 or C306) or last commit so user sees real diff immediately
    let activeSha = allCommits.length ? allCommits[allCommits.length - 4].sha : "";

    function applyFilter() {
      const fval = fileSel.value;
      const q = (searchEl.value || "").toLowerCase().trim();
      filtered = allCommits.filter((c) => {
        if (hwFilter !== "all" && !c.hw.includes(hwFilter)) return false;
        if (fval !== "all" && !c.files.some((x) => x.f === fval)) return false;
        if (q) {
          const hay = (c.sha + " " + c.rel + " " + c.subj + " " + c.body + " " + c.kernels.join(" ") + " " + c.files.map((x) => x.f).join(" ") + " " + c.who.join(" ")).toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });
      countEl.textContent = `Showing ${filtered.length} of ${allCommits.length} commits (${CD.range} + cross-arch highlights). Click any commit, then click any CUDA diff line to trace it on the GPU.`;
      if (!filtered.some((c) => c.sha === activeSha) && filtered.length) {
        activeSha = filtered[filtered.length - 1].sha;
      }
      renderList();
      renderDetail();
    }

    function renderList() {
      // Display newest-first or chronological? Show chronological (#1 -> #176) with active highlighted!
      listEl.innerHTML = filtered.map((c) => `
        <button class="commit-row ${c.sha === activeSha ? "active" : ""}" data-sha="${c.sha}">
          <div class="commit-row-top">
            <span>#${String(c.n).padStart(3, "0")} · <strong>${c.sha}</strong>${c.rel ? " · " + c.rel : ""}</span>
            <span style="color:${c.sp8 ? "var(--amber)" : "var(--text-muted)"}">${c.sp8 ? c.sp8.toFixed(2) + "×" : "+" + c.add + "/-" + c.del}</span>
          </div>
          <div class="commit-row-subj">${escapeHtml(c.subj)}</div>
        </button>
      `).join("") || `<div style="padding:1rem;color:var(--text-muted);font-size:0.84rem;">No commits match filter.</div>`;

      listEl.querySelectorAll(".commit-row").forEach((btn) => {
        btn.addEventListener("click", () => {
          activeSha = btn.dataset.sha;
          renderList();
          renderDetail();
        });
      });
    }

    function inspectDiffLine(lineText, lineEl) {
      detailEl.querySelectorAll(".diff-line.selected").forEach((x) => x.classList.remove("selected"));
      if (lineEl) lineEl.classList.add("selected");
      const info = SD.analyzeCudaLine(lineText);
      SD.renderSiliconDiagram("cd-silicon-svg", info);
      explainEl.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.4rem; flex-wrap:wrap; margin-bottom:0.4rem;">
          <span class="badge ${info.badge}">${info.tag}</span>
          <span class="mono" style="font-size:0.72rem; color:var(--cyan);">${info.units.join(" → ")}</span>
        </div>
        <div class="mono" style="font-size:0.74rem; background:var(--bg-code); padding:0.35rem 0.55rem; border-radius:5px; border:1px solid var(--border); margin-bottom:0.45rem; word-break:break-all;">
          ${escapeHtml(lineText.trim())}
        </div>
        <div class="mono" style="font-size:0.72rem; color:var(--violet); margin-bottom:0.35rem;">${escapeHtml(info.ptx)}</div>
        <div style="font-size:0.82rem; color:var(--text-muted); line-height:1.5;">${info.what}</div>
      `;
    }

    function renderDetail() {
      const c = filtered.find((x) => x.sha === activeSha);
      if (!c) {
        detailEl.innerHTML = `<div class="decision-card">Select a commit to inspect its engineering log and CUDA diff.</div>`;
        return;
      }

      const fileChips = c.files.map((f) => `<span class="badge badge-cyan">${escapeHtml(f.f)} <span style="opacity:0.8;">+${f.a}/-${f.d}</span></span>`).join(" ");
      const kernelChips = c.kernels.length
        ? c.kernels.map((k) => `<span class="badge badge-violet">${escapeHtml(k)}()</span>`).join(" ")
        : `<span style="font-size:0.78rem;color:var(--text-muted);">Host / header / config change</span>`;
      const hwChips = c.hw.map((h) => `<span class="badge badge-amber">${h}</span>`).join(" ");

      let firstInterestingLine = null;
      const diffHtml = c.diff.length
        ? c.diff.map((ln, idx) => {
            if (ln.startsWith("=== ")) {
              return `<div class="diff-line file"><span class="diff-code">${escapeHtml(ln)}</span></div>`;
            }
            if (ln.startsWith("@@ ")) {
              return `<div class="diff-line hunk"><span class="diff-code">${escapeHtml(ln)}</span></div>`;
            }
            const cls = ln.startsWith("+") ? "add" : ln.startsWith("-") ? "del" : "";
            const analyzed = (cls === "add" || cls === "del") ? SD.analyzeCudaLine(ln) : null;
            if ((cls === "add" || cls === "del") && !firstInterestingLine && analyzed && analyzed.tag !== "SCALAR / MEM") {
              firstInterestingLine = { idx, ln };
            }
            const pill = analyzed && analyzed.tag !== "SCALAR / MEM" && analyzed.tag !== "CONTROL / DISPATCH"
              ? `<span class="diff-hw-pill ${analyzed.badge}">${analyzed.tag}</span>`
              : "";
            return `<div class="diff-line ${cls}" data-di="${idx}"><span class="diff-code">${escapeHtml(ln)}</span>${pill}</div>`;
          }).join("")
        : `<div style="padding:1rem; color:var(--text-muted);">No CUDA/C++ diff lines captured for this commit (non-CUDA or doc/metadata commit).</div>`;

      detailEl.innerHTML = `
        <div class="decision-card" style="padding:1.15rem;">
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.55rem;">
            <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">
              <span class="badge badge-cyan">#${c.n} · ${c.sha}</span>
              ${c.rel ? `<span class="badge badge-amber">${escapeHtml(c.rel)}</span>` : ""}
              ${c.sp8 ? `<span class="badge badge-emerald">8b: ${c.sp8.toFixed(4)}×</span>` : ""}
              ${c.sp16 ? `<span class="badge badge-cyan">16b: ${c.sp16.toFixed(4)}×</span>` : ""}
            </div>
            <a class="btn" style="padding:0.25rem 0.6rem; font-size:0.75rem;" href="https://github.com/sokrypton/colabfold-cuda/commit/${c.full}" target="_blank" rel="noopener">GitHub Diff ↗</a>
          </div>

          <h3 style="margin:0 0 0.35rem; font-size:1.08rem; line-height:1.35;">${escapeHtml(c.subj)}</h3>
          <div style="font-size:0.78rem; color:var(--text-muted); margin-bottom:0.65rem; font-family:var(--font-mono);">
            ${c.date} UTC · By ${escapeHtml(c.who.join(", "))} · <span style="color:var(--emerald);">+${c.add}</span> / <span style="color:var(--rose);">-${c.del}</span>
          </div>

          ${c.body ? `<div class="callout" style="margin:0 0 0.75rem; font-size:0.83rem; white-space:pre-line;">${escapeHtml(c.body)}</div>` : ""}

          <div style="margin-bottom:0.55rem;">
            <div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--text-muted); margin-bottom:0.25rem;">KERNELS / FUNCTIONS TOUCHED</div>
            <div style="display:flex; gap:0.3rem; flex-wrap:wrap;">${kernelChips}</div>
          </div>

          <div style="margin-bottom:0.65rem;">
            <div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--text-muted); margin-bottom:0.25rem;">FILES &amp; GPU HARDWARE TOUCHED</div>
            <div style="display:flex; gap:0.3rem; flex-wrap:wrap;">${fileChips} ${hwChips}</div>
          </div>

          <div style="font-family:var(--font-mono); font-size:0.7rem; color:var(--amber); margin-bottom:0.3rem;">REAL CUDA DIFF (CLICK ANY +/- LINE TO TRACE ON GPU DIAGRAM →)</div>
          <div class="diff-viewer">${diffHtml}</div>
        </div>
      `;

      const lineEls = detailEl.querySelectorAll(".diff-line[data-di]");
      lineEls.forEach((el) => {
        el.addEventListener("click", () => inspectDiffLine(c.diff[+el.dataset.di], el));
      });

      // Auto-select first interesting CUDA diff line so the right-hand GPU diagram is immediately alive!
      if (firstInterestingLine) {
        const targetEl = detailEl.querySelector(`.diff-line[data-di="${firstInterestingLine.idx}"]`);
        inspectDiffLine(firstInterestingLine.ln, targetEl);
      } else {
        const fallbackLine = c.diff.find((l) => l.startsWith("+") || l.startsWith("-")) || c.subj;
        inspectDiffLine(fallbackLine, null);
      }
    }

    document.querySelectorAll("#cd-hw-filters .btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#cd-hw-filters .btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        hwFilter = btn.dataset.hw;
        applyFilter();
      });
    });
    fileSel.addEventListener("change", applyFilter);
    searchEl.addEventListener("input", applyFilter);

    document.getElementById("cd-prev").addEventListener("click", () => {
      const i = filtered.findIndex((c) => c.sha === activeSha);
      if (i > 0) { activeSha = filtered[i - 1].sha; renderList(); renderDetail(); }
    });
    document.getElementById("cd-next").addEventListener("click", () => {
      const i = filtered.findIndex((c) => c.sha === activeSha);
      if (i >= 0 && i < filtered.length - 1) { activeSha = filtered[i + 1].sha; renderList(); renderDetail(); }
    });

    applyFilter();
  }

  /* ------------------------------------------------------------------------
     BOOT
     ------------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    initChrome();
    renderHero();
    renderPulseChart();

    if (window.SiliconDebugger) window.SiliconDebugger.initKernelDebugger();
    initCommitDissector();

    renderSpeedupChart("ob0");
    document.querySelectorAll("#speedup-view-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#speedup-view-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderSpeedupChart(b.dataset.view);
      });
    });

    selectDecision(0);
    document.getElementById("prev-decision").addEventListener("click", () => selectDecision(activeDecisionIdx - 1));
    document.getElementById("next-decision").addEventListener("click", () => selectDecision(activeDecisionIdx + 1));

    if (window.initGpuVisualizers) window.initGpuVisualizers();

    renderAuditChart("8");
    document.querySelectorAll("#audit-prec-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#audit-prec-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        renderAuditChart(b.dataset.prec);
      });
    });

    renderTraps();
    document.querySelectorAll("#trap-filter-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#trap-filter-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        trapCat = b.dataset.cat;
        renderTraps();
      });
    });
    document.getElementById("trap-search").addEventListener("input", renderTraps);

    initMultiGpu();
    renderAllModelsTable();
    renderSwarmScatter();

    renderWarpChangesTable();
    document.getElementById("warp-scope-select").addEventListener("change", renderWarpChangesTable);
    document.getElementById("warp-search").addEventListener("input", renderWarpChangesTable);
  });
})();
