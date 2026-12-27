/* ==========================================================================
   1-Day H100 SXM CUDA Course — Interactive Silicon, Roofline, Bank & Docs JS
   Zero external dependencies · Light/Dark theme aware
   ========================================================================== */

(function () {
  "use strict";

  // -------------------- Theme & Reading Progress --------------------
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  const savedTheme = localStorage.getItem("cf_guide_theme");
  if (savedTheme === "dark" || savedTheme === "light") {
    root.setAttribute("data-theme", savedTheme);
  }
  function syncThemeBtn() {
    const isDark = root.getAttribute("data-theme") === "dark";
    if (themeBtn) themeBtn.textContent = isDark ? "☀ Light Paper" : "☾ Dark Mode";
  }
  syncThemeBtn();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("cf_guide_theme", next);
      syncThemeBtn();
    });
  }

  const progBar = document.getElementById("read-progress");
  window.addEventListener("scroll", () => {
    const h = document.documentElement;
    const pct = (h.scrollTop / Math.max(1, h.scrollHeight - h.clientHeight)) * 100;
    if (progBar) progBar.style.width = pct.toFixed(1) + "%";
  }, { passive: true });

  // -------------------- Checklist Progress Tracker --------------------
  const checkKey = "vbio_cuda_1day_checks_v1";
  let savedChecks = {};
  try { savedChecks = JSON.parse(localStorage.getItem(checkKey) || "{}"); } catch (_) {}
  const checkInputs = Array.from(document.querySelectorAll('input[type="checkbox"][data-check]'));
  const progressPill = document.getElementById("progress-pill");

  function updateProgress() {
    const done = checkInputs.filter(cb => cb.checked).length;
    if (progressPill) progressPill.textContent = `${done} / ${checkInputs.length} Done`;
  }
  checkInputs.forEach(cb => {
    const id = cb.dataset.check;
    if (savedChecks[id]) cb.checked = true;
    cb.addEventListener("change", () => {
      savedChecks[id] = cb.checked;
      try { localStorage.setItem(checkKey, JSON.stringify(savedChecks)); } catch (_) {}
      updateProgress();
    });
  });
  updateProgress();

  // -------------------- Copy Buttons --------------------
  document.querySelectorAll(".copy-btn").forEach(btn => {
    btn.addEventListener("click", () => {
      const el = document.getElementById(btn.dataset.copy);
      if (!el) return;
      navigator.clipboard.writeText(el.textContent).then(() => {
        const orig = btn.textContent;
        btn.textContent = "✓ Copied!";
        setTimeout(() => { btn.textContent = orig; }, 1400);
      }).catch(() => {});
    });
  });

  // =========================================================================
  // 1. INTERACTIVE 6-TIER H100 SXM5 HARDWARE HIERARCHY EXPLORER
  // =========================================================================
  const TIERS = {
    die: {
      title: "Tier 1 · GH100 Die, HBM3 (80 GB) & L2 Cache (50 MB)",
      badge: "Chip / Grid Scope",
      badgeClass: "pill-blue",
      specs: [
        ["Active Compute", "8 GPCs · 66 TPCs · 132 SMs (700 W TDP)"],
        ["HBM3 Off-Chip", "80 GB · 5120-bit bus · 3.35 TB/s (~260–400 cyc)"],
        ["Unified L2 Cache", "50 MB (2 × 25 MB partitions · ~12 TB/s)"],
        ["Dense Peak Compute", "1,979 TF FP8 · 989 TF BF16/FP16 · 67 TF FP32"],
        ["Ridge Points", "20 (FP32) · 295 (BF16 TC) · 591 FLOP/B (FP8 TC)"]
      ],
      why: "HBM3 is 300× slower in latency and ~10× lower bandwidth than on-chip SMEM. Every unfused PyTorch line dumps tensors to HBM3 and reads them back. Your #1 job as a CUDA architect is eliminating HBM3 round-trips via kernel fusion and keeping hot weights/tiles in the 50 MB L2 cache.",
      real: "OpenBind-0 C306 & AF2 PR #510 fuse LayerNorm + Projection + Activation + Quantization so intermediates stay in SMEM/registers instead of crossing HBM3. CUDA Graphs eliminate host launch latency across 11 trunk passes × 200 diffusion steps.",
      docs: [
        ["Hopper Tuning Guide", "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html"],
        ["Compute Capability 9.0 Specs", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capability-9-x"],
        ["H100 Architecture Whitepaper", "https://resources.nvidia.com/en-us-tensor-core"]
      ]
    },
    cluster: {
      title: "Tier 2 · GPC & Thread Block Cluster (Hopper New!)",
      badge: "Cluster / DSMEM Scope",
      badgeClass: "pill-violet",
      specs: [
        ["Cluster Size", "Up to 8 CTAs portable (16 CTAs non-portable on H100)"],
        ["Hardware Placement", "All CTAs in a cluster are co-scheduled on 1 GPC"],
        ["Distributed SMEM", "Direct SM-to-SM load/store/atomic across cluster CTAs"],
        ["TMA Multicast", "1 HBM3/L2 read broadcasts a tile to all cluster CTAs"],
        ["Sync Primitive", "cluster.sync() / barrier.cluster.arrive & wait"]
      ],
      why: "Before Hopper, two thread blocks could ONLY communicate by writing to slow HBM3/L2 and launching a second kernel. Thread Block Clusters let neighboring SMs share tiles directly over the SM-to-SM network (DSMEM) and cut HBM3 reads by 2×–4× via TMA Multicast.",
      real: "In colabfold-cuda (e.g., ctLn90K 4×1×1 clusters and GEMM multicast tiles), TMA multicast loads shared K/weight tiles once from L2 and sprays them into 2–4 CTAs simultaneously — cutting L2 bandwidth pressure on large sequence lengths.",
      docs: [
        ["CUDA Guide: Thread Block Clusters", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters"],
        ["CUDA Guide: Distributed Shared Memory", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#distributed-shared-memory"],
        ["Hopper Tuning Guide: Clusters", "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html#thread-block-clusters"]
      ]
    },
    sm: {
      title: "Tier 3 · Streaming Multiprocessor (SM) · 228 KB SMEM · TMA",
      badge: "Thread Block (CTA) Scope",
      badgeClass: "pill-amber",
      specs: [
        ["Register File", "256 KB (65,536 × 32-bit registers) per SM"],
        ["L1 + Shared Memory", "256 KB unified → up to 228 KB SMEM (227 KB user)"],
        ["SMEM Organization", "32 banks × 4 bytes (128 B/cyc · ~30 cyc latency)"],
        ["Max Residency", "2,048 threads (64 warps) · 32 CTAs per SM"],
        ["TMA Unit", "Async 1D–5D HBM↔SMEM bulk tensor copy + swizzle"]
      ],
      why: "Each of H100’s 132 SMs is an independent mini-processor. Shared Memory is your programmer-managed scratchpad (~30 cycles, >33 TB/s aggregate across 132 SMs). Hopper’s hardware TMA unit replaces hundreds of address-math instructions with 1 single thread issuing async bulk tile loads.",
      real: "ctr400s.cuh allocates a 4-stage SMEM ring buffer (~200 KB/CTA) fed by TMA with B128 XOR swizzling so WGMMA reads tiles with zero bank conflicts while mbarrier tracks exact byte arrival.",
      docs: [
        ["CUDA Guide: Async Data Copies / TMA", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#asynchronous-data-copies"],
        ["PTX: cp.async.bulk.tensor", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor"],
        ["CUDA Driver: cuTensorMapEncodeTiled", "https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html"]
      ]
    },
    wg: {
      title: "Tier 4 · Warpgroup (4 Warps = 128 Threads · Hopper New!)",
      badge: "WGMMA & Warp-Spec Scope",
      badgeClass: "pill-emerald",
      specs: [
        ["Geometry", "4 contiguous warps = 128 threads (aligned to warp 0,4,8…)"],
        ["4th-Gen Tensor Core", "wgmma.mma_async: m64nNk16 (BF16/FP16), m64nNk32 (FP8)"],
        ["Operand Sourcing", "Reads B (and A) directly from SMEM — saves registers!"],
        ["Register Realloc", "setmaxnreg.dec (40 regs) ↔ setmaxnreg.inc (232 regs)"],
        ["Compile Target", "Requires -arch=sm_90a (NOT generic sm_90!)"]
      ],
      why: "On Ampere/Ada, every warp ran its own small 16×8×16 mma.sync and loaded operands into registers. Hopper promotes Tensor Core math to 128-thread Warpgroups, enabling Warp Specialization: 1 producer WG runs TMA at 40 regs while 2 math WGs run WGMMA at 232 regs!",
      real: "Used in ctr400s.cuh (3-WG persistent TriMul), upswiglu90.cuh, and our merged PR #510 (msatr90_3wg & opm90_af2). Watch idle-WG barrier parity bugs: an unused WG must NEVER wait on mbarrier slots it doesn’t participate in!",
      docs: [
        ["PTX ISA: wgmma.mma_async", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions"],
        ["PTX ISA: setmaxnreg", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg"],
        ["PTX ISA: mbarrier", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier"]
      ]
    },
    warp: {
      title: "Tier 5 · Warp (32 Threads · SIMT Lockstep · 16 SFUs/SM)",
      badge: "Sub-Partition / Scheduler Scope",
      badgeClass: "pill-rose",
      specs: [
        ["Width", "32 threads scheduled together on 1 of 4 SM sub-partitions"],
        ["Cross-Lane Comms", "__shfl_xor_sync / __shfl_sync (2 cycles, zero SMEM)"],
        ["Warp Voting", "__any_sync / __all_sync / __ballot_sync"],
        ["Special Func Units", "16 SFUs per SM (4 per sub-partition) for ex2/rcp/rsqrt"],
        ["Coalescing Unit", "32-thread load coalesces into 1–4 × 32B cache sectors"]
      ],
      why: "The warp is the true unit of execution and memory coalescing. Two giant pitfalls live here: (1) warp divergence (if/else splitting lanes) and (2) SFU saturation — there are only 16 SFUs per SM vs huge Tensor Core throughput, so calling exp2f() inside attention softmax quickly bottlenecks H100!",
      real: "tok90.cuh & flash90.cuh use __shfl_xor_sync for 2-cycle warp maxes, __any_sync to skip tile rescaling when max didn’t change, and software-folded exp2 tricks to relieve SFU pressure.",
      docs: [
        ["CUDA Guide: Warp Shuffle Functions", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-shuffle-functions"],
        ["CUDA Guide: Warp Vote Functions", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#warp-vote-functions"],
        ["PTX ISA: ex2.approx", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#floating-point-instructions-ex2"]
      ]
    },
    thread: {
      title: "Tier 6 · Single Thread & Register File Slice (Fastest Storage!)",
      badge: "Scalar / Register Scope",
      badgeClass: "pill-blue",
      specs: [
        ["Register Cap", "Max 255 × 32-bit registers per thread (1-cycle access)"],
        ["Occupancy Math", "65,536 regs/SM ÷ (regs/thread × threads/CTA)"],
        ["Spill Cliff", "Exceeding reg budget spills to Local Memory (HBM3/L1!)"],
        ["Vector Loads", "Up to 128-bit/thread (float4 / uint4 / ld.global.v4)"],
        ["Precision Ops", "FP32 FMA (128/SM), FP16x2/BF16x2 packed math, FP8 cvt"]
      ],
      why: "Registers are the fastest memory on the chip (~1 cycle, >100 TB/s aggregate), but they are strictly finite. Asking a thread to hold too many accumulators triggers local-memory register spills (STACK > 0 in cuobjdump), which can cut kernel speed by 2×–5× overnight.",
      real: "Every PR we merged (#508 & #510) enforces STACK=0, LOCAL=0 across 100% of custom kernels via cuobjdump --dump-resource-usage before any GPU benchmark is even trusted.",
      docs: [
        ["CUDA Best Practices: Register Pressure", "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#register-pressure"],
        ["CUDA Guide: __launch_bounds__", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#launch-bounds"],
        ["CUDA Binary Utilities (cuobjdump)", "https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html"]
      ]
    }
  };

  function renderHierarchy(active) {
    const svgEl = document.getElementById("hierarchy-svg");
    const detEl = document.getElementById("hierarchy-detail");
    if (!svgEl || !detEl) return;

    const stroke = (k, def) => active === k ? "var(--blue)" : def;
    const sw = (k) => active === k ? "3" : "1.5";
    const fill = (k, bg) => active === k ? bg : "var(--bg-card)";

    svgEl.innerHTML = `
      <svg viewBox="0 0 540 430" xmlns="http://www.w3.org/2000/svg" style="font-family:var(--font-mono);">
        <!-- Tier 1: Die / HBM3 / L2 -->
        <g class="h-tier" data-tier="die" style="cursor:pointer;">
          <rect x="8" y="8" width="524" height="414" rx="14" fill="${fill("die", "var(--blue-bg)")}" stroke="${stroke("die", "var(--border-strong)")}" stroke-width="${sw("die")}"/>
          <text x="22" y="30" font-size="11.5" font-weight="700" fill="var(--blue)">1. GH100 DIE (H100 SXM5 · 700W · 132 SMs · 8 GPCs)</text>
          <rect x="22" y="39" width="244" height="28" rx="6" fill="var(--rose-bg)" stroke="var(--rose-border)"/>
          <text x="32" y="57" font-size="10.5" font-weight="700" fill="var(--rose)">HBM3: 80 GB · 3.35 TB/s (~300 cyc)</text>
          <rect x="274" y="39" width="244" height="28" rx="6" fill="var(--amber-bg)" stroke="var(--amber-border)"/>
          <text x="284" y="57" font-size="10.5" font-weight="700" fill="var(--amber)">L2 Cache: 50 MB (~12 TB/s)</text>
        </g>

        <!-- Tier 2: GPC & Cluster -->
        <g class="h-tier" data-tier="cluster" style="cursor:pointer;">
          <rect x="24" y="78" width="492" height="330" rx="12" fill="${fill("cluster", "var(--violet-bg)")}" stroke="${stroke("cluster", "var(--violet-border)")}" stroke-width="${sw("cluster")}"/>
          <text x="38" y="99" font-size="11" font-weight="700" fill="var(--violet)">2. GPC &amp; THREAD BLOCK CLUSTER (Hopper! Up to 16 CTAs · DSMEM + TMA Multicast)</text>
        </g>

        <!-- Tier 3: SM -->
        <g class="h-tier" data-tier="sm" style="cursor:pointer;">
          <rect x="40" y="112" width="460" height="282" rx="11" fill="${fill("sm", "var(--amber-bg)")}" stroke="${stroke("sm", "var(--amber-border)")}" stroke-width="${sw("sm")}"/>
          <text x="54" y="133" font-size="11" font-weight="700" fill="var(--amber)">3. SINGLE SM (1 of 132) · 256 KB Regs · Max 2,048 Threads</text>
          <rect x="54" y="142" width="265" height="28" rx="6" fill="var(--bg-soft)" stroke="var(--amber-border)"/>
          <text x="64" y="160" font-size="10" font-weight="700" fill="var(--text)">SMEM/L1: 256 KB (228 KB SMEM · 32 banks)</text>
          <rect x="327" y="142" width="159" height="28" rx="6" fill="var(--blue-bg)" stroke="var(--blue-border)"/>
          <text x="336" y="160" font-size="10" font-weight="700" fill="var(--blue)">TMA Engine (1D-5D)</text>
        </g>

        <!-- Tier 4: Warpgroup -->
        <g class="h-tier" data-tier="wg" style="cursor:pointer;">
          <rect x="56" y="180" width="428" height="200" rx="10" fill="${fill("wg", "var(--emerald-bg)")}" stroke="${stroke("wg", "var(--emerald-border)")}" stroke-width="${sw("wg")}"/>
          <text x="70" y="201" font-size="11" font-weight="700" fill="var(--emerald)">4. WARPGROUP (4 Warps = 128 Threads · Hopper!)</text>
          <text x="70" y="218" font-size="10" fill="var(--text-muted)">wgmma.mma_async (1,979 TF FP8 / 989 TF BF16) · setmaxnreg (40↔232)</text>
        </g>

        <!-- Tier 5: Warp -->
        <g class="h-tier" data-tier="warp" style="cursor:pointer;">
          <rect x="74" y="232" width="392" height="134" rx="9" fill="${fill("warp", "var(--rose-bg)")}" stroke="${stroke("warp", "var(--rose-border)")}" stroke-width="${sw("warp")}"/>
          <text x="88" y="253" font-size="11" font-weight="700" fill="var(--rose)">5. WARP (32 Threads · 1 SM Sub-Partition · Lockstep)</text>
          <text x="88" y="270" font-size="10" fill="var(--text-muted)">__shfl_xor_sync (2 cyc) · Coalescing · 16 SFUs/SM (ex2/rcp)</text>
        </g>

        <!-- Tier 6: Thread & Registers -->
        <g class="h-tier" data-tier="thread" style="cursor:pointer;">
          <rect x="92" y="284" width="356" height="68" rx="8" fill="${fill("thread", "var(--blue-bg)")}" stroke="${stroke("thread", "var(--blue-border)")}" stroke-width="${sw("thread")}"/>
          <text x="106" y="307" font-size="11" font-weight="700" fill="var(--blue)">6. SINGLE THREAD + REGISTERS (1 Cycle)</text>
          <text x="106" y="325" font-size="10" fill="var(--text-muted)">Max 255 × 32-bit regs · float4 loads · Watch STACK=0!</text>
          <text x="106" y="341" font-size="9.5" fill="var(--text-dim)">Click any box to inspect specs &amp; NVIDIA docs</text>
        </g>
      </svg>
    `;

    svgEl.querySelectorAll(".h-tier").forEach(g => {
      g.addEventListener("click", (e) => {
        e.stopPropagation();
        selectTier(g.dataset.tier);
      });
    });

    const t = TIERS[active];
    const specRows = t.specs.map(([k, v]) => `<tr><td><strong>${k}</strong></td><td><code>${v}</code></td></tr>`).join("");
    const docLinks = t.docs.map(([label, url]) => `<a class="doc-chip" href="${url}" target="_blank" rel="noopener">${label} ↗</a>`).join("");

    detEl.innerHTML = `
      <span class="pill ${t.badgeClass}">${t.badge}</span>
      <h3 style="font-family:var(--font-serif); margin:0.45rem 0 0.65rem; font-size:1.35rem;">${t.title}</h3>
      <table class="rosetta" style="margin-bottom:0.85rem;"><tbody>${specRows}</tbody></table>
      <div class="eli5-box" style="margin:0.6rem 0;"><span class="eli5-tag">Why It Matters</span><br/>${t.why}</div>
      <div class="eli5-box emerald" style="margin:0.6rem 0;"><span class="eli5-tag">In Real OpenBind-0 / AF2 Kernels</span><br/>${t.real}</div>
      <div class="doc-links">${docLinks}</div>
    `;
  }

  function selectTier(k) {
    document.querySelectorAll("#tier-btns .btn").forEach(b => b.classList.toggle("active", b.dataset.tier === k));
    renderHierarchy(k);
  }
  document.querySelectorAll("#tier-btns .btn").forEach(b => {
    b.addEventListener("click", () => selectTier(b.dataset.tier));
  });
  selectTier("die");

  // =========================================================================
  // 2. INTERACTIVE H100 SXM5 ROOFLINE & BYTE-MATH CALCULATOR
  // =========================================================================
  const rfOp = document.getElementById("rf-op");
  const rfN = document.getElementById("rf-n");
  const rfFuse = document.getElementById("rf-fuse");
  let rfPrec = "bf16";

  const H100_BW = 3350.0; // GB/s = 3.35 TB/s
  const PEAKS = { fp32: 67.0, bf16: 989.0, fp8: 1979.0 }; // TFLOPS dense

  function computeWorkload(op, N, prec, fuse) {
    const bp = prec === "fp32" ? 4 : prec === "bf16" ? 2 : 1;
    let flops = 0, baseBytes = 0, desc = "";
    if (op === "rmsnorm") {
      // [N, N, 128] pair tensor RMSNorm + Residual
      const elems = N * N * 128;
      flops = elems * 6;
      baseBytes = elems * bp * 5; // unfused: read x, res, write tmp, read tmp, write out
      desc = `Pair tensor [${N}×${N}×128] Residual + RMSNorm`;
    } else if (op === "softmax") {
      // [4 heads, N rows, N cols] triangle attention scores
      const elems = 4 * N * N * N; // across N starting rows -> 4 * N^3
      flops = elems * 5;
      baseBytes = elems * bp * 4; // unfused 3-pass softmax writes/reads [4,N,N,N]
      desc = `Triangle Softmax [H=4, N=${N}] (online fusion deletes HBM trips)`;
    } else if (op === "trimul") {
      // O(N^3) contraction C=128: batched [N, N] x [N, N] over C=128
      const C = 128;
      flops = 2.0 * N * N * N * C;
      // Unfused writes a[N,N,C] & b[N,N,C] + reads them + writes out[N,N,C]
      baseBytes = (5.0 * N * N * C) * bp;
      desc = `Pairformer TriMul Contraction (N=${N}, C=128, O(N³))`;
    } else if (op === "widepair") {
      // Protenix-2 C=256 SwiGLU / Wide-Pair projection: M=N*N, K=256, Out=1024
      const M = N * N, K = 256, Out = 1024;
      flops = 2.0 * M * K * Out;
      baseBytes = (M * K + K * Out + M * Out * 3.0) * bp;
      desc = `Wide-Pair C=256 Projection+SwiGLU (M=${M.toLocaleString()}, K=256→1024)`;
    } else {
      // Diffusion Linear: M=5*N (5 samples batched), K=768, Out=3072
      const M = 5 * N, K = 768, Out = 3072;
      flops = 2.0 * M * K * Out;
      baseBytes = (M * K + K * Out + M * Out) * bp;
      desc = `Diffusion MLP Linear (5 samples × ${N} tokens, 768→3072)`;
    }
    const fusedBytes = baseBytes / fuse;
    const ai = flops / fusedBytes;
    const peakTF = PEAKS[prec];
    const ridge = (peakTF * 1e12) / (H100_BW * 1e9); // FLOP/byte
    const achievedTF = Math.min(peakTF, (ai * H100_BW) / 1000.0);
    const memFloorUs = (fusedBytes / (H100_BW * 1e9)) * 1e6;
    const cmpFloorUs = (flops / (peakTF * 1e12)) * 1e6;
    const bound = ai < ridge ? "MEMORY-BOUND" : "COMPUTE-BOUND";
    return { flops, fusedBytes, ai, peakTF, ridge, achievedTF, memFloorUs, cmpFloorUs, bound, desc };
  }

  function renderRoofline() {
    if (!rfOp || !rfN || !rfFuse) return;
    const N = parseInt(rfN.value, 10);
    const fuse = parseInt(rfFuse.value, 10);
    document.getElementById("rf-n-val").textContent = String(N);
    document.getElementById("rf-fuse-val").textContent = `${fuse}×`;

    const w = computeWorkload(rfOp.value, N, rfPrec, fuse);
    const readout = document.getElementById("rf-readout");
    const isMem = w.bound === "MEMORY-BOUND";
    readout.className = `eli5-box ${isMem ? "rose" : "emerald"}`;
    readout.innerHTML = `
      <span class="eli5-tag">${w.bound} on H100 SXM5 (${rfPrec.toUpperCase()})</span><br/>
      <strong>${w.desc}</strong><br/>
      • Traffic: <code>${(w.fusedBytes / 1e6).toFixed(1)} MB</code> · Compute: <code>${(w.flops / 1e9).toFixed(1)} GFLOPs</code><br/>
      • Arithmetic Intensity: <strong><code>${w.ai.toFixed(1)} FLOP/B</code></strong> (H100 ${rfPrec.toUpperCase()} ridge: <code>${w.ridge.toFixed(0)} FLOP/B</code>)<br/>
      • Roofline ceiling: <strong><code>${w.achievedTF.toFixed(1)} TFLOPS</code></strong> (${((w.achievedTF / w.peakTF) * 100).toFixed(1)}% of ${w.peakTF} TF peak)<br/>
      • Physical time floor: <code>HBM ${w.memFloorUs.toFixed(1)} µs</code> vs <code>Compute ${w.cmpFloorUs.toFixed(1)} µs</code> → <strong>min ${Math.max(w.memFloorUs, w.cmpFloorUs).toFixed(1)} µs</strong><br/>
      <em>${isMem
        ? "Diagnosis: Tensor Cores are starved waiting on HBM3! Slide Fusion up or move intermediates into SMEM/registers."
        : "Diagnosis: Compute-bound! Maximize WGMMA utilization, cut register spills (STACK=0), and hide TMA latency."}</em>
    `;

    // Log-log SVG Roofline plot: AI in [0.5, 4096], TFLOPS in [1, 4096]
    const W = 520, H = 310, padL = 54, padR = 18, padT = 22, padB = 42;
    const minX = Math.log2(0.5), maxX = Math.log2(4096);
    const minY = Math.log2(1), maxY = Math.log2(4096);
    const sx = (ai) => padL + ((Math.log2(Math.max(0.5, Math.min(4096, ai))) - minX) / (maxX - minX)) * (W - padL - padR);
    const sy = (tf) => H - padB - ((Math.log2(Math.max(1, Math.min(4096, tf))) - minY) / (maxY - minY)) * (H - padT - padB);

    function roofPath(peak) {
      const r = (peak * 1000.0) / H100_BW;
      const x0 = sx(0.5), y0 = sy(Math.min(peak, (0.5 * H100_BW) / 1000.0));
      const xr = sx(r), yr = sy(peak);
      const x1 = sx(4096), y1 = sy(peak);
      return `M ${x0.toFixed(1)} ${y0.toFixed(1)} L ${xr.toFixed(1)} ${yr.toFixed(1)} L ${x1.toFixed(1)} ${y1.toFixed(1)}`;
    }

    const px = sx(w.ai), py = sy(w.achievedTF);
    const xTicks = [1, 4, 16, 64, 256, 1024, 4096];
    const yTicks = [2, 16, 67, 256, 989, 1979];

    document.getElementById("roofline-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg" style="font-family:var(--font-mono);">
        ${xTicks.map(v => `<line x1="${sx(v).toFixed(1)}" y1="${padT}" x2="${sx(v).toFixed(1)}" y2="${H-padB}" stroke="var(--border)" stroke-dasharray="3,3"/>
          <text x="${sx(v).toFixed(1)}" y="${H-padB+15}" font-size="9.5" fill="var(--text-dim)" text-anchor="middle">${v}</text>`).join("")}
        ${yTicks.map(v => `<line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W-padR}" y2="${sy(v).toFixed(1)}" stroke="var(--border)" stroke-dasharray="3,3"/>
          <text x="${padL-6}" y="${(sy(v)+3).toFixed(1)}" font-size="9.5" fill="var(--text-dim)" text-anchor="end">${v}</text>`).join("")}

        <!-- Axes -->
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="var(--border-strong)" stroke-width="1.5"/>
        <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="var(--border-strong)" stroke-width="1.5"/>
        <text x="${(padL+W-padR)/2}" y="${H-8}" font-size="10.5" fill="var(--text-muted)" text-anchor="middle">Arithmetic Intensity (FLOPs / Byte from HBM3)</text>
        <text x="14" y="${(padT+H-padB)/2}" font-size="10.5" fill="var(--text-muted)" text-anchor="middle" transform="rotate(-90 14 ${(padT+H-padB)/2})">Attainable TFLOPS</text>

        <!-- 3 Roofs -->
        <path d="${roofPath(1979)}" fill="none" stroke="var(--amber)" stroke-width="2.4" opacity="${rfPrec==="fp8"?1:0.35}"/>
        <path d="${roofPath(989)}"  fill="none" stroke="var(--blue)"  stroke-width="2.4" opacity="${rfPrec==="bf16"?1:0.35}"/>
        <path d="${roofPath(67)}"   fill="none" stroke="var(--violet)" stroke-width="2.2" opacity="${rfPrec==="fp32"?1:0.35}"/>

        <!-- Labels -->
        <text x="${W-padR-4}" y="${sy(1979)-5}" font-size="9.5" font-weight="700" fill="var(--amber)" text-anchor="end">FP8 TC: 1,979 TF (ridge 591)</text>
        <text x="${W-padR-4}" y="${sy(989)+12}" font-size="9.5" font-weight="700" fill="var(--blue)" text-anchor="end">BF16 TC: 989 TF (ridge 295)</text>
        <text x="${W-padR-4}" y="${sy(67)-5}" font-size="9.5" font-weight="700" fill="var(--violet)" text-anchor="end">FP32 CUDA: 67 TF (ridge 20)</text>
        <text x="${sx(2.2)}" y="${sy(14)}" font-size="9.5" font-weight="700" fill="var(--rose)" transform="rotate(-29 ${sx(2.2)} ${sy(14)})">HBM3 Slope: 3.35 TB/s</text>

        <!-- Current Operating Point -->
        <line x1="${px.toFixed(1)}" y1="${H-padB}" x2="${px.toFixed(1)}" y2="${py.toFixed(1)}" stroke="${isMem?"var(--rose)":"var(--emerald)"}" stroke-dasharray="4,3" stroke-width="1.6"/>
        <circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="7" fill="${isMem?"var(--rose)":"var(--emerald)"}" stroke="var(--bg-card)" stroke-width="2.5"/>
        <text x="${Math.min(W-padR-8, px+10).toFixed(1)}" y="${Math.max(padT+14, py-10).toFixed(1)}" font-size="10.5" font-weight="700" fill="${isMem?"var(--rose)":"var(--emerald)"}">You: ${w.achievedTF.toFixed(0)} TF</text>
      </svg>
    `;
  }

  if (rfOp) rfOp.addEventListener("change", renderRoofline);
  if (rfN) rfN.addEventListener("input", renderRoofline);
  if (rfFuse) rfFuse.addEventListener("input", renderRoofline);
  document.querySelectorAll("#rf-prec-btns .btn").forEach(b => {
    b.addEventListener("click", () => {
      rfPrec = b.dataset.prec;
      document.querySelectorAll("#rf-prec-btns .btn").forEach(x => x.classList.toggle("active", x === b));
      renderRoofline();
    });
  });
  renderRoofline();

  // =========================================================================
  // 3. INTERACTIVE 32-BANK SMEM CONFLICT VS XOR-SWIZZLE LAB
  // =========================================================================
  function renderBankLab(mode) {
    const viz = document.getElementById("bank-viz");
    const call = document.getElementById("bank-callout");
    if (!viz || !call) return;

    // Show 8 rows x 8 cols (each cell = 4-byte bank id mod 32) and highlight column 0 read by 8 lanes
    const rows = 8, cols = 8;
    const col0Banks = [];
    let html = `<div style="font-family:var(--font-mono); font-size:0.75rem; color:var(--text-muted); margin-bottom:0.4rem;">8×8 FLOAT TILE IN SMEM (SHOWING BANK ID 0..31 — HIGHLIGHTED = THREADS 0..7 READING COLUMN 0):</div><div class="bank-grid">`;
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        let bank = 0;
        if (mode === "col32") bank = (r * 32 + c) % 32;
        else if (mode === "pad33") bank = (r * 33 + c) % 32;
        else bank = (r * 8 + (c ^ (r & 7))) % 32; // XOR swizzled
        const isCol0 = (c === 0);
        if (isCol0) col0Banks.push(bank);
        const bg = isCol0
          ? (mode === "col32" ? "var(--rose-bg)" : mode === "pad33" ? "var(--amber-bg)" : "var(--emerald-bg)")
          : "var(--bg-soft)";
        const bd = isCol0
          ? (mode === "col32" ? "var(--rose)" : mode === "pad33" ? "var(--amber)" : "var(--emerald)")
          : "var(--border)";
        const tx = isCol0
          ? (mode === "col32" ? "var(--rose)" : mode === "pad33" ? "var(--amber)" : "var(--emerald)")
          : "var(--text-muted)";
        html += `<div class="bank-cell" style="background:${bg}; border-color:${bd}; color:${tx};">B${bank}</div>`;
      }
    }
    html += `</div>`;
    viz.innerHTML = html;

    const uniq = new Set(col0Banks).size;
    if (mode === "col32") {
      call.className = "eli5-box rose";
      call.innerHTML = `<span class="eli5-tag">Collision! ${rows}-Way Bank Conflict (Unique Banks: ${uniq}/${rows})</span><br/>Every row starts at a multiple of 32 floats → every thread reading Column 0 hits <strong>Bank 0 simultaneously</strong>! On a full 32-row warp read, H100 serializes 1 instruction into 32 separate cycles.`;
    } else if (mode === "pad33") {
      call.className = "eli5-box";
      call.innerHTML = `<span class="eli5-tag">Conflict-Free (Unique Banks: ${uniq}/${rows}) — But Wastes SMEM &amp; Breaks 128B TMA Alignment</span><br/>Padding stride to <code>33</code> shifts each row by +1 bank so Column 0 hits Banks <code>${col0Banks.join(", ")}</code>. Great for quick FP32 tutorials (Lab 3!), but incompatible with Hopper TMA 128-byte swizzled descriptors.`;
    } else {
      call.className = "eli5-box emerald";
      call.innerHTML = `<span class="eli5-tag">Hopper Gold Standard: Zero Conflicts (Unique Banks: ${uniq}/${rows}) + Zero Waste!</span><br/>XOR-swizzling stores element <code>(r, c)</code> at physical slot <code>(r, c ^ (r &amp; 7))</code>. Column 0 spreads cleanly across Banks <code>${col0Banks.join(", ")}</code> AND rows stay 100% 128-byte aligned for Hopper <code>TMA B128</code> + <code>wgmma</code>!`;
    }
  }

  document.querySelectorAll("#bank-mode-btns .btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#bank-mode-btns .btn").forEach(x => x.classList.toggle("active", x === b));
      renderBankLab(b.dataset.mode);
    });
  });
  renderBankLab("col32");

  // =========================================================================
  // 4. INTERACTIVE 5-RUNG MATMUL & HOPPER WGMMA LADDER
  // =========================================================================
  const RUNGS = [
    {
      name: "Rung 1 · Naive 1-Thread-Per-Output GEMM",
      tflops: "~1.2 TFLOPS",
      pct: 2,
      color: "var(--rose)",
      bottleneck: "HBM3 Bandwidth Starvation (0× data reuse — every FMA reads 2 floats from HBM3!)",
      idea: "Each thread computes 1 output C[row, col] by looping k=0..K-1 directly from global memory. Arithmetic intensity is ~0.25 FLOP/byte — 80× below H100’s FP32 ridge point!",
      snippet: `for (int k = 0; k < K; ++k) acc += A[row*K + k] * B[k*N + col]; // 2 HBM loads per FMA!`,
      doc: ["Simon Boehm Kernel 1", "https://siboehm.com/articles/22/CUDA-MMM"]
    },
    {
      name: "Rung 2 · Shared-Memory Tiled GEMM (32×32 Tile)",
      tflops: "~12 TFLOPS FP32",
      pct: 18,
      color: "var(--amber)",
      bottleneck: "SMEM Bandwidth Bound (every FMA still issues 2 lds.32 SMEM reads)",
      idea: "Load 32×32 tiles of A and B cooperatively into SMEM once per K-step. Global HBM3 traffic drops by 32×! (This is Lab 3 above.)",
      snippet: `As[ty][tx] = A[...]; Bs[ty][tx] = B[...]; __syncthreads(); // 32x HBM reuse!`,
      doc: ["CUDA Guide: Shared Memory Matrix Mult", "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#shared-memory"]
    },
    {
      name: "Rung 3 · 2D Register Tiling (TM=8, TN=8) + float4",
      tflops: "~45 TFLOPS FP32",
      pct: 67,
      color: "var(--blue)",
      bottleneck: "FP32 CUDA Core Ceiling (67 TF) — time to switch to Tensor Cores!",
      idea: "Each thread computes an 8×8 output sub-tile (64 accumulators in registers!) via outer products of 8 floats from As × 8 floats from Bs: 16 SMEM loads feed 64 FMAs (4× lower SMEM traffic)!",
      snippet: `#pragma unroll\nfor (int m=0; m<8; ++m) for (int n=0; n<8; ++n) regC[m][n] = fmaf(regA[m], regB[n], regC[m][n]);`,
      doc: ["Simon Boehm Kernel 5 (2D Blocktiling)", "https://siboehm.com/articles/22/CUDA-MMM"]
    },
    {
      name: "Rung 4 · Warp-Level Tensor Cores (`mma.sync` + `ldmatrix`)",
      tflops: "~350–550 TFLOPS BF16",
      pct: 55,
      color: "var(--violet)",
      bottleneck: "Operand load register pressure + synchronous copy stalls on H100",
      idea: "Replace scalar FMA with hardware Tensor Core instructions (mma.sync.aligned.m16n8k16) + ldmatrix + cp.async double buffering. Huge leap on Ampere (sm_80) and Ada (sm_89) — exact engine behind our merged PR #508!",
      snippet: `asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 ..."); // 1 warp = 32T`,
      doc: ["PTX ISA: Warp-Level mma.sync", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma"]
    },
    {
      name: "Rung 5 · Hopper `sm_90a` Persistent 3-WG TMA + `wgmma` + `setmaxnreg`",
      tflops: "~750–850 TF BF16 · ~1,450+ TF FP8",
      pct: 86,
      color: "var(--emerald)",
      bottleneck: "Approaching H100 700W TDP / WGMMA peak (exact skeleton of OpenBind-0 ctr400s.cuh!)",
      idea: "Split 384 threads into WG 2 (TMA producer at 40 regs) + WG 0 & WG 1 (WGMMA consumers at 232 regs) communicating via a 4-stage XOR-swizzled SMEM ring buffer + mbarrier. Zero address-math overhead, zero spills (STACK=0), near-100% compute/load overlap!",
      snippet: `// Producer WG 2: setmaxnreg.dec 40 -> cp.async.bulk.tensor -> mbarrier.arrive.expect_tx\n// Consumer WG 0,1: setmaxnreg.inc 232 -> mbarrier.try_wait -> wgmma.mma_async.m64nNk32`,
      doc: ["PTX ISA: Hopper wgmma.mma_async", "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions"]
    }
  ];

  function renderLadder(idx) {
    const r = RUNGS[idx];
    const el = document.getElementById("ladder-detail");
    if (!el) return;
    el.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:baseline; gap:0.75rem; flex-wrap:wrap; margin-bottom:0.45rem;">
        <h4 style="margin:0; font-family:var(--font-serif); font-size:1.25rem;">${r.name}</h4>
        <span class="pill pill-emerald" style="font-size:0.8rem;">${r.tflops}</span>
      </div>
      <div style="height:14px; background:var(--bg-soft); border:1px solid var(--border); border-radius:999px; overflow:hidden; margin-bottom:0.85rem;">
        <div style="height:100%; width:${r.pct}%; background:${r.color}; transition:width 0.3s ease;"></div>
      </div>
      <p style="margin:0 0 0.65rem;">${r.idea}</p>
      <div class="eli5-box" style="margin:0.5rem 0 0.75rem;"><span class="eli5-tag">Active Bottleneck</span><br/>${r.bottleneck}</div>
      <pre class="code-block" style="margin-bottom:0.65rem;"><code>${r.snippet.replace(/</g, "&lt;").replace(/>/g, "&gt;")}</code></pre>
      <div class="doc-links"><a class="doc-chip" href="${r.doc[1]}" target="_blank" rel="noopener">${r.doc[0]} ↗</a></div>
    `;
  }
  document.querySelectorAll("#ladder-btns .btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#ladder-btns .btn").forEach(x => x.classList.toggle("active", x === b));
      renderLadder(parseInt(b.dataset.rung, 10));
    });
  });
  renderLadder(0);

  // =========================================================================
  // 5. OFFICIAL UP-TO-DATE CUDA & HOPPER DOCUMENTATION HUB
  // =========================================================================
  const DOCS = [
    { cat: "hopper", name: "NVIDIA Hopper Tuning Guide (Official H100)", url: "https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html", when: "First stop for H100 SXM5 specifics: 132 SMs, 50 MB L2, 228 KB SMEM, TMA, Clusters, and WGMMA tuning rules." },
    { cat: "hopper", name: "CUDA Guide: Compute Capability 9.0 (sm_90 / sm_90a)", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#compute-capability-9-x", when: "Exact hardware limits table (max threads/SM, registers, SMEM carveouts, cluster limits, FP8/BF16 specs)." },
    { cat: "hopper", name: "NVIDIA H100 Tensor Core Architecture Whitepaper", url: "https://resources.nvidia.com/en-us-tensor-core", when: "Full silicon block diagrams of GH100 GPCs, TPCs, SMs, 4th-gen Tensor Cores, Transformer Engine, and HBM3." },
    { cat: "hopper", name: "CUDA Guide: Thread Block Clusters & DSMEM", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#thread-block-clusters", when: "How to co-schedule CTAs on 1 GPC, map peer SMEM addresses, and use TMA multicast." },
    { cat: "hopper", name: "CUDA Driver API: Tensor Memory Accelerator (cuTensorMapEncodeTiled)", url: "https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html", when: "Creating host-side CUtensorMap descriptors (box dims, swizzle B128/B64/B32, OOB zero-fill) for TMA loads." },
    { cat: "ptx", name: "PTX ISA Reference (Latest 8.x / 9.x Full Spec)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html", when: "The ground-truth instruction manual for every inline asm() PTX instruction across Hopper & Blackwell." },
    { cat: "ptx", name: "PTX ISA: Warpgroup Matrix Multiply (wgmma.mma_async)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions", when: "Exact WGMMA shapes (m64nNk16 / m64nNk32), SMEM descriptor bitfields, fence/commit/wait ordering." },
    { cat: "ptx", name: "PTX ISA: TMA Bulk Tensor Copy (cp.async.bulk.tensor)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor", when: "Syntax for 1D–5D TMA global↔SMEM copies, multicast masks, and mbarrier transaction completion." },
    { cat: "ptx", name: "PTX ISA: Asynchronous Barriers (mbarrier)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-mbarrier", when: "Expect-TX transaction counters, parity bit flipping, and avoiding idle-warpgroup deadlock hazards." },
    { cat: "ptx", name: "PTX ISA: Dynamic Register Reallocation (setmaxnreg)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#miscellaneous-instructions-setmaxnreg", when: "Shifting registers from TMA producer warpgroups (40 regs) to WGMMA consumer warpgroups (232 regs)." },
    { cat: "core", name: "CUDA C++ Programming Guide (Latest Master)", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html", when: "Canonical reference for threads, warps, coalescing, shared memory, warp shuffles, CUDA Graphs, and VMM." },
    { cat: "core", name: "CUDA C++ Best Practices Guide (APOD & Memory)", url: "https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html", when: "Coalesced memory rules, occupancy vs register pressure, and systematic Assess-Parallelize-Optimize-Deploy workflow." },
    { cat: "core", name: "NVCC Compiler Driver Manual (sm_90a & --ptxas-options)", url: "https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html", when: "Architecture flags (-arch=sm_90a vs sm_90), --ptxas-options=-v register/spill reports, and fast-math flags." },
    { cat: "prof", name: "Nsight Compute (ncu) Profiling & Roofline Guide", url: "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html", when: "Reading Speed-of-Light Roofline charts, warp stall reasons, SMEM bank conflicts, and Tensor Core utilization." },
    { cat: "prof", name: "Nsight Systems (nsys) User Guide", url: "https://docs.nvidia.com/nsight-systems/UserGuide/index.html", when: "End-to-end GPU timeline tracing, finding CPU launch gaps, CUDA Graph capture checks, and kernel share rankings." },
    { cat: "learn", name: "Simon Boehm (CUDA MMM) · CUTLASS/CuTe · FlashAttention-3", url: "https://siboehm.com/articles/22/CUDA-MMM", when: "The 3 essential deep dives: Boehm’s matmul ladder, NVIDIA’s CuTe layout algebra, and Tri Dao’s Hopper FA-3 paper (arXiv:2407.08608)." }
  ];

  function renderDocs(cat) {
    const tbl = document.getElementById("docs-table");
    if (!tbl) return;
    const list = cat === "all" ? DOCS : DOCS.filter(d => d.cat === cat);
    const catPill = {
      hopper: `<span class="pill pill-emerald">H100 / Hopper</span>`,
      ptx: `<span class="pill pill-violet">PTX ISA</span>`,
      core: `<span class="pill pill-blue">CUDA Core</span>`,
      prof: `<span class="pill pill-amber">Profilers</span>`,
      learn: `<span class="pill pill-rose">Papers &amp; Guides</span>`
    };
    tbl.innerHTML = `
      <thead><tr><th>Topic</th><th>Official Resource (Direct Link)</th><th>When to Open This Page</th></tr></thead>
      <tbody>
        ${list.map(d => `<tr>
          <td style="white-space:nowrap;">${catPill[d.cat]}</td>
          <td><a href="${d.url}" target="_blank" rel="noopener" style="font-weight:600;">${d.name} ↗</a></td>
          <td style="color:var(--text-muted);">${d.when}</td>
        </tr>`).join("")}
      </tbody>
    `;
  }
  document.querySelectorAll("#docs-filter-btns .btn").forEach(b => {
    b.addEventListener("click", () => {
      document.querySelectorAll("#docs-filter-btns .btn").forEach(x => x.classList.toggle("active", x === b));
      renderDocs(b.dataset.cat);
    });
  });
  renderDocs("all");
})();
