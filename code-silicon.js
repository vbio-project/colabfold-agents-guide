/* ==========================================================================
   code-silicon.js — Live GPU Architecture Execution Diagram + Line-by-Line
   CUDA Kernel Debugger & Real-Time Diff Line Hardware Analyzer
   ========================================================================== */

(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. SHARED GPU MICRO-ARCHITECTURE DIAGRAM RENDERER (SVG)
     Blocks: HOST, HBM, L2, TMA, SMEM, MBAR, WARP, REGS, SFU, TC
     ------------------------------------------------------------------------ */
  const BLOCKS = {
    HOST: { x: 14,  y: 14,  w: 162, h: 52, title: "HOST / GRAPH",    sub: "Stream · CUDA Graph",    col: "#94a3b8" },
    HBM:  { x: 194, y: 14,  w: 174, h: 52, title: "HBM3 / GDDR7",    sub: "Off-chip 1.8–3.35 TB/s", col: "#38bdf8" },
    L2:   { x: 386, y: 14,  w: 160, h: 52, title: "L2 CACHE",        sub: "50–96 MB · Atomics",     col: "#a78bfa" },
    TMA:  { x: 14,  y: 96,  w: 162, h: 66, title: "TMA / CP.ASYNC",  sub: "Bulk Tensor Copy Eng.",  col: "#38bdf8" },
    SMEM: { x: 194, y: 96,  w: 174, h: 66, title: "SHARED MEM (SMEM)",sub: "99–228 KB · 32 Banks",  col: "#f59e0b" },
    MBAR: { x: 386, y: 96,  w: 160, h: 66, title: "MBARRIER / FENCE",sub: "Async Proxy · bar.cta",  col: "#f43f5e" },
    WARP: { x: 14,  y: 192, w: 162, h: 74, title: "WARP SCHEDULER",  sub: "32-lane Shuffle Xbar",   col: "#10b981" },
    REGS: { x: 194, y: 192, w: 174, h: 74, title: "REGISTER FILE",   sub: "65,536×32b · rQ/rK/rAcc",col: "#10b981" },
    SFU:  { x: 386, y: 192, w: 160, h: 74, title: "ALU / SFU",       sub: "ex2 · HMNMX2 · cvt.fp8", col: "#f59e0b" },
    TC:   { x: 104, y: 292, w: 354, h: 64, title: "TENSOR CORE MATRIX ENGINE (WGMMA / MMA)", sub: "FP8 E4M3 · FP16 · BF16 · INT8 Systolic Array", col: "#a78bfa" }
  };

  function centerOf(id) {
    const b = BLOCKS[id];
    return { x: b.x + b.w / 2, y: b.y + b.h / 2 };
  }

  function renderSiliconDiagram(containerId, spec) {
    const el = document.getElementById(containerId);
    if (!el) return;
    const active = new Set(spec.units || []);
    const flows = spec.flows || []; // [{from, to, label, col}]
    const isDanger = Boolean(spec.danger);

    const W = 560, H = 372;
    let arrowsSvg = "";
    flows.forEach((fl, i) => {
      const a = centerOf(fl.from), b = centerOf(fl.to);
      const col = fl.col || (isDanger ? "#f43f5e" : "#f59e0b");
      // Slight curve so bidirectional arrows don't overlap
      const mx = (a.x + b.x) / 2 + (a.y === b.y ? 0 : (i % 2 === 0 ? 18 : -18));
      const my = (a.y + b.y) / 2 + (a.x === b.x ? 0 : -14);
      arrowsSvg += `
        <path d="M${a.x},${a.y} Q${mx},${my} ${b.x},${b.y}" fill="none" stroke="${col}" stroke-width="3" stroke-dasharray="6,4" marker-end="url(#arr-${containerId}-${i})" opacity="0.95">
          <animate attributeName="stroke-dashoffset" from="20" to="0" dur="0.9s" repeatCount="indefinite"/>
        </path>
        ${fl.label ? `<rect x="${mx - 48}" y="${my - 10}" width="96" height="17" rx="4" fill="var(--bg)" stroke="${col}" stroke-width="1"/>
        <text x="${mx}" y="${my + 2}" text-anchor="middle" fill="${col}" font-size="8.8" font-weight="700" font-family="var(--font-mono)">${fl.label}</text>` : ""}
      `;
    });

    let defs = "<defs>";
    flows.forEach((fl, i) => {
      const col = fl.col || (isDanger ? "#f43f5e" : "#f59e0b");
      defs += `<marker id="arr-${containerId}-${i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M0,1 L9,5 L0,9 z" fill="${col}"/>
      </marker>`;
    });
    defs += "</defs>";

    // SM boundary container
    let blocksSvg = `
      <rect x="6" y="80" width="548" height="284" rx="12" fill="rgba(148,163,184,0.035)" stroke="var(--border-strong)" stroke-dasharray="5,4"/>
      <text x="16" y="92" fill="var(--text-dim)" font-size="8.8" font-weight="700" font-family="var(--font-mono)">INSIDE ONE STREAMING MULTIPROCESSOR (SM)</text>
    `;

    Object.entries(BLOCKS).forEach(([id, b]) => {
      const on = active.has(id);
      const stroke = on ? (isDanger ? "#f43f5e" : b.col) : "var(--border)";
      const fill = on
        ? (isDanger ? "rgba(244,63,94,0.22)" : `${b.col}26`)
        : "var(--bg-elev)";
      blocksSvg += `
        <g opacity="${on ? 1 : 0.48}">
          <rect x="${b.x}" y="${b.y}" width="${b.w}" height="${b.h}" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${on ? 2.4 : 1.1}"/>
          <text x="${b.x + 10}" y="${b.y + 21}" fill="${on ? stroke : "var(--text)"}" font-size="10.4" font-weight="700" font-family="var(--font-mono)">${b.title}</text>
          <text x="${b.x + 10}" y="${b.y + 38}" fill="var(--text-muted)" font-size="9">${b.sub}</text>
          ${on ? `<circle cx="${b.x + b.w - 11}" cy="${b.y + 12}" r="4" fill="${stroke}"><animate attributeName="opacity" values="1;0.3;1" dur="1.1s" repeatCount="indefinite"/></circle>` : ""}
        </g>
      `;
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;">
        ${defs}
        ${blocksSvg}
        ${arrowsSvg}
      </svg>
    `;
  }

  /* ------------------------------------------------------------------------
     2. REAL-TIME CUDA / PTX DIFF-LINE ANALYZER
     Maps ANY line of CUDA/PTX from any commit diff to GPU silicon blocks!
     ------------------------------------------------------------------------ */
  const LINE_RULES = [
    {
      re: /cp\.async\.bulk|tma|CUtensorMap|utmaldg|expect_tx/i,
      tag: "TMA",
      badge: "badge-cyan",
      units: ["HBM", "L2", "TMA", "SMEM", "MBAR"],
      flows: [{ from: "HBM", to: "TMA", label: "Bulk Tensor" }, { from: "TMA", to: "SMEM", label: "Async Fill" }],
      ptx: "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier",
      what: "Dedicated Hopper/Blackwell TMA hardware copies a 2D/3D tile directly from HBM → SMEM without burning warp ALU instructions for address math, signaling the mbarrier when bytes arrive."
    },
    {
      re: /cp\.async\b|cpAsync/i,
      tag: "CP.ASYNC",
      badge: "badge-cyan",
      units: ["HBM", "L2", "TMA", "SMEM"],
      flows: [{ from: "HBM", to: "TMA", label: "16B Line" }, { from: "TMA", to: "SMEM", label: "Bypass Regs" }],
      ptx: "cp.async.cg.shared.global [smem], [gmem], 16",
      what: "Asynchronous global→SMEM copy bypasses the Register File completely so compute warps keep multiplying previous tiles while the next tile streams in."
    },
    {
      re: /fence\.proxy\.async|proxy\.async/i,
      tag: "ASYNC FENCE",
      badge: "badge-rose",
      units: ["SMEM", "MBAR", "TMA"],
      flows: [{ from: "SMEM", to: "MBAR", label: "Order Proxy", col: "#f43f5e" }],
      ptx: "fence.proxy.async.shared::cta",
      what: "Orders generic SMEM reads/writes (LDS/ldmatrix) before the async TMA proxy touches the same SMEM slot—preventing silent tile corruption."
    },
    {
      re: /mbarrier|barWait|barArrive|try_wait|arrive_tx/i,
      tag: "MBARRIER",
      badge: "badge-rose",
      units: ["MBAR", "WARP", "SMEM"],
      flows: [{ from: "WARP", to: "MBAR", label: "Parity Wait/Arr", col: "#f43f5e" }],
      ptx: "mbarrier.try_wait.parity / mbarrier.arrive",
      what: "Phase-flipping hardware barrier inside SMEM synchronizing Producer warpgroups (TMA) and Consumer warpgroups (WGMMA) without stalling the entire CTA."
    },
    {
      re: /barrier\.cta|bar\.sync|__syncthreads|__syncwarp/i,
      tag: "BARRIER",
      badge: "badge-rose",
      units: ["MBAR", "WARP"],
      flows: [{ from: "WARP", to: "MBAR", label: "Named/CTA Sync", col: "#f43f5e" }],
      ptx: "barrier.cta.sync (unaligned) / bar.sync",
      what: "Synchronizes participating warps at a hardware named barrier. Unaligned barrier.cta.sync is mandatory when only a subset of warpgroups (e.g. idle-WG path) hits the barrier!"
    },
    {
      re: /wgmma|tcgen05|mma\.sync|mma168|mma8h|qgmma|igmma/i,
      tag: "TENSOR CORE",
      badge: "badge-violet",
      units: ["SMEM", "REGS", "TC"],
      flows: [{ from: "SMEM", to: "TC", label: "Tile A/B", col: "#a78bfa" }, { from: "TC", to: "REGS", label: "rAcc += A·B", col: "#10b981" }],
      ptx: "wgmma.mma_async.sync.aligned / mma.sync.aligned",
      what: "Fires the 4th/5th-Gen Tensor Core systolic array to multiply a matrix tile directly from SMEM/Registers into warp accumulator registers at peak TFLOPS."
    },
    {
      re: /ldmatrix|ldsm/i,
      tag: "LDMATRIX",
      badge: "badge-amber",
      units: ["SMEM", "REGS", "WARP"],
      flows: [{ from: "SMEM", to: "REGS", label: "4×8×8 Warp Load", col: "#f59e0b" }],
      ptx: "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
      what: "Collective warp instruction loading four 8×8 FP16/BF16 matrices from SMEM straight into Tensor Core register fragments (async relative to mbarrier.arrive!)."
    },
    {
      re: /__shfl|shfl\.sync/i,
      tag: "WARP SHFL",
      badge: "badge-emerald",
      units: ["WARP", "REGS"],
      flows: [{ from: "REGS", to: "WARP", label: "Lane XOR Xbar", col: "#10b981" }, { from: "WARP", to: "REGS", label: "Zero SMEM!", col: "#10b981" }],
      ptx: "shfl.sync.bfly.b32 (warp shuffle crossbar)",
      what: "Exchanges register values directly across the 32 lanes of a warp in 1–2 cycles—used for Hadamard butterflies, fast LayerNorm stats8 reductions, and register transposes without touching SMEM."
    },
    {
      re: /ex2\.approx|__expf|exp2|rsqrtf|__fdividef|tanh\.approx/i,
      tag: "SFU / EXP2",
      badge: "badge-amber",
      units: ["REGS", "SFU"],
      flows: [{ from: "REGS", to: "SFU", label: "Fast Transcend.", col: "#f59e0b" }, { from: "SFU", to: "REGS", label: "Folded Result", col: "#10b981" }],
      ptx: "ex2.approx.f16x2 / rsqrt.approx.f32",
      what: "Executes fast base-2 exponential or reciprocal square root directly on the SM's Special Function Unit (SFU) / packed half2 unit—avoiding slow 30-instruction IEEE software divisions."
    },
    {
      re: /hmax2_nan|HMNMX2|VHMNMX|__habs2|pvOvf|atomicExch|atomicAdd|atomicMax/i,
      tag: "GUARD / ATOMIC",
      badge: "badge-rose",
      units: ["REGS", "SFU", "L2"],
      flows: [{ from: "REGS", to: "SFU", label: "HMNMX2.NAN", col: "#f43f5e" }, { from: "SFU", to: "L2", label: "pvOvf Flag", col: "#f43f5e" }],
      ptx: "HMNMX2.NAN + atom.global.exch",
      what: "Checks accumulator registers for Inf/NaN using NaN-propagating abs-max (zero false positives from finite sums) and flags L2 global memory if an FP32 redo is required."
    },
    {
      re: /e4m3|fp8|cvt\.rn|satfinite|__nv_fp8|E4M3|W8_TRIM|AF3_COV|scale/i,
      tag: "FP8 / QUANT",
      badge: "badge-amber",
      units: ["REGS", "SFU"],
      flows: [{ from: "REGS", to: "SFU", label: "Scale + E4M3", col: "#f59e0b" }, { from: "SFU", to: "REGS", label: "8-bit Packed", col: "#f59e0b" }],
      ptx: "cvt.rn.satfinite.e4m3x2.f16x2",
      what: "Applies block/channel scaling and packs FP16/FP32 values into 8-bit E4M3FN (±448 max, 3 mantissa bits) for 2× Tensor Core throughput & halved memory bandwidth."
    },
    {
      re: /kLow|-8192|-2048|bFold|h2floor|thOff|pv8Th/i,
      tag: "SOFTMAX CLAMP",
      badge: "badge-rose",
      units: ["REGS", "SFU"],
      flows: [{ from: "REGS", to: "SFU", label: "uNew Clamp", col: "#f43f5e" }],
      ptx: "HMAX2 / HFMA2 (folded running-max guard)",
      what: "Clamps running softmax max before folding bFold = -uNew * scale. Too tight (-2048) collapses Boltz-2 head-4 logits (-2344) to l=0; -8192 keeps FP16 ULP ≤ 4 with 0 retries."
    },
    {
      re: /sw32|\^.*<<|swizzle|smem|__shared__|extern __shared__/i,
      tag: "SMEM LAYOUT",
      badge: "badge-amber",
      units: ["SMEM", "REGS"],
      flows: [{ from: "REGS", to: "SMEM", label: "Bank-Free Addr", col: "#f59e0b" }],
      ptx: "STS / LDS with XOR-swizzled 32-bank offset",
      what: "Addresses on-chip Shared Memory (99–228 KB/SM) using XOR bank swizzling or aligned tiles so all 32 warp lanes hit distinct SMEM banks in a single cycle."
    },
    {
      re: /setmaxnreg|launch_bounds|minBlocks|fitBlocks|ptxVersion/i,
      tag: "REG BUDGET",
      badge: "badge-violet",
      units: ["WARP", "REGS"],
      flows: [{ from: "WARP", to: "REGS", label: "Realloc Pool", col: "#a78bfa" }],
      ptx: "setmaxnreg.inc/dec.sync.aligned.u32",
      what: "Dynamically transfers registers from Producer warpgroups (which need few) to Consumer WGMMA warpgroups (which need many)—must stay ≤ 61,440 for 640/768 threads!"
    },
    {
      re: /cudaStreamIsCapturing|cudaGraph|cudaFreeAsync|STREAM|cublasLt|PDL|__ldg|__ldca/i,
      tag: "STREAM / GRAPH",
      badge: "badge-cyan",
      units: ["HOST", "HBM", "L2"],
      flows: [{ from: "HOST", to: "HBM", label: "Graph / Async", col: "#38bdf8" }],
      ptx: "CUDA Driver Graph / PDL / Stream-Ordered Alloc",
      what: "Host-device orchestration: manages CUDA Graph capture safety, stream-ordered memory pools (cudaFreeAsync), cuBLASLt 16B scale alignment, or Hopper PDL launch overlap."
    },
    {
      re: /__hadd2|__hmul2|__hfma2|__hsub2|half2|__bfloat162|float4|uint4/i,
      tag: "VEC / SIMD",
      badge: "badge-emerald",
      units: ["REGS", "SFU"],
      flows: [{ from: "REGS", to: "SFU", label: "Packed 2×FP16", col: "#10b981" }],
      ptx: "HADD2 / HMUL2 / HFMA2 / LDG.E.128 (uint4)",
      what: "Packs two FP16 operations per clock cycle (or 16-byte coalesced uint4 memory transactions) inside the SM vector pipeline and register file."
    }
  ];

  function analyzeCudaLine(line) {
    const clean = (line || "").replace(/^[+-]\s*/, "").trim();
    for (const r of LINE_RULES) {
      if (r.re.test(clean)) return r;
    }
    if (/^(#|if|for|while|return|const |int |float |bool |template|__global__|__device__)/.test(clean)) {
      return {
        tag: "CONTROL / DISPATCH",
        badge: "badge-cyan",
        units: ["HOST", "WARP"],
        flows: [{ from: "HOST", to: "WARP", label: "Tile/Kernel Gate", col: "#38bdf8" }],
        ptx: "Host launcher / Warp control flow",
        what: "Selects kernel specialization, tile geometry, or warp-level branch predicate—determining which physical execution path fires for this sequence length & GPU."
      };
    }
    return {
      tag: "SCALAR / MEM",
      badge: "badge-emerald",
      units: ["REGS", "L2"],
      flows: [{ from: "L2", to: "REGS", label: "Load / Addr", col: "#10b981" }],
      ptx: "Integer address math / Register state",
      what: "Computes tile coordinates, pointer offsets, or scalar loop indices inside warp registers to feed the next memory or Tensor Core instruction."
    };
  }

  /* ------------------------------------------------------------------------
     3. FIVE REAL LINE-BY-LINE CUDA KERNEL WALKTHROUGHS
     ------------------------------------------------------------------------ */
  const KERNEL_WALKTHROUGHS = [
    {
      id: "ctr400s",
      title: "1. Hopper TMA + WGMMA & Idle-WG Barrier Fix",
      meta: "af3/src/ctr400s.cuh · commits b24171e5 & 88d526c2 (Dec 27)",
      summary: "Step through how a 3-warpgroup Hopper triangle-contraction kernel overlaps TMA loads with WGMMA—and the exact 2-commit Dec 27 fix for an idle-WG mbarrier parity deadlock & aligned bar.sync bug.",
      lines: [
        {
          code: "if (wg == 0) { // Dedicated Producer Warpgroup (128 threads)",
          units: ["WARP", "REGS"],
          flows: [{ from: "WARP", to: "REGS", label: "setmaxnreg.dec", col: "#a78bfa" }],
          ptx: "setmaxnreg.dec.sync.aligned.u32 40",
          what: "Warpgroup 0 gives up its extra registers (setmaxnreg.dec) so Consumer Warpgroups 1 & 2 can claim up to 168+ registers each with 0 spills—staying under Hopper's 61,440 CTA pool cap."
        },
        {
          code: "  cp_async_bulk_tensor_2d(smemA[slot], &tmaA, kTile, rowTile, &full[slot]);",
          units: ["HBM", "L2", "TMA", "SMEM", "MBAR"],
          flows: [{ from: "HBM", to: "TMA", label: "2D Tile A" }, { from: "TMA", to: "SMEM", label: "Slot[k%S]" }],
          ptx: "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
          what: "One single thread issues a hardware TMA bulk copy. The TMA engine streams the entire 2D tile from HBM3 into SMEM Slot[slot] autonomously while consumers keep multiplying the previous tile."
        },
        {
          code: "  mbarrier_arrive_expect_tx(&full[slot], TILE_BYTES);",
          units: ["TMA", "MBAR"],
          flows: [{ from: "TMA", to: "MBAR", label: "Expect TX Bytes", col: "#f43f5e" }],
          ptx: "mbarrier.arrive.expect_tx.shared.b64 [full+slot], TILE_BYTES",
          what: "Tells the SMEM mbarrier how many bytes TMA is about to deliver. The instant the last byte lands in SMEM, hardware automatically flips full[slot]'s parity phase bit!"
        },
        {
          code: "} else if (!isTail || wg == owner) { // Active Consumer WG",
          units: ["WARP", "MBAR"],
          flows: [{ from: "WARP", to: "MBAR", label: "Wait full[slot]", col: "#f43f5e" }],
          ptx: "mbarrier.try_wait.parity.shared.b64 [full+slot], phase",
          what: "Consumer Warpgroups sleep cheaply until full[slot] flips parity—guaranteeing the TMA tile is 100% resident in SMEM before Tensor Cores touch it."
        },
        {
          code: "  wgmma_fence_aligned(); wgmma_mma_async_e4m3(rAcc, descA[slot], descB[slot]);",
          units: ["SMEM", "TC", "REGS"],
          flows: [{ from: "SMEM", to: "TC", label: "A & B Descriptors", col: "#a78bfa" }, { from: "TC", to: "REGS", label: "rAcc += A·B", col: "#10b981" }],
          ptx: "wgmma.fence.sync.aligned; wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3",
          what: "All 128 threads in the Consumer WG launch a single massive asynchronous 64×128×32 FP8 matrix multiply directly from SMEM descriptors into register accumulators rAcc."
        },
        {
          code: "  wgmma_commit_group(); wgmma_wait_group<0>();",
          units: ["TC", "REGS"],
          flows: [{ from: "TC", to: "REGS", label: "Commit Accum", col: "#10b981" }],
          ptx: "wgmma.commit_group.sync.aligned; wgmma.wait_group.sync.aligned 0",
          what: "Waits for the Tensor Core systolic pipeline to finish reading SMEM Slot[slot] so it is safe to hand the buffer back to the Producer WG."
        },
        {
          code: "  asm volatile(\"fence.proxy.async.shared::cta;\" ::: \"memory\");",
          units: ["SMEM", "MBAR", "TMA"],
          flows: [{ from: "SMEM", to: "MBAR", label: "Proxy Fence!", col: "#f43f5e" }],
          ptx: "fence.proxy.async.shared::cta",
          what: "CRITICAL HOPPER RULE: Makes any generic SMEM reads visible to the async TMA proxy before arriving on empty[slot]. Omitting this lets TMA overwrite SMEM while reads are still in flight!"
        },
        {
          code: "  if (lane == 0) mbarrier_arrive(&empty[slot]);",
          units: ["MBAR", "TMA"],
          flows: [{ from: "MBAR", to: "TMA", label: "Slot Free!", col: "#10b981" }],
          ptx: "mbarrier.arrive.shared.b64 [empty+slot]",
          what: "Releases SMEM Slot[slot] back to Producer WG 0 so it can immediately prefetch tile k+S from HBM."
        },
        {
          code: "} else { // b24171e5 FIX: Idle-WG path — ONLY lead touches full/empty!",
          units: ["WARP", "MBAR"],
          flows: [{ from: "WARP", to: "MBAR", label: "Lead-Only Wait", col: "#f59e0b" }],
          ptx: "if (tid_in_wg == 0) { barWait(full); barArrive(empty); }",
          what: "Commit b24171e5 fixed a subtle deadlock: previously, a delayed non-lead idle warp could lag past TWO full[] parity flips and hang forever. Now ONLY the WG lead waits/arrives on full/empty!"
        },
        {
          code: "  asm volatile(\"barrier.cta.sync %0, 128;\" :: \"r\"(1 + w)); // 88d526c2 FIX",
          units: ["MBAR", "WARP"],
          flows: [{ from: "WARP", to: "MBAR", label: "Unaligned Named Bar", col: "#10b981" }],
          ptx: "barrier.cta.sync (1 + w), 128   // NOT bar.sync (.aligned)!",
          what: "Commit 88d526c2 (Dec 27) replaced bar.sync (implicitly .aligned, which requires CTA-uniform control per PTX ISA 9.7.14!) with unaligned barrier.cta.sync so the 128 idle-WG threads sync safely."
        }
      ]
    },
    {
      id: "pv8t_klow",
      title: "2. PV8T Softmax + kLow = -8192 + HMNMX2.NAN Guard",
      meta: "af3/src/tok90.cuh & flash90.cuh · VBIO PR #87 & #88 (2.26× Boltz-2 fix)",
      summary: "Line-by-line trace of Hopper software-folded exp2 + FP16-accumulator Flash Attention—showing the exact register-level bug where kLow = -2048.f collapsed Boltz-2 logits (-2344) into 21/21 retries.",
      lines: [
        {
          code: "float mTile = warp_reduce_max(S_row); // peak logit across K-tile",
          units: ["REGS", "WARP"],
          flows: [{ from: "REGS", to: "WARP", label: "shfl_xor max", col: "#10b981" }],
          ptx: "shfl.sync.bfly.b32 + max.f32",
          what: "Computes the row's peak attention score S_ij across the warp via 2-cycle register shuffles. On Boltz-2 diffusion head 4, real valid tiles hit peaks of -2344!"
        },
        {
          code: "half2 uNew = __hmax2(__float2half2_rn(mNew), __float2half2_rn(-8192.f)); // was -2048.f!",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "kLow = -8192.f", col: "#f43f5e" }],
          ptx: "HMAX2 uNew, mNew, -8192.0  (FP16 ULP ≤ 4)",
          what: "PR #87 FIX: Clamping at -2048.f forced uNew = -2048 even when Boltz-2 peak was -2344, making every (S - uNew) ≤ -296! Raising kLow to -8192.f covers 4× deeper logits while keeping FP16 ULP ≤ 4."
        },
        {
          code: "half2 bFold = __hmul2(uNew, kNegScale); // software-folded shift",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "Packed HMUL2", col: "#f59e0b" }],
          ptx: "HMUL2 bFold, uNew, -scale",
          what: "Pre-multiplies the clamped running maximum by the log2(e) scaling factor ONCE per tile so every key inside the inner loop only needs a single fused multiply-add."
        },
        {
          code: "half2 p = ex2_approx_f16x2(__hfma2(sHalf2, kScale, bFold));",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "HFMA2 → EX2.F16x2", col: "#f59e0b" }],
          ptx: "HFMA2 + MUFU.EX2.F16x2 (2 exps per clock!)",
          what: "Computes two base-2 exponentials per instruction in packed FP16! When kLow was -2048 on Boltz-2, every input was < -296 so ex2 returned 0.0 for all keys."
        },
        {
          code: "uint32_t p4 = cvt_e4m3_pack4(p0, p1); // quantize P to FP8 E4M3",
          units: ["REGS", "SFU"],
          flows: [{ from: "SFU", to: "REGS", label: "4×E4M3 → 32b", col: "#f59e0b" }],
          ptx: "cvt.rn.satfinite.e4m3x2.f16x2 (×2)",
          what: "Packs four FP16 softmax weights into one 32-bit register of four 8-bit E4M3 numbers—halving operand width for the P·Vᵀ Tensor Core multiply."
        },
        {
          code: "wgmma_pv8t_f16acc(rO_f16, p4, descV_e4m3); // FP8×FP8 → FP16 accum!",
          units: ["REGS", "SMEM", "TC"],
          flows: [{ from: "REGS", to: "TC", label: "P (E4M3)", col: "#a78bfa" }, { from: "SMEM", to: "TC", label: "Vᵀ (E4M3)", col: "#f59e0b" }, { from: "TC", to: "REGS", label: "rO (FP16)", col: "#10b981" }],
          ptx: "wgmma.mma_async.m64n128k32.f16.e4m3.e4m3",
          what: "Uses FP16 accumulators instead of FP32 inside Tensor Cores—unlocking 2× higher peak throughput on Hopper, but capping max accumulator magnitude at 65,504."
        },
        {
          code: "half2 mx = __hmax2_nan(__habs2(rO0), __habs2(rO1)); // PR #88: NOT __hadd2!",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "4× HMNMX2.NAN", col: "#10b981" }],
          ptx: "HMNMX2.NAN mx, |rO0|, |rO1|  (fuses |x| modifier!)",
          what: "PR #88 FIX: Earlier __hadd2 summed finite rO + large l[side] (31k–46k at N≥1400), falsely overflowing 65,504! HMNMX2.NAN costs the exact same 4 instructions and trips ONLY on real ±Inf/NaN."
        },
        {
          code: "if (!isfinite(mx) || l <= 0.f) atomicExch(p.pvOvf, 1u); // retry guard",
          units: ["SFU", "L2", "HBM"],
          flows: [{ from: "SFU", to: "L2", label: "atomicExch", col: "#f43f5e" }],
          ptx: "atom.global.exch.b32 [pvOvf], 1",
          what: "If FP16 overflowed OR l collapsed to 0, atomically sets p.pvOvf in L2 so the host transparently retries in safe FP32. With kLow=-8192 & HMNMX2.NAN: 0/21 retries!"
        }
      ]
    },
    {
      id: "hadamard8",
      title: "3. 8-Ch Hadamard Butterfly Before FP8 (C242 / C244)",
      meta: "af3/src/diffusion.cuh · commits f1944fd0 & b03d1c9f (+0.0256 ligand lDDT)",
      summary: "See how just 12 half2 add/subs and 4 warp lane swaps rotate an outlier spike (19.4 vs 0.31 median) evenly across 8 lanes inside registers—rescuing FP8 accuracy at +0.01% wall time.",
      lines: [
        {
          code: "half2 v = load_half2(x_row + lane * 2); // 1 outlier ch = 19.4, rest ~0.31",
          units: ["SMEM", "REGS"],
          flows: [{ from: "SMEM", to: "REGS", label: "half2 Load", col: "#38bdf8" }],
          ptx: "LDS.32 v, [smem + lane*4]",
          what: "Loads two adjacent activation channels into a single 32-bit register per thread. Without rotation, channel 0 (19.4) hogs the entire E4M3 dynamic range."
        },
        {
          code: "// Stage 1 (in-register): pair add/sub inside each half2",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "x0±x1 (HADD2)", col: "#10b981" }],
          ptx: "HADD2 / HSUB2 (0 memory, 0 shuffle)",
          what: "Combines the low and high FP16 halves inside each thread's own register into (a+b, a-b)—first stage of the 8-point Walsh-Hadamard butterfly."
        },
        {
          code: "half2 p1 = __shfl_xor_sync(0xffffffff, v, 1); v = (lane & 1) ? (p1 - v) : (v + p1);",
          units: ["REGS", "WARP", "SFU"],
          flows: [{ from: "REGS", to: "WARP", label: "XOR lane^1", col: "#10b981" }, { from: "WARP", to: "SFU", label: "Butterfly ±", col: "#f59e0b" }],
          ptx: "SHFL.SYNC.BFLY lane^1 + HADD2/HSUB2",
          what: "Stage 2: Exchanges registers between adjacent lanes (0↔1, 2↔3) across the warp crossbar in 2 cycles—spreading the outlier across 4 channels."
        },
        {
          code: "half2 p2 = __shfl_xor_sync(0xffffffff, v, 2); v = (lane & 2) ? (p2 - v) : (v + p2);",
          units: ["REGS", "WARP", "SFU"],
          flows: [{ from: "REGS", to: "WARP", label: "XOR lane^2", col: "#10b981" }, { from: "WARP", to: "SFU", label: "Butterfly ±", col: "#f59e0b" }],
          ptx: "SHFL.SYNC.BFLY lane^2 + HADD2/HSUB2",
          what: "Stage 3: Exchanges across stride-2 lanes (0↔2, 1↔3). Now the 19.4 spike is evenly distributed as ~6.8 across all 8 channels—an exact orthogonal transform!"
        },
        {
          code: "v = __hmul2(v, kInvSqrt8_x_Scale); // fold 1/sqrt(8) into quant scale",
          units: ["REGS", "SFU"],
          flows: [{ from: "REGS", to: "SFU", label: "Free Scale Fold", col: "#f59e0b" }],
          ptx: "HMUL2 v, v, scale_fused",
          what: "Normalization factor 1/√8 is folded directly into the FP8 block scale & offline rotated weights (MᵀW/2)—zero extra runtime multiplications!"
        },
        {
          code: "uint16_t e8 = cvt_e4m3x2_satfinite(v); // all 8 channels keep full 3-bit precision",
          units: ["REGS", "SFU"],
          flows: [{ from: "SFU", to: "REGS", label: "Balanced E4M3", col: "#10b981" }],
          ptx: "cvt.rn.satfinite.e4m3x2.f16x2",
          what: "Quantizes the balanced channels into E4M3. Small channels no longer underflow to zero, lifting ligand lDDT by +0.0256 across 13/13 crystal complexes!"
        }
      ]
    },
    {
      id: "glu80",
      title: "4. Ampere 5-Stage XOR-Swizzled glu80 (6eef4c2c)",
      meta: "af3/src/glu80.cuh · commit 6eef4c2c (−4.5% Mol-1 on A100, bit-exact)",
      summary: "How Ampere sm_80 (no TMA, no FP8) achieves 0 SMEM bank conflicts and fits 5 cp.async stages inside 80 KB by replacing +8 padding with a 3-op XOR address formula.",
      lines: [
        {
          code: "__device__ int sw32(int row, int c8) { return row*32 + (c8 ^ (((row>>1)&3)<<3)); }",
          units: ["REGS", "SMEM"],
          flows: [{ from: "REGS", to: "SMEM", label: "XOR Bank Map", col: "#10b981" }],
          ptx: "LOP3 / SHF integer address swizzle (0 extra bytes!)",
          what: "Eliminates LDS = BK + 8 padding completely! XOR-ing column bits with (row>>1)&3 guarantees every column load hits distinct SMEM banks while keeping tile size exact (fitting 5 stages in 80 KB)."
        },
        {
          code: "cp_async_cg_16B(&smem[stage][sw32(r, c8)], gmemPtr + k*stride); // hoisted addr",
          units: ["HBM", "L2", "TMA", "SMEM"],
          flows: [{ from: "HBM", to: "TMA", label: "16B cp.async", col: "#38bdf8" }, { from: "TMA", to: "SMEM", label: "Stage[0..4]", col: "#f59e0b" }],
          ptx: "cp.async.cg.shared.global [smem], [gmem], 16",
          what: "Streams 16-byte global tiles directly into one of 5 circular SMEM ring-buffer stages without touching L1 or registers, using hoisted thread-invariant addresses."
        },
        {
          code: "cp_async_commit_group(); cp_async_wait_group<3>(); __syncthreads();",
          units: ["TMA", "MBAR"],
          flows: [{ from: "TMA", to: "MBAR", label: "Keep 3 In-Flight", col: "#f43f5e" }],
          ptx: "cp.async.commit_group; cp.async.wait_group 3; bar.sync 0",
          what: "Deep 5-stage pipelining: waits ONLY for the oldest copy while up to 3 newer tiles remain in-flight from HBM2e, completely hiding ~400-cycle DRAM latency!"
        },
        {
          code: "ldmatrix_x4(rA, &smem[readStage][sw32(mRow, kCol)]); // 0 bank conflicts!",
          units: ["SMEM", "REGS"],
          flows: [{ from: "SMEM", to: "REGS", label: "1-Cycle Conflict-Free", col: "#10b981" }],
          ptx: "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
          what: "Reads four 8×8 fragments out of swizzled SMEM in a SINGLE cycle with 0 bank-conflict replays—something impossible without either XOR swizzle or memory-wasting padding."
        },
        {
          code: "mma_m16n8k16_f32_f16(rAccUp, rA, rB_up); mma_m16n8k16_f32_f16(rAccGate, rA, rB_gate);",
          units: ["REGS", "TC"],
          flows: [{ from: "REGS", to: "TC", label: "A·W_up & A·W_gate", col: "#a78bfa" }, { from: "TC", to: "REGS", label: "FP32 Accum", col: "#10b981" }],
          ptx: "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32",
          what: "Reuses the exact same activation tile rA in registers for BOTH the SwiGLU Up and Gate projections—halving activation reads while accumulating in exact FP32."
        },
        {
          code: "float out = rAccUp * (rAccGate / (1.f + __expf(-rAccGate))); // fused SwiGLU",
          units: ["REGS", "SFU", "HBM"],
          flows: [{ from: "REGS", to: "SFU", label: "SiLU·Up Epilogue", col: "#f59e0b" }, { from: "SFU", to: "HBM", label: "1× Store Only", col: "#38bdf8" }],
          ptx: "MUFU.EX2 + FADD + MUFU.RCP + FMUL + STG.E.128",
          what: "Computes SiLU(gate) * up right in registers before writing out once—deleting two giant intermediate HBM tensors!"
        }
      ]
    },
    {
      id: "pair_fuse256",
      title: "5. Blackwell sm_120 Cross-Op C=256 Pair Fusion (e0b22a5a)",
      meta: "af3/src/pair_fuse256.cuh · 96 KB ≤ 99 KB sm_120 SMEM (−31.7% Protenix-2!)",
      summary: "Why Blackwell RTX PRO 6000's 99 KB SMEM ceiling demanded an 8-warp, 128-reg, 0-spill fused kernel that keeps a 1.39 GB [N, N, 256] tensor completely off HBM between TriOut and TriIn.",
      lines: [
        {
          code: "__launch_bounds__(256, 1) // 8 warps, 128 regs, 96 KB SMEM (0 spills on sm_120!)",
          units: ["WARP", "SMEM", "REGS"],
          flows: [{ from: "WARP", to: "SMEM", label: "96 KB ≤ 99 KB!", col: "#38bdf8" }],
          ptx: ".reqntid 256 / opt-in 96 KB SMEM (sm_120 ceiling = 99 KB)",
          what: "Carefully budgeted to 96 KB SMEM and 128 regs/thread on RTX PRO 6000 (sm_120)—avoiding the 16B register-spill cliff that regressed Protenix-2 by +33% when minBlocks=4 was forced!"
        },
        {
          code: "// Stage 1: Compute TriOut contraction in-register (FP8/FP16 MMA)",
          units: ["HBM", "SMEM", "TC", "REGS"],
          flows: [{ from: "SMEM", to: "TC", label: "TriOut MMA", col: "#a78bfa" }, { from: "TC", to: "REGS", label: "rPair[256]", col: "#10b981" }],
          ptx: "mma.sync.aligned.m16n8k32.f32.e4m3.e4m3",
          what: "Computes the C=256 outgoing triangle multiplicative update. Normally, stock colabfold-cuda would now write a massive [N, N, 256] (~1.39 GB at N=1650) tensor back out to GDDR7!"
        },
        {
          code: "smem_t2[row][col] = __float2half(rPair); __syncthreads(); // in-SMEM handoff!",
          units: ["REGS", "SMEM", "MBAR"],
          flows: [{ from: "REGS", to: "SMEM", label: "Keep On-Chip!", col: "#10b981" }],
          ptx: "STS.16 [smem_t2] + bar.sync (ZERO HBM TRAFFIC!)",
          what: "Stays 100% on-chip! Stores t2 as half inside the 96 KB SMEM scratchpad for a race-free transposed handoff directly to the next stage—saving 1.39 GB write + 1.39 GB read!"
        },
        {
          code: "// Stage 2: Read transposed t2 from SMEM straight into TriIn + TriAttn bias",
          units: ["SMEM", "TC", "REGS"],
          flows: [{ from: "SMEM", to: "TC", label: "Direct TriIn", col: "#f59e0b" }, { from: "TC", to: "REGS", label: "Updated Pair", col: "#10b981" }],
          ptx: "ldmatrix.trans + mma.sync (TriIn fused)",
          what: "Immediately consumes the transposed on-chip tile for incoming triangle projection and emits pre-scaled E4M3/FP16 attention bias—cutting Protenix-2 dimer825 by −976 ms (−31.7% vs stock)!"
        }
      ]
    }
  ];

  function initKernelDebugger() {
    const tabsEl = document.getElementById("kdbg-tabs");
    const codeEl = document.getElementById("kdbg-code");
    const traceEl = document.getElementById("kdbg-trace");
    const metaEl = document.getElementById("kdbg-meta");
    const prevBtn = document.getElementById("kdbg-prev");
    const nextBtn = document.getElementById("kdbg-next");
    const playBtn = document.getElementById("kdbg-play");
    if (!tabsEl || !codeEl) return;

    let activeKernel = 0;
    let activeLine = 0;
    let timer = null;

    function renderTabs() {
      tabsEl.innerHTML = KERNEL_WALKTHROUGHS.map((k, i) => `
        <button class="btn ${i === activeKernel ? "amber active" : ""}" data-ki="${i}">${k.title}</button>
      `).join("");
      tabsEl.querySelectorAll(".btn").forEach((b) => {
        b.addEventListener("click", () => {
          stopAuto();
          activeKernel = +b.dataset.ki;
          activeLine = 0;
          render();
        });
      });
    }

    function stopAuto() {
      if (timer) { clearInterval(timer); timer = null; }
      if (playBtn) playBtn.textContent = "▶ Auto-Step";
    }

    function render() {
      renderTabs();
      const k = KERNEL_WALKTHROUGHS[activeKernel];
      const step = k.lines[activeLine];

      metaEl.innerHTML = `<strong>${k.meta}</strong> — ${k.summary}`;

      codeEl.innerHTML = k.lines.map((ln, idx) => `
        <div class="code-step-line ${idx === activeLine ? "active" : ""}" data-li="${idx}">
          <span class="code-ln">${String(idx + 1).padStart(2, "0")}</span>
          <span class="code-txt">${escapeHtml(ln.code)}</span>
        </div>
      `).join("");

      codeEl.querySelectorAll(".code-step-line").forEach((row) => {
        row.addEventListener("click", () => {
          stopAuto();
          activeLine = +row.dataset.li;
          render();
        });
      });

      renderSiliconDiagram("kdbg-silicon-svg", step);

      traceEl.innerHTML = `
        <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.45rem;">
          <span class="badge badge-amber">Line ${activeLine + 1} / ${k.lines.length}</span>
          <span class="mono" style="font-size:0.76rem; color:var(--cyan);">Active Silicon: ${step.units.join(" → ")}</span>
        </div>
        <div class="mono" style="font-size:0.78rem; background:var(--bg-code); padding:0.45rem 0.65rem; border-radius:6px; border:1px solid var(--border); margin-bottom:0.55rem; color:var(--violet);">
          PTX / SASS: ${escapeHtml(step.ptx)}
        </div>
        <div style="font-size:0.88rem; line-height:1.55;">${step.what}</div>
      `;
    }

    prevBtn.addEventListener("click", () => {
      stopAuto();
      const n = KERNEL_WALKTHROUGHS[activeKernel].lines.length;
      activeLine = (activeLine - 1 + n) % n;
      render();
    });
    nextBtn.addEventListener("click", () => {
      stopAuto();
      const n = KERNEL_WALKTHROUGHS[activeKernel].lines.length;
      activeLine = (activeLine + 1) % n;
      render();
    });
    playBtn.addEventListener("click", () => {
      if (timer) {
        stopAuto();
      } else {
        playBtn.textContent = "⏸ Stop Auto-Step";
        timer = setInterval(() => {
          const n = KERNEL_WALKTHROUGHS[activeKernel].lines.length;
          activeLine = (activeLine + 1) % n;
          render();
        }, 2100);
      }
    });

    render();
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  window.SiliconDebugger = {
    renderSiliconDiagram,
    analyzeCudaLine,
    initKernelDebugger
  };
})();
