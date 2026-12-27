/* ==========================================================================
   gpu-viz.js — Interactive GPU Silicon, Pipeline Simulator, & Precision Labs
   ========================================================================== */

(function () {
  "use strict";

  /* ------------------------------------------------------------------------
     1. GPU ARCHITECTURE BLUEPRINT (H100 vs RTX PRO 6000 vs L40S vs A100)
     ------------------------------------------------------------------------ */
  const GPU_SPECS = {
    h100: {
      name: "NVIDIA H100 SXM",
      arch: "Hopper · sm_90a",
      sms: 132,
      smemKB: 228,
      regsPerSM: 65536,
      hbmBW: 3350,
      vram: "80 GB HBM3",
      tdp: "700 W",
      tc: "4th-Gen Tensor Cores (WGMMA + TMA)",
      accent: "#a78bfa",
      fp8Peak: "1,979 TFLOPS (dense)",
      k42Blk: 5,
      k59Blk: 3,
      headline: "The 228 KB SMEM King — Built for Warp-Group Specialization & TMA",
      notes: [
        "<strong>228 KB SMEM/SM</strong> allows 2-tile double-buffered WGMMA + weight-resident SMEM (<code>glu90res</code>, <code>mix_wres192</code>) without crushing occupancy.",
        "<strong>TMA (<code>cp.async.bulk.tensor</code>)</strong> offloads multidimensional tile addressing to dedicated hardware, freeing producer warps.",
        "<strong>Hardware Trap:</strong> <code>setmaxnreg.inc</code> pool caps at <code>61,440</code> (not 65,536) for 640/768 threads — exceeding it deadlocks silicon. Also, a hardcoded <code>sms == 114</code> gate once locked 132-SM H100 SXM out of 256-ch kernels!",
        "<strong>FP8 vs INT8 physics:</strong> Above <code>K ≈ 1,000</code>, <code>IGMMA.s32.s8.s8</code> beats <code>QGMMA.e4m3</code> by +12% TOPS (and avoids Hopper E4M3's ~14-bit one-signed truncation drift)."
      ]
    },
    rtxpro: {
      name: "NVIDIA RTX PRO 6000 Blackwell",
      arch: "Blackwell · sm_120",
      sms: 188,
      smemKB: 99,
      regsPerSM: 65536,
      hbmBW: 1792,
      vram: "96 GB GDDR7",
      tdp: "600 W",
      tc: "5th-Gen Tensor Cores (MMA FP8/FP4 + TMA)",
      accent: "#38bdf8",
      fp8Peak: "High-SM Workstation/Server",
      k42Blk: 2,
      k59Blk: 1,
      headline: "188 SMs, Huge 96 GB VRAM — But 99 KB SMEM/SM Demands ≤48 KB Kernels",
      notes: [
        "<strong>The 99 KB SMEM Wall:</strong> Unlike Hopper (228 KB), <code>sm_120</code> exposes ~99 KB opt-in SMEM/SM. A 59 KB kernel fits only <strong>1 block/SM</strong>, whereas a 42–48 KB kernel (<code>pairTransition8hK</code> 32 KB, <code>flash8hSm12K</code> 48 KB) fits <strong>2 blocks/SM (16 warps/SM)</strong>!",
        "<strong>Register Spill Cliff:</strong> Forcing <code>minBlocks=4</code> in <code>flashGrid2R&lt;32&gt;</code> squeezed registers to 128 and spilled 16 B (regressing Protenix-2 from <code>327 → 435 ms</code>). Clamping to 2–3 blk/SM restored 0 spills.",
        "<strong>Cross-Op <code>C=256</code> Fusion (<code>pair_fuse256.cuh</code>):</strong> Fits in 96 KB ≤ 99 KB with 0 spills, deleting a 1.39 GB <code>[N,N,256]</code> HBM round-trip at N=1650 (−31.7% Protenix-2!).",
        "<strong>Selective FP8:</strong> Conditioning <code>wRaw</code> in FP8 while keeping <code>wNorm</code> in FP16 preserves ligand bond geometry (<code>0.0476 Å</code> vs <code>0.0469 Å</code> FP32)."
      ]
    },
    l40s: {
      name: "NVIDIA L40S",
      arch: "Ada Lovelace · sm_89",
      sms: 142,
      smemKB: 100,
      regsPerSM: 65536,
      hbmBW: 864,
      vram: "48 GB GDDR6",
      tdp: "350 W",
      tc: "4th-Gen Tensor Cores (MMA FP8, no TMA/WGMMA)",
      accent: "#f59e0b",
      fp8Peak: "733 TFLOPS FP8",
      k42Blk: 2,
      k59Blk: 1,
      headline: "No TMA, 100 KB SMEM, 864 GB/s Bandwidth — Every Saved Byte Counts",
      notes: [
        "<strong>Memory-Bandwidth Starved:</strong> At 864 GB/s (¼ of H100 SXM's HBM3), Ada lives or dies by eliminating HBM round-trips and fusing LayerNorm + bias pack (<code>lnNormHeadsK</code>).",
        "<strong>100 KB SMEM Rule:</strong> Shares the same ≤48 KB dual-block sweet spot as Blackwell <code>sm_120</code> — 1-tile 4-warp 42 KB beats 2-tile 59 KB.",
        "<strong>Stock Baseline Trap (MAIZE):</strong> Stock already enables FP8 on Ada! Comparing 16-bit candidate against stock defaults looks like <code>0.91×</code> until you match `--no-fp8` on both sides (<code>1.05×</code>).",
        "<strong>VRAM Lifesaver:</strong> Windowed conditioning (<code>AF3_PRE_G_WIN=4</code>) cut 800-token peak VRAM from <code>41,103 → 8,015 MiB</code>, and fixing <code>cudaFree → cudaFreeAsync</code> recovered <code>7.4 GB</code> on OpenDDE."
      ]
    },
    a100: {
      name: "NVIDIA A100 SXM",
      arch: "Ampere · sm_80",
      sms: 108,
      smemKB: 164,
      regsPerSM: 65536,
      hbmBW: 2039,
      vram: "80 GB HBM2e",
      tdp: "400 W",
      tc: "3rd-Gen Tensor Cores (TF32/BF16/FP16/INT8, no FP8)",
      accent: "#10b981",
      fp8Peak: "624 TOPS INT8 / 312 TFLOPS BF16",
      k42Blk: 3,
      k59Blk: 2,
      headline: "No Hardware FP8 — Wins Come From INT8 MMA, XOR Swizzling & Async Copy",
      notes: [
        "<strong>5-Stage XOR-Swizzled <code>glu80</code> (<code>6eef4c2c</code>):</strong> Replaces +8 column padding with XOR bank swizzling <code>row*32 + (c8 ^ (((row&gt;&gt;1)&amp;3)&lt;&lt;3))</code>, fitting 5 <code>cp.async</code> stages in 80 KB with <strong>0 bank conflicts</strong> (−4.5% Mol-1!).",
        "<strong>INT8 Accumulator Trap:</strong> Fast 22-bit INT32→FP32 conversion shortcuts silently corrupt columns past <code>C &gt; 256</code> (sums exceed 2²²). Must use full <code>__int2float_rn</code>.",
        "<strong>Register-Shuffle Transpose:</strong> 2-step <code>__shfl_xor_sync</code> in <code>triangleOutK</code> packs coalesced 16-byte <code>uint4</code> stores with 100% SHA-256 bit-exactness.",
        "<strong>164 KB SMEM/SM:</strong> Comfortable middle ground between Ada/Blackwell (100 KB) and Hopper (228 KB)."
      ]
    }
  };

  function renderGpuArch(key) {
    const g = GPU_SPECS[key] || GPU_SPECS.h100;
    const svgBox = document.getElementById("gpu-die-svg");
    const detailsBox = document.getElementById("gpu-arch-details");
    if (!svgBox || !detailsBox) return;

    // Build SM mini-grid (up to 188 SMs in a 16-col grid)
    const cols = 16;
    const cellW = 14, cellH = 10, gap = 3;
    let smRects = "";
    for (let i = 0; i < 192; i++) {
      const r = Math.floor(i / cols);
      const c = i % cols;
      const active = i < g.sms;
      const x = 18 + c * (cellW + gap);
      const y = 44 + r * (cellH + gap);
      smRects += `<rect x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="2" fill="${active ? g.accent : "rgba(148,163,184,0.12)"}" opacity="${active ? (0.45 + (i % 4) * 0.14).toFixed(2) : 0.35}" />`;
    }

    // SMEM fill scale relative to 228 KB max
    const smemPct = Math.round((g.smemKB / 228) * 100);
    const blk42Width = Math.round((42 / 228) * 230);
    const blk59Width = Math.round((59 / 228) * 230);
    const smemBarW = Math.round((g.smemKB / 228) * 230);

    let blk42Boxes = "";
    for (let i = 0; i < g.k42Blk; i++) {
      blk42Boxes += `<rect x="${316 + i * (blk42Width + 2)}" y="116" width="${blk42Width - 1}" height="18" rx="3" fill="#10b981" opacity="0.85"/>`;
    }
    let blk59Boxes = "";
    for (let i = 0; i < g.k59Blk; i++) {
      blk59Boxes += `<rect x="${316 + i * (blk59Width + 2)}" y="144" width="${blk59Width - 1}" height="18" rx="3" fill="${g.k59Blk === 1 ? "#f43f5e" : "#f59e0b"}" opacity="0.85"/>`;
    }

    svgBox.innerHTML = `
      <svg viewBox="0 0 580 330" role="img" aria-label="${g.name} Architecture Diagram">
        <defs>
          <linearGradient id="dieBg" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="rgba(148,163,184,0.08)"/>
            <stop offset="100%" stop-color="rgba(148,163,184,0.02)"/>
          </linearGradient>
        </defs>
        <!-- Die Frame -->
        <rect x="6" y="6" width="286" height="250" rx="12" fill="url(#dieBg)" stroke="${g.accent}" stroke-opacity="0.45" stroke-width="1.5"/>
        <text x="18" y="28" fill="currentColor" font-size="12" font-weight="700" font-family="var(--font-mono)">${g.name} · ${g.sms} SMs</text>
        ${smRects}
        <text x="18" y="242" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">VRAM: ${g.vram} · BW: ${g.hbmBW} GB/s</text>

        <!-- HBM / Memory Bus Bar -->
        <rect x="6" y="268" width="568" height="52" rx="10" fill="rgba(56,189,248,0.08)" stroke="rgba(56,189,248,0.35)" stroke-width="1.2"/>
        <text x="20" y="289" fill="#38bdf8" font-size="11.5" font-weight="700" font-family="var(--font-mono)">OFF-CHIP MEMORY BUS (${g.vram} @ ${g.hbmBW.toLocaleString()} GB/s)</text>
        <text x="20" y="308" fill="var(--text-muted)" font-size="10.5">Every unfused [N, N, 256] pair tensor (1.39 GB at N=1650) crosses this bottleneck twice (write + read).</text>

        <!-- Zoomed Single SM Anatomy -->
        <rect x="304" y="6" width="270" height="250" rx="12" fill="url(#dieBg)" stroke="var(--border-strong)" stroke-width="1.2"/>
        <text x="316" y="28" fill="currentColor" font-size="12" font-weight="700" font-family="var(--font-mono)">ZOOM: INSIDE 1 SM (${g.arch})</text>

        <!-- SMEM Capacity Ceiling -->
        <text x="316" y="54" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">Shared Memory Ceiling: <tspan fill="${g.accent}" font-weight="700">${g.smemKB} KB / SM</tspan> (${smemPct}% of H100)</text>
        <rect x="316" y="62" width="230" height="14" rx="4" fill="rgba(148,163,184,0.12)" stroke="var(--border)"/>
        <rect x="316" y="62" width="${smemBarW}" height="14" rx="4" fill="${g.accent}" opacity="0.85"/>
        <line x1="${316 + smemBarW}" y1="58" x2="${316 + smemBarW}" y2="168" stroke="${g.accent}" stroke-dasharray="3,3" stroke-width="1.2"/>

        <!-- Occupancy comparison bars -->
        <text x="316" y="108" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">42 KB 1-tile kernel → <tspan fill="#10b981" font-weight="700">${g.k42Blk} blk/SM</tspan></text>
        ${blk42Boxes}
        <text x="316" y="140" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">59 KB 2-tile kernel → <tspan fill="${g.k59Blk === 1 ? "#f43f5e" : "#f59e0b"}" font-weight="700">${g.k59Blk} blk/SM${g.k59Blk === 1 ? " (50% stall!)" : ""}</tspan></text>
        ${blk59Boxes}

        <!-- Register File Box -->
        <rect x="316" y="178" width="244" height="34" rx="6" fill="rgba(245,158,11,0.10)" stroke="rgba(245,158,11,0.35)"/>
        <text x="325" y="193" fill="#f59e0b" font-size="10.2" font-weight="700" font-family="var(--font-mono)">Register File: 65,536 × 32-bit / SM</text>
        <text x="325" y="206" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">setmaxnreg safe cap: 61,440 (640/768 thd)</text>

        <!-- Tensor Cores Box -->
        <rect x="316" y="218" width="244" height="28" rx="6" fill="rgba(167,139,250,0.10)" stroke="rgba(167,139,250,0.35)"/>
        <text x="325" y="236" fill="currentColor" font-size="10" font-weight="600" font-family="var(--font-mono)">${g.tc}</text>
      </svg>
    `;

    detailsBox.innerHTML = `
      <div style="display:flex; align-items:center; justify-content:space-between; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.65rem;">
        <span class="badge badge-violet">${g.arch}</span>
        <span class="badge badge-cyan">${g.tdp} · ${g.fp8Peak}</span>
      </div>
      <h4 style="margin:0 0 0.75rem; font-size:1.05rem;">${g.headline}</h4>
      <div class="spec-row">
        <div class="spec-head"><span>SMEM / SM (On-Chip Scratchpad)</span><strong class="mono">${g.smemKB} KB</strong></div>
        <div class="spec-bar-track"><div class="spec-bar-fill" style="width:${(g.smemKB / 228) * 100}%; background:${g.accent};"></div></div>
      </div>
      <div class="spec-row">
        <div class="spec-head"><span>Off-Chip Memory Bandwidth</span><strong class="mono">${g.hbmBW.toLocaleString()} GB/s</strong></div>
        <div class="spec-bar-track"><div class="spec-bar-fill" style="width:${(g.hbmBW / 3350) * 100}%; background:var(--cyan);"></div></div>
      </div>
      <div class="spec-row">
        <div class="spec-head"><span>Streaming Multiprocessors (SMs)</span><strong class="mono">${g.sms} SMs</strong></div>
        <div class="spec-bar-track"><div class="spec-bar-fill" style="width:${(g.sms / 188) * 100}%; background:var(--emerald);"></div></div>
      </div>
      <ul style="margin:0.85rem 0 0; padding-left:1.15rem; font-size:0.87rem; color:var(--text-muted); display:flex; flex-direction:column; gap:0.45rem;">
        ${g.notes.map((n) => `<li>${n}</li>`).join("")}
      </ul>
    `;
  }

  /* ------------------------------------------------------------------------
     2. ANIMATED 60-FPS GPU KERNEL DATAFLOW SIMULATOR
     ------------------------------------------------------------------------ */
  function initPipelineSim() {
    const canvas = document.getElementById("gpu-pipeline-canvas");
    const captionEl = document.getElementById("sim-caption");
    const hazardBtn = document.getElementById("sim-hazard-btn");
    const playBtn = document.getElementById("sim-play-btn");
    if (!canvas || !captionEl) return;

    const ctx = canvas.getContext("2d");
    let simMode = "fusion"; // fusion | tma | graphs
    let variant = "opt"; // stock | opt
    let injectHazard = false;
    let playing = true;
    let t = 0;

    function updateCaption() {
      hazardBtn.style.display = simMode === "tma" && variant === "opt" ? "inline-flex" : "none";
      if (simMode === "fusion") {
        if (variant === "stock") {
          captionEl.className = "callout rose";
          captionEl.innerHTML =
            "<strong>Stock Unfused Path:</strong> <code>TriOut</code> writes the full <code>[N, N, 256]</code> pair tensor (~1.39 GB at N=1650) all the way out to HBM, then <code>TriIn</code> and <code>flash90</code> drag it right back in! Worse, mismatched <code>biasT</code> predicates forced uncoalesced 2-byte strided writes (~2.8 KB apart). Tensor Cores starve waiting on HBM.";
        } else {
          captionEl.className = "callout emerald";
          captionEl.innerHTML =
            "<strong>Optimized Fused Path (<code>goutgGin90 ↔ flash90</code> &amp; <code>pair_fuse256.cuh</code>):</strong> Producer tiles stay on-chip in SMEM/registers and hand off directly in the consumer’s exact transposed layout—cutting Protenix-2 by <strong>−31.7% (−976 ms)</strong> on Blackwell and eliminating strided <code>biasT</code> scatters bit-identically on Hopper.";
        }
      } else if (simMode === "tma") {
        if (variant === "stock") {
          captionEl.className = "callout rose";
          captionEl.innerHTML =
            "<strong>Synchronous Tile Loop:</strong> Every warp alternates between issuing memory loads, stalling at <code>__syncthreads()</code> until bytes arrive from HBM/L2, and finally computing MMA. Half the clock cycles are wasted as pipeline bubbles.";
        } else if (injectHazard) {
          captionEl.className = "callout rose";
          captionEl.innerHTML =
            "<strong>⚠ Missing <code>fence.proxy.async.shared::cta</code> Bug (<code>b6d90b09</code> / <code>291da308</code>):</strong> <code>ldmatrix</code> executes asynchronously relative to <code>mbarrier.arrive</code>! Without the async-proxy fence, TMA begins refilling SMEM Slot 0 while consumer warps are still reading it—silently corrupting tiles!";
        } else {
          captionEl.className = "callout emerald";
          captionEl.innerHTML =
            "<strong>Hopper Warp-Group Specialization (<code>3-WG SEP_PROD</code>):</strong> Dedicated Producer WG fires async <code>cp.async.bulk.tensor</code> (TMA) into Slot 1 while Consumer WGs run <code>WGMMA</code> on Slot 0—guarded by <code>fence.proxy.async.shared::cta</code> before <code>mbarrier.arrive</code> for zero stalls and zero race conditions.";
        }
      } else {
        if (variant === "stock") {
          captionEl.className = "callout rose";
          captionEl.innerHTML =
            "<strong>Un-graphed / Streaming Weights (or running with <code>--stages</code>):</strong> The CPU pays microsecond launch gaps between hundreds of small kernels (disabling CUDA Graph replay!), and projection kernels re-stream the same weight matrices from HBM on every token strip.";
        } else {
          captionEl.className = "callout emerald";
          captionEl.innerHTML =
            "<strong>CUDA Graph Replay + Weight-Resident SMEM (<code>glu90res</code> / <code>mix_wres192</code>):</strong> One Graph Replay launches the entire trunk/diffusion pass back-to-back with ~0 μs host gap, while FP8/BF16 weights stay pinned in SMEM across 192-row strips—turning projections compute-bound (−9% to −29%!).";
        }
      }
    }

    function drawRoundedRect(x, y, w, h, r, fill, stroke) {
      ctx.beginPath();
      ctx.roundRect(x, y, w, h, r);
      if (fill) { ctx.fillStyle = fill; ctx.fill(); }
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1.5; ctx.stroke(); }
    }

    function renderFrame() {
      const isLight = document.documentElement.getAttribute("data-theme") === "light";
      const W = canvas.width, H = canvas.height;
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = isLight ? "#f1f5f9" : "#0b1120";
      ctx.fillRect(0, 0, W, H);

      const textMain = isLight ? "#0f172a" : "#e6edf7";
      const textMuted = isLight ? "#475569" : "#94a3b8";
      const boxFill = isLight ? "#ffffff" : "#141c2c";
      const borderCol = isLight ? "rgba(15,23,42,0.16)" : "rgba(148,163,184,0.22)";

      if (simMode === "fusion") {
        // Draw 5 horizontal memory/compute stages
        const stages = [
          { x: 30, w: 185, label: "HBM3 / GDDR7", sub: "1.8 – 3.35 TB/s", col: "#38bdf8" },
          { x: 255, w: 165, label: "L2 Cache", sub: "50–96 MB Shared", col: "#a78bfa" },
          { x: 460, w: 205, label: "SMEM (On-Chip)", sub: "99–228 KB / SM", col: "#f59e0b" },
          { x: 705, w: 180, label: "Register File", sub: "65,536 × 32-bit", col: "#10b981" },
          { x: 925, w: 225, label: "Tensor Cores", sub: "WGMMA / MMA", col: "#f43f5e" }
        ];
        stages.forEach((s) => {
          drawRoundedRect(s.x, 58, s.w, 225, 12, boxFill, s.col);
          ctx.fillStyle = s.col;
          ctx.font = "700 14px 'JetBrains Mono', monospace";
          ctx.fillText(s.label, s.x + 14, 84);
          ctx.fillStyle = textMuted;
          ctx.font = "12px 'Inter', sans-serif";
          ctx.fillText(s.sub, s.x + 14, 103);
        });

        // Connecting tracks
        ctx.strokeStyle = borderCol;
        ctx.lineWidth = 3;
        for (let i = 0; i < stages.length - 1; i++) {
          const x1 = stages[i].x + stages[i].w;
          const x2 = stages[i + 1].x;
          ctx.beginPath();
          ctx.moveTo(x1, 165); ctx.lineTo(x2, 165);
          ctx.moveTo(x1, 215); ctx.lineTo(x2, 215);
          ctx.stroke();
        }

        if (variant === "stock") {
          // Animated slow round-trip bouncing all the way back to HBM
          const cycle = (t * 0.012) % 1;
          for (let p = 0; p < 6; p++) {
            const ph = (cycle + p / 6) % 1;
            let px, py, col, lbl;
            if (ph < 0.45) {
              // Forward HBM -> Tensor Core
              const u = ph / 0.45;
              px = 120 + u * 910;
              py = 165;
              col = "#38bdf8";
              lbl = "LOAD [N,N,256]";
            } else if (ph < 0.90) {
              // Round-trip BACK to HBM (wasted!)
              const u = (ph - 0.45) / 0.45;
              px = 1030 - u * 910;
              py = 215;
              col = "#f43f5e";
              lbl = "SPILL 1.39 GB";
            } else {
              px = 120; py = 190; col = "#f43f5e"; lbl = "STALL";
            }
            ctx.beginPath();
            ctx.arc(px, py, 10, 0, Math.PI * 2);
            ctx.fillStyle = col;
            ctx.fill();
            if (p === 0) {
              ctx.fillStyle = col;
              ctx.font = "700 11px 'JetBrains Mono', monospace";
              ctx.fillText(lbl, Math.max(40, Math.min(px - 40, W - 150)), py - 16);
            }
          }
          // Utilization meters
          drawMeter(ctx, 30, 310, 540, "HBM Bus Pressure", 0.94, "#f43f5e", "SATURATED (2× Extra Round-Trips)", textMain);
          drawMeter(ctx, 610, 310, 540, "Tensor Core Active", 0.34, "#f59e0b", "34% (Memory-Bound Stalls)", textMain);
        } else {
          // Optimized: one initial HBM load, then tight high-speed loop between SMEM <-> Registers <-> Tensor Cores!
          const cycle = (t * 0.022) % 1;
          // Occasional initial input stream from HBM
          const inX = 120 + ((t * 0.008) % 1) * 440;
          ctx.beginPath();
          ctx.arc(inX, 165, 7, 0, Math.PI * 2);
          ctx.fillStyle = "#38bdf8";
          ctx.fill();

          // Fast on-chip fused loop (SMEM <-> Regs <-> Tensor Cores)
          ctx.strokeStyle = "rgba(16,185,129,0.45)";
          ctx.lineWidth = 4;
          ctx.beginPath();
          ctx.roundRect(535, 132, 520, 118, 22);
          ctx.stroke();

          for (let p = 0; p < 7; p++) {
            const ph = (cycle + p / 7) % 1;
            let px, py;
            if (ph < 0.5) {
              px = 550 + (ph / 0.5) * 490;
              py = 152;
            } else {
              px = 1040 - ((ph - 0.5) / 0.5) * 490;
              py = 230;
            }
            ctx.beginPath();
            ctx.arc(px, py, 9, 0, Math.PI * 2);
            ctx.fillStyle = ph < 0.5 ? "#10b981" : "#f59e0b";
            ctx.fill();
          }
          ctx.fillStyle = "#10b981";
          ctx.font = "700 12px 'JetBrains Mono', monospace";
          ctx.fillText("ON-CHIP FUSED HANDOFF (goutgGin90 → flash90 / pair_fuse256) · ZERO HBM ROUND-TRIP", 495, 125);

          drawMeter(ctx, 30, 310, 540, "HBM Bus Pressure", 0.28, "#10b981", "LOW (Intermediate Stays in SMEM/Regs)", textMain);
          drawMeter(ctx, 610, 310, 540, "Tensor Core Active", 0.89, "#10b981", "89% (Compute-Bound!)", textMain);
        }
      } else if (simMode === "tma") {
        // Timeline Gantt visualizer for TMA + WGMMA Warp-Group Specialization
        const lanes = variant === "stock"
          ? [
              { y: 65, label: "All Warps (Load)", col: "#38bdf8" },
              { y: 145, label: "All Warps (Sync)", col: "#f43f5e" },
              { y: 225, label: "All Warps (MMA)", col: "#a78bfa" }
            ]
          : [
              { y: 65, label: "Producer WG (TMA)", col: "#38bdf8" },
              { y: 145, label: "SMEM Slots + Fence", col: "#f59e0b" },
              { y: 225, label: "Consumer WGs (WGMMA)", col: "#10b981" }
            ];

        ctx.fillStyle = textMain;
        ctx.font = "700 13px 'JetBrains Mono', monospace";
        ctx.fillText(
          variant === "stock"
            ? "CLOCK CYCLES →  (Synchronous: Load → Stall → Compute → Load → Stall → Compute)"
            : injectHazard
              ? "CLOCK CYCLES →  (⚠ RACE HAZARD: TMA Refills Slot 0 Before ldmatrix Finishes!)"
              : "CLOCK CYCLES →  (Hopper Async Double-Buffer: TMA(k+1) Overlaps WGMMA(k))",
          30, 34
        );

        lanes.forEach((l) => {
          drawRoundedRect(24, l.y, 1132, 62, 10, boxFill, borderCol);
          ctx.fillStyle = l.col;
          ctx.font = "700 12px 'JetBrains Mono', monospace";
          ctx.fillText(l.label, 38, l.y + 36);
        });

        const scroll = (t * 2.2) % 220;
        const startX = 235;
        ctx.save();
        ctx.beginPath();
        ctx.rect(startX, 55, 915, 240);
        ctx.clip();

        for (let k = -1; k < 6; k++) {
          const bx = startX + k * 220 - scroll;
          const slot = (k + 10) % 2;
          if (variant === "stock") {
            drawRoundedRect(bx, 76, 85, 40, 6, "rgba(56,189,248,0.28)", "#38bdf8");
            ctx.fillStyle = textMain; ctx.font = "700 11px 'JetBrains Mono', monospace";
            ctx.fillText(`LOAD T${k + 2}`, bx + 12, 100);

            drawRoundedRect(bx + 89, 156, 36, 40, 6, "rgba(244,63,94,0.28)", "#f43f5e");
            ctx.fillStyle = "#f43f5e";
            ctx.fillText("BAR", bx + 95, 180);

            drawRoundedRect(bx + 129, 236, 82, 40, 6, "rgba(167,139,250,0.3)", "#a78bfa");
            ctx.fillStyle = textMain;
            ctx.fillText(`MMA T${k + 2}`, bx + 142, 260);
          } else {
            // Producer TMA fills Slot (k+1)%2 while Consumer computes Slot k%2
            drawRoundedRect(bx, 76, 175, 40, 6, "rgba(56,189,248,0.26)", "#38bdf8");
            ctx.fillStyle = textMain; ctx.font = "700 11px 'JetBrains Mono', monospace";
            ctx.fillText(`TMA Bulk → Slot ${slot}`, bx + 18, 100);

            if (injectHazard && slot === 0) {
              drawRoundedRect(bx + 40, 156, 170, 40, 6, "rgba(244,63,94,0.36)", "#f43f5e");
              ctx.fillStyle = "#f43f5e";
              ctx.fillText("⚠ OVERWRITE RACE!", bx + 54, 180);
            } else {
              drawRoundedRect(bx + 15, 156, 190, 40, 6, "rgba(245,158,11,0.20)", "#f59e0b");
              ctx.fillStyle = "#f59e0b";
              ctx.fillText(`fence.proxy.async → mbar(${slot})`, bx + 22, 180);
            }

            drawRoundedRect(bx + 18, 236, 194, 40, 6, injectHazard && slot === 0 ? "rgba(244,63,94,0.25)" : "rgba(16,185,129,0.28)", injectHazard && slot === 0 ? "#f43f5e" : "#10b981");
            ctx.fillStyle = textMain;
            ctx.fillText(injectHazard && slot === 0 ? "CORRUPT WGMMA!" : `WGMMA Slot ${1 - slot} (Active)`, bx + 30, 260);
          }
        }
        ctx.restore();

        // Playhead line
        ctx.strokeStyle = "#f59e0b";
        ctx.lineWidth = 2;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(540, 56); ctx.lineTo(540, 294);
        ctx.stroke();
        ctx.setLineDash([]);

        drawMeter(ctx, 30, 316, 540, "WGMMA Pipeline Overlap", variant === "stock" ? 0.38 : 0.93, variant === "stock" ? "#f43f5e" : "#10b981", variant === "stock" ? "38% (Stalled on Loads)" : "93% (Fully Overlapped)", textMain);
        drawMeter(ctx, 610, 316, 540, "Memory Ordering Safety", injectHazard ? 0.15 : 1.0, injectHazard ? "#f43f5e" : "#10b981", injectHazard ? "RACE DETECTED (Missing Fence!)" : "VERIFIED (fence.proxy.async)", textMain);
      } else {
        // Mode C: CUDA Graphs + Weight-Resident SMEM
        ctx.fillStyle = textMain;
        ctx.font = "700 13px 'JetBrains Mono', monospace";
        ctx.fillText(
          variant === "stock"
            ? "HOST LAUNCH STREAM (Un-graphed / --stages) + REPEATED HBM WEIGHT STREAMING"
            : "CUDA GRAPH REPLAY (Zero CPU Launch Gaps) + WEIGHT-RESIDENT SMEM (glu90res / mix_wres192)",
          30, 34
        );

        // Top lane: Kernel launch stream
        drawRoundedRect(24, 54, 1132, 92, 10, boxFill, borderCol);
        ctx.fillStyle = textMuted; ctx.font = "700 11px 'JetBrains Mono', monospace";
        ctx.fillText("GPU STREAM", 38, 104);

        const shift = (t * 2.0) % 160;
        ctx.save();
        ctx.beginPath();
        ctx.rect(145, 58, 998, 84);
        ctx.clip();
        for (let k = -1; k < 10; k++) {
          if (variant === "stock") {
            const x = 145 + k * 160 - shift;
            drawRoundedRect(x, 70, 86, 58, 6, "rgba(56,189,248,0.28)", "#38bdf8");
            ctx.fillStyle = textMain; ctx.font = "700 11px 'JetBrains Mono', monospace";
            ctx.fillText(`Kernel #${(k + 20) % 9 + 1}`, x + 12, 103);
            // Big ugly CPU launch gap
            drawRoundedRect(x + 90, 76, 66, 46, 5, "rgba(244,63,94,0.16)", "#f43f5e");
            ctx.fillStyle = "#f43f5e"; ctx.font = "700 10px 'JetBrains Mono', monospace";
            ctx.fillText("CPU GAP", x + 98, 103);
          } else {
            const x = 145 + k * 100 - (shift * 0.625);
            drawRoundedRect(x, 70, 96, 58, 6, "rgba(16,185,129,0.28)", "#10b981");
            ctx.fillStyle = textMain; ctx.font = "700 11px 'JetBrains Mono', monospace";
            ctx.fillText(`Graph Op ${(k + 20) % 9 + 1}`, x + 10, 103);
          }
        }
        ctx.restore();

        // Bottom lane: Weight-Resident SMEM vs HBM re-fetch
        drawRoundedRect(24, 164, 1132, 126, 10, boxFill, borderCol);
        drawRoundedRect(46, 184, 210, 86, 8, "rgba(56,189,248,0.10)", "#38bdf8");
        ctx.fillStyle = "#38bdf8"; ctx.font = "700 12px 'JetBrains Mono', monospace";
        ctx.fillText("HBM Weights (W_up/W_qkv)", 58, 214);
        ctx.fillStyle = textMuted; ctx.font = "11px 'Inter', sans-serif";
        ctx.fillText(variant === "stock" ? "Re-read every 192-row tile!" : "Loaded ONCE per persistent block", 58, 238);

        drawRoundedRect(420, 184, 320, 86, 8, variant === "opt" ? "rgba(245,158,11,0.18)" : "rgba(148,163,184,0.08)", "#f59e0b");
        ctx.fillStyle = "#f59e0b"; ctx.font = "700 12px 'JetBrains Mono', monospace";
        ctx.fillText(variant === "opt" ? "PINNED WEIGHTS IN SMEM (0 Refetch)" : "SMEM (Evicted Each Tile)", 438, 214);
        ctx.fillStyle = textMuted; ctx.font = "11px 'Inter', sans-serif";
        ctx.fillText(variant === "opt" ? "Stream tokens X across pinned W in registers" : "Weights fight activations for bandwidth", 438, 238);

        drawRoundedRect(880, 184, 250, 86, 8, "rgba(167,139,250,0.15)", "#a78bfa");
        ctx.fillStyle = "#a78bfa"; ctx.font = "700 12px 'JetBrains Mono', monospace";
        ctx.fillText("WGMMA Tensor Cores", 904, 214);
        ctx.fillStyle = textMuted; ctx.font = "11px 'Inter', sans-serif";
        ctx.fillText(variant === "opt" ? "Continuous 192-row SwiGLU/QKV" : "Stalled waiting on W from HBM", 904, 238);

        // Moving packets
        const pCycle = (t * 0.025) % 1;
        if (variant === "stock") {
          for (let i = 0; i < 4; i++) {
            const u = (pCycle + i * 0.25) % 1;
            ctx.beginPath();
            ctx.arc(256 + u * 624, 227, 8, 0, Math.PI * 2);
            ctx.fillStyle = "#f43f5e";
            ctx.fill();
          }
        } else {
          for (let i = 0; i < 5; i++) {
            const u = (pCycle + i * 0.2) % 1;
            ctx.beginPath();
            ctx.arc(740 + u * 140, 227, 8, 0, Math.PI * 2);
            ctx.fillStyle = "#10b981";
            ctx.fill();
          }
        }

        drawMeter(ctx, 30, 316, 540, "Host Launch Overhead", variant === "stock" ? 0.62 : 0.04, variant === "stock" ? "#f43f5e" : "#10b981", variant === "stock" ? "HIGH (Do NOT time with --stages!)" : "NEAR-ZERO (Graph Replay)", textMain);
        drawMeter(ctx, 610, 316, 540, "Weight HBM Traffic", variant === "stock" ? 0.88 : 0.14, variant === "stock" ? "#f43f5e" : "#10b981", variant === "stock" ? "88% Redundant Re-Fetches" : "14% (Pinned in SMEM)", textMain);
      }

      if (playing) t += 1;
      requestAnimationFrame(renderFrame);
    }

    function drawMeter(ctx, x, y, w, label, pct, col, status, textCol) {
      ctx.fillStyle = textCol;
      ctx.font = "600 12px 'Inter', sans-serif";
      ctx.fillText(label, x, y);
      ctx.fillStyle = col;
      ctx.font = "700 11.5px 'JetBrains Mono', monospace";
      ctx.fillText(status, x + 150, y);

      drawRoundedRect(x, y + 10, w, 12, 6, "rgba(148,163,184,0.14)", null);
      drawRoundedRect(x, y + 10, Math.max(8, w * pct), 12, 6, col, null);
    }

    // Wire buttons
    document.querySelectorAll("#sim-mode-btns .btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#sim-mode-btns .btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        simMode = btn.dataset.sim;
        injectHazard = false;
        hazardBtn.classList.remove("active");
        updateCaption();
      });
    });

    document.querySelectorAll("#sim-compare-btns .btn[data-variant]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#sim-compare-btns .btn[data-variant]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        variant = btn.dataset.variant;
        if (variant === "stock") {
          injectHazard = false;
          hazardBtn.classList.remove("active");
        }
        updateCaption();
      });
    });

    hazardBtn.addEventListener("click", () => {
      injectHazard = !injectHazard;
      hazardBtn.classList.toggle("active", injectHazard);
      updateCaption();
    });

    playBtn.addEventListener("click", () => {
      playing = !playing;
      playBtn.textContent = playing ? "⏸ Pause" : "▶ Play";
    });

    updateCaption();
    requestAnimationFrame(renderFrame);
  }

  /* ------------------------------------------------------------------------
     3. PRECISION LAB A: IEEE-754 FP32 / BF16 / FP16 / FP8 E4M3 BIT ENGINE
     ------------------------------------------------------------------------ */
  const f32Buf = new ArrayBuffer(4);
  const f32View = new Float32Array(f32Buf);
  const u32View = new Uint32Array(f32Buf);

  function toFP32Bits(v) {
    f32View[0] = v;
    const u = u32View[0];
    return { bits: u.toString(2).padStart(32, "0"), decoded: f32View[0], status: "Exact reference" };
  }

  function toBF16Bits(v) {
    f32View[0] = v;
    let u = u32View[0];
    // Round-to-nearest-even to top 16 bits
    const lsb = (u >>> 16) & 1;
    const rounded = (u + 0x7fff + lsb) >>> 16;
    u32View[0] = rounded << 16;
    const dec = f32View[0];
    return {
      bits: (rounded & 0xffff).toString(2).padStart(16, "0"),
      decoded: dec,
      status: !Number.isFinite(dec) ? "OVERFLOW → ±Inf" : "Same range as FP32 (7-bit mantissa)"
    };
  }

  function toFP16Bits(v) {
    const sign = v < 0 ? 1 : 0;
    const a = Math.abs(v);
    if (a === 0) return { bits: sign + "00000" + "0000000000", decoded: sign ? -0 : 0, status: "Exact zero" };
    if (a > 65504) {
      return {
        bits: sign + "11111" + "0000000000",
        decoded: sign ? -Infinity : Infinity,
        status: "OVERFLOW > 65,504 → ±Inf!"
      };
    }
    let exp = Math.floor(Math.log2(a));
    if (exp < -14) {
      const m = Math.round(a / Math.pow(2, -24));
      const dec = (sign ? -1 : 1) * m * Math.pow(2, -24);
      return {
        bits: sign + "00000" + m.toString(2).padStart(10, "0"),
        decoded: dec,
        status: m === 0 ? "UNDERFLOW → 0" : "Subnormal FP16"
      };
    }
    let m = Math.round((a / Math.pow(2, exp) - 1) * 1024);
    if (m === 1024) { m = 0; exp += 1; }
    if (exp > 15) {
      return { bits: sign + "11111" + "0000000000", decoded: sign ? -Infinity : Infinity, status: "OVERFLOW → ±Inf!" };
    }
    const eBits = (exp + 15).toString(2).padStart(5, "0");
    const mBits = m.toString(2).padStart(10, "0");
    const dec = (sign ? -1 : 1) * (1 + m / 1024) * Math.pow(2, exp);
    return { bits: sign + eBits + mBits, decoded: dec, status: Math.abs(dec) >= 2048 ? `ULP = ${Math.pow(2, exp - 10)} (coarse!)` : "10-bit mantissa · max 65,504" };
  }

  function toFP8E4M3(v) {
    // IEEE/OCP E4M3FN: 1 sign, 4 exp (bias=7), 3 mantissa. Max finite = 448 (exp=15, man=6 -> 2^8 * 1.75)
    const sign = v < 0 ? 1 : 0;
    const a = Math.abs(v);
    if (a === 0) return { bits: sign + "0000000", decoded: 0, status: "Exact zero", sat: false };
    if (a >= 448) {
      return {
        bits: sign + "1111110",
        decoded: sign ? -448 : 448,
        status: a > 448 ? "SATURATED AT ±448 (CLAMPED!)" : "Exact E4M3 maximum (448)",
        sat: a > 448
      };
    }
    let exp = Math.floor(Math.log2(a));
    if (exp < -6) {
      const m = Math.min(7, Math.round(a / Math.pow(2, -9)));
      const dec = (sign ? -1 : 1) * m * Math.pow(2, -9);
      return { bits: sign + "0000" + m.toString(2).padStart(3, "0"), decoded: dec, status: m === 0 ? "UNDERFLOW → 0!" : "Subnormal E4M3", sat: false };
    }
    let m = Math.round((a / Math.pow(2, exp) - 1) * 8);
    if (m === 8) { m = 0; exp += 1; }
    if (exp > 8 || (exp === 8 && m > 6)) {
      return { bits: sign + "1111110", decoded: sign ? -448 : 448, status: "SATURATED AT ±448!", sat: true };
    }
    const eBits = (exp + 7).toString(2).padStart(4, "0");
    const mBits = m.toString(2).padStart(3, "0");
    const dec = (sign ? -1 : 1) * (1 + m / 8) * Math.pow(2, exp);
    return { bits: sign + eBits + mBits, decoded: dec, status: "3 mantissa bits (12.5% step!)", sat: false };
  }

  function renderBitCells(bits, eLen) {
    let html = '<div class="bit-row">';
    for (let i = 0; i < bits.length; i++) {
      const cls = i === 0 ? "bit-s" : i <= eLen ? "bit-e" : "bit-m";
      html += `<span class="bit-cell ${cls}">${bits[i]}</span>`;
    }
    html += "</div>";
    return html;
  }

  function initPrecisionLab() {
    const slider = document.getElementById("bit-slider");
    const valDisp = document.getElementById("bit-val-display");
    const statusNote = document.getElementById("bit-status-note");
    const cardsEl = document.getElementById("bit-cards");
    if (!slider || !cardsEl) return;

    function updateBits(val) {
      valDisp.textContent = Number(val).toLocaleString(undefined, { maximumFractionDigits: 4 });
      if (val > 65504) statusNote.textContent = "Exceeds FP16 max (65,504) — triggers overflow/pv-redo!";
      else if (Math.abs(val) > 448) statusNote.textContent = "Exceeds FP8 E4M3 max (448) — requires dynamic block scaling!";
      else if (val === 19.4) statusNote.textContent = "Real outlier channel observed in wNorm (vs 0.31 median)!";
      else statusNote.textContent = "Inside E4M3 finite range (±448).";

      const formats = [
        { name: "FP32 (IEEE Single)", spec: "1s · 8e · 23m", eLen: 8, res: toFP32Bits(val), badge: "badge-violet" },
        { name: "BF16 (Brain Float)", spec: "1s · 8e · 7m", eLen: 8, res: toBF16Bits(val), badge: "badge-cyan" },
        { name: "FP16 (Half Precision)", spec: "1s · 5e · 10m", eLen: 5, res: toFP16Bits(val), badge: "badge-emerald" },
        { name: "FP8 E4M3 (Hopper/Blackwell)", spec: "1s · 4e · 3m", eLen: 4, res: toFP8E4M3(val), badge: "badge-amber" }
      ];

      cardsEl.innerHTML = formats.map((f) => {
        const err = Number.isFinite(f.res.decoded) ? Math.abs(f.res.decoded - val) : Infinity;
        const rel = val !== 0 && Number.isFinite(err) ? ((err / Math.abs(val)) * 100).toFixed(2) + "%" : err === 0 ? "0.00%" : "∞";
        const warn = !Number.isFinite(f.res.decoded) || f.res.sat;
        return `
          <div class="decision-box" style="${warn ? "border-color: var(--rose);" : ""}">
            <div style="display:flex; justify-content:space-between; align-items:center; gap:0.5rem;">
              <strong style="font-size:0.9rem;">${f.name}</strong>
              <span class="badge ${warn ? "badge-rose" : f.badge}">${f.spec}</span>
            </div>
            ${renderBitCells(f.res.bits, f.eLen)}
            <div style="display:flex; justify-content:space-between; font-family:var(--font-mono); font-size:0.78rem; margin-top:0.35rem;">
              <span>Decoded: <strong>${Number.isFinite(f.res.decoded) ? f.res.decoded.toLocaleString(undefined, { maximumFractionDigits: 5 }) : f.res.decoded}</strong></span>
              <span style="color:${warn ? "var(--rose)" : "var(--text-muted)"};">Err: ${rel}</span>
            </div>
            <div style="font-size:0.77rem; color:${warn ? "var(--rose)" : "var(--text-muted)"}; margin-top:0.2rem;">${f.res.status}</div>
          </div>
        `;
      }).join("");
    }

    slider.addEventListener("input", () => updateBits(parseFloat(slider.value)));
    document.querySelectorAll("#bit-presets .btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const v = parseFloat(btn.dataset.val);
        slider.value = v;
        updateBits(v);
      });
    });
    updateBits(19.4);
  }

  /* ------------------------------------------------------------------------
     4. PRECISION LAB B: kLow = -2048 vs -8192 BOLTZ-2 SOFTMAX COLLAPSE
     ------------------------------------------------------------------------ */
  function initKlowLab() {
    const slider = document.getElementById("klow-slider");
    const valEl = document.getElementById("klow-logit-val");
    const vizEl = document.getElementById("klow-viz");
    const readout = document.getElementById("klow-readout");
    if (!slider || !vizEl) return;

    let kLow = -2048;
    // Relative offsets of 8 keys in a Boltz-2 diffusion head 4 tile
    const offsets = [0, -1.2, -2.5, -4.1, -5.8, -7.2, -9.0, -11.5];

    function render() {
      const peak = parseFloat(slider.value);
      valEl.textContent = peak.toFixed(0);
      const uNew = Math.max(peak, kLow); // The clamp!
      const rawWeights = offsets.map((off) => {
        const s = peak + off;
        const shifted = s - uNew;
        // E4M3 quantized exp2 underflows to 0 below roughly -9 bits in E4M3
        const exact = Math.pow(2, shifted);
        return shifted < -9.5 ? 0 : exact;
      });
      const sumL = rawWeights.reduce((a, b) => a + b, 0);
      const trueWeights = offsets.map((off) => Math.pow(2, off));
      const trueSum = trueWeights.reduce((a, b) => a + b, 0);

      // Render crisp SVG bar chart comparing True vs Clamped E4M3 weights
      const W = 500, H = 170;
      let bars = "";
      offsets.forEach((off, i) => {
        const x = 32 + i * 56;
        const trueH = Math.round((trueWeights[i] / trueSum) * 105);
        const clampedH = sumL > 0 ? Math.round((rawWeights[i] / Math.max(sumL, trueSum)) * 105) : 0;
        bars += `
          <rect x="${x}" y="${132 - trueH}" width="18" height="${trueH}" rx="3" fill="rgba(56,189,248,0.35)" stroke="#38bdf8"/>
          <rect x="${x + 21}" y="${132 - clampedH}" width="18" height="${clampedH}" rx="3" fill="${sumL === 0 ? "#f43f5e" : peak < kLow + 10 ? "#f59e0b" : "#10b981"}"/>
          <text x="${x + 19}" y="149" text-anchor="middle" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">k${i}</text>
        `;
      });

      vizEl.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <line x1="22" y1="132" x2="${W - 16}" y2="132" stroke="var(--border-strong)"/>
          <text x="24" y="16" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">uNew = max(${peak}, ${kLow}) = <tspan fill="var(--amber)" font-weight="700">${uNew}</tspan> · Softmax denom l = <tspan fill="${sumL === 0 ? "#f43f5e" : "#10b981"}" font-weight="700">${sumL.toFixed(4)}</tspan></text>
          ${bars}
          <text x="24" y="166" fill="var(--text-muted)" font-size="9.5">Cyan = True FP32 attention weights · Solid = PV8T folded exp2 weights</text>
        </svg>
      `;

      if (sumL === 0) {
        readout.className = "callout rose";
        readout.innerHTML = `<strong>🚨 COLLAPSE → <code>pv-redo</code> TRIGGERED!</strong> Because <code>peak (${peak}) ≤ kLow (${kLow})</code>, every shifted logit is negative enough that E4M3 <code>exp2</code> outputs <strong>0.0</strong>! Denominator <code>l = 0</code> forces a full-fold FP32 retry (<strong>21/21 retries = 2.26× slower on Boltz-2</strong>).`;
      } else if (peak < kLow + 12) {
        readout.className = "callout amber";
        readout.innerHTML = `<strong>⚠ SILENT ACCURACY TRUNCATION!</strong> Peak (${peak}) barely clears <code>kLow (${kLow})</code>: <code>l = ${sumL.toFixed(4)} &gt; 0</code> so NO retry fires, yet smaller keys get zeroed out—quietly dropping Boltz-2 pLDDT by <strong>−1.3 to −2.6 points</strong>!`;
      } else {
        readout.className = "callout emerald";
        readout.innerHTML = `<strong>✓ CLEAN SOFTMAX (0 Retries):</strong> With <code>kLow = ${kLow}</code>, <code>uNew = ${peak}</code> tracks the true peak accurately (FP16 ULP ≤ 4 at −8192). Boltz-2 drops from <code>21/21 retries → 0/21 retries</code> and speeds up <strong>2.2584× geomean</strong>!`;
      }
    }

    slider.addEventListener("input", render);
    document.querySelectorAll("#klow-mode-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#klow-mode-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        kLow = parseFloat(b.dataset.klow);
        render();
      });
    });
    render();
  }

  /* ------------------------------------------------------------------------
     5. PRECISION LAB C: 8-CHANNEL HADAMARD BUTTERFLY (C242 / C244)
     ------------------------------------------------------------------------ */
  function initHadamardLab() {
    const slider = document.getElementById("had-slider");
    const spikeVal = document.getElementById("had-spike-val");
    const vizEl = document.getElementById("had-viz");
    const readout = document.getElementById("had-readout");
    if (!slider || !vizEl) return;

    let mode = "raw"; // raw | hadamard

    function fwht8(a) {
      const v = a.slice();
      for (let len = 1; len < 8; len <<= 1) {
        for (let i = 0; i < 8; i += len * 2) {
          for (let j = 0; j < len; j++) {
            const x = v[i + j], y = v[i + j + len];
            v[i + j] = x + y;
            v[i + j + len] = x - y;
          }
        }
      }
      const inv = 1 / Math.sqrt(8);
      return v.map((x) => x * inv);
    }

    function quantBlockE4M3(vec) {
      // Simulate shared-block coarse FP8 quantization (3 mantissa bits + shared scale)
      const amax = Math.max(...vec.map(Math.abs), 1e-6);
      // Use a tight quantized dynamic range (simulating 1 shared E4M3 scale per row where tiny channels fall into subnormal/zero)
      const scale = 28.0 / amax; // typical row-level headroom scaling before E4M3
      return vec.map((x) => {
        const q = toFP8E4M3(x * scale).decoded;
        return q / scale;
      });
    }

    function render() {
      const spike = parseFloat(slider.value);
      spikeVal.textContent = spike.toFixed(1);
      const orig = [spike, 0.31, -0.28, 0.42, -0.19, 0.35, -0.24, 0.29];

      const transformed = mode === "hadamard" ? fwht8(orig) : orig;
      const quantT = quantBlockE4M3(transformed);
      const recon = mode === "hadamard" ? fwht8(quantT) : quantT;

      // Error on the 7 small channels (channels 1..7)
      let smallSqErr = 0, rawSmallSqErr = 0;
      const rawRecon = quantBlockE4M3(orig);
      for (let i = 1; i < 8; i++) {
        smallSqErr += Math.pow(recon[i] - orig[i], 2);
        rawSmallSqErr += Math.pow(rawRecon[i] - orig[i], 2);
      }
      const rmseSmall = Math.sqrt(smallSqErr / 7);
      const maxShown = Math.max(...transformed.map(Math.abs), 1);

      const W = 500, H = 170;
      let bars = "";
      for (let i = 0; i < 8; i++) {
        const x = 28 + i * 58;
        const hT = Math.max(3, Math.round((Math.abs(transformed[i]) / maxShown) * 95));
        const col = mode === "hadamard" ? "#10b981" : i === 0 ? "#f43f5e" : "#f59e0b";
        bars += `
          <rect x="${x}" y="${124 - hT}" width="34" height="${hT}" rx="4" fill="${col}" opacity="0.82"/>
          <text x="${x + 17}" y="${119 - hT}" text-anchor="middle" fill="var(--text)" font-size="9.5" font-family="var(--font-mono)">${transformed[i].toFixed(1)}</text>
          <text x="${x + 17}" y="144" text-anchor="middle" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">ch${i}</text>
        `;
      }

      vizEl.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          <line x1="20" y1="124" x2="${W - 16}" y2="124" stroke="var(--border-strong)"/>
          <text x="22" y="16" fill="var(--text-muted)" font-size="10.5" font-family="var(--font-mono)">${mode === "hadamard" ? "After 8-Ch Hadamard (Energy Spread Evenly Across All 8 Lanes!)" : "Raw Channels Sent to E4M3 (Channel 0 Dominates Dynamic Range!)"}</text>
          ${bars}
          <text x="22" y="164" fill="var(--text-muted)" font-size="9.5">Peak/Median Ratio: <tspan fill="var(--amber)" font-weight="700">${(Math.max(...transformed.map(Math.abs)) / (Math.abs(transformed[1]) + 1e-4)).toFixed(1)}×</tspan> · Small-channel reconstruction RMSE: <tspan fill="${mode === "hadamard" ? "#10b981" : "#f43f5e"}" font-weight="700">${rmseSmall.toFixed(4)}</tspan></text>
        </svg>
      `;

      if (mode === "raw") {
        readout.className = "callout rose";
        readout.innerHTML = `<strong>Outlier Crushing:</strong> Channel 0 (<code>${spike.toFixed(1)}</code>) is <strong>${(spike / 0.31).toFixed(0)}×</strong> larger than median channels (<code>0.31</code>). Sharing one FP8 block scale forces channels 1–7 into coarse/subnormal bins—degrading ligand bond geometry!`;
      } else {
        readout.className = "callout emerald";
        readout.innerHTML = `<strong>Orthogonal Hadamard Rescue (<code>C242/C244</code>):</strong> Just <strong>12 <code>half2</code> add/subs + 4 lane swaps</strong> spreads the <code>${spike.toFixed(1)}</code> spike into 8 balanced values (~<code>${(spike / Math.sqrt(8)).toFixed(1)}</code>), paired with offline <code>MᵀW/2</code> weights—gaining <strong>+0.0256 ligand lDDT</strong> across 13/13 crystals at +0.01% runtime!`;
      }
    }

    slider.addEventListener("input", render);
    document.querySelectorAll("#had-mode-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#had-mode-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        mode = b.dataset.had;
        render();
      });
    });
    render();
  }

  /* ------------------------------------------------------------------------
     6. INTERACTIVE ROOFLINE MODEL (SYNCS WITH SELECTED GPU)
     ------------------------------------------------------------------------ */
  const ROOFLINE_PEAKS = {
    h100: { name: "H100 SXM", bw: 3.35, fp16: 989, fp8: 1979, fp32: 67, col: "#a78bfa" },
    rtxpro: { name: "RTX PRO 6000", bw: 1.792, fp16: 500, fp8: 1000, fp32: 120, col: "#38bdf8" },
    l40s: { name: "L40S", bw: 0.864, fp16: 362, fp8: 733, fp32: 91, col: "#f59e0b" },
    a100: { name: "A100 SXM", bw: 2.039, fp16: 312, fp8: 624, fp32: 19.5, col: "#10b981", fp8Label: "INT8" }
  };

  // Conceptual trajectories grounded in real colabfold-cuda optimizations
  const ROOFLINE_KERNELS = [
    {
      name: "TriOut→TriIn Fusion",
      short: "TriFuse",
      col: "#10b981",
      beforeAI: 18, beforePctRoof: 0.58,
      afterAI: 95, afterPctRoof: 0.82, afterTier: "fp16",
      why: "Fusing pair_fuse256 / goutgGin90 eliminates 1.39 GB HBM round-trips, multiplying Arithmetic Intensity ~5× so the kernel climbs up the bandwidth wall."
    },
    {
      name: "Weight-Resident SwiGLU",
      short: "WRes-GLU",
      col: "#f59e0b",
      beforeAI: 32, beforePctRoof: 0.65,
      afterAI: 240, afterPctRoof: 0.72, afterTier: "fp8",
      why: "Pinning FP8 weights in SMEM across 192-row strips (glu90res / mix_wres192) stops HBM weight re-fetches and pushes past the FP16 ceiling onto FP8 Tensor Cores."
    },
    {
      name: "Flash TriAttn (PV8T)",
      short: "PV8T",
      col: "#a78bfa",
      beforeAI: 55, beforePctRoof: 0.62,
      afterAI: 310, afterPctRoof: 0.68, afterTier: "fp8",
      why: "Online softmax keeps Q·Kᵀ on-chip while E4M3 P·Vᵀ + folded exp2 taps the 2× FP8 Tensor Core ceiling."
    },
    {
      name: "16-bit Compressed Storage",
      short: "C293 q8e4",
      col: "#38bdf8",
      beforeAI: 44, beforePctRoof: 0.68,
      afterAI: 115, afterPctRoof: 0.85, afterTier: "fp16",
      why: "C293/C296 store queries in E4M3 and decode in registers before FP16 WGMMA—halving memory bytes (2× AI) while staying on the 16-bit math roof!"
    },
    {
      name: "Boltz-2 kLow Fix (PR #87)",
      short: "kLowFix",
      col: "#f43f5e",
      beforeAI: 80, beforePctRoof: 0.40, beforeForceFp32: true,
      afterAI: 260, afterPctRoof: 0.66, afterTier: "fp8",
      why: "kLow = -2048 forced 21/21 full-fold FP32 retries (crashing down to the FP32 floor!). Raising kLow to -8192 restored full FP8 Tensor Core execution (+2.26×)."
    }
  ];

  let currentRoofGpu = "h100";
  let rooflineState = "both";

  function renderRoofline(gpuKey) {
    currentRoofGpu = gpuKey || currentRoofGpu;
    const el = document.getElementById("roofline-svg");
    const cap = document.getElementById("roofline-caption");
    if (!el || !cap) return;

    const r = ROOFLINE_PEAKS[currentRoofGpu] || ROOFLINE_PEAKS.h100;
    const W = 560, H = 315, padL = 54, padR = 22, padT = 22, padB = 40;
    const plotW = W - padL - padR, plotH = H - padT - padB;

    const minAI = 4, maxAI = 1024; // log2: 2 .. 10
    const minTF = 10, maxTF = 2600; // log10: 1 .. 3.415
    const xOf = (ai) => padL + ((Math.log2(ai) - Math.log2(minAI)) / (Math.log2(maxAI) - Math.log2(minAI))) * plotW;
    const yOf = (tf) => padT + plotH - ((Math.log10(tf) - Math.log10(minTF)) / (Math.log10(maxTF) - Math.log10(minTF))) * plotH;

    const roofAt = (ai, ceiling) => Math.min(ceiling, r.bw * ai);

    // Build polyline for a given ceiling
    function roofPath(ceiling) {
      const ridge = ceiling / r.bw;
      const pts = [];
      [minAI, Math.min(maxAI, Math.max(minAI, ridge)), maxAI].forEach((ai) => {
        const yv = Math.max(minTF, Math.min(maxTF, roofAt(ai, ceiling)));
        pts.push(`${xOf(ai).toFixed(1)},${yOf(yv).toFixed(1)}`);
      });
      return "M" + pts.join(" L");
    }

    // Gridlines
    let grid = "";
    [8, 32, 128, 512].forEach((ai) => {
      const x = xOf(ai);
      grid += `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="var(--border)"/>
               <text x="${x.toFixed(1)}" y="${H - 20}" text-anchor="middle" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${ai}</text>`;
    });
    [20, 100, 500, 2000].forEach((tf) => {
      const y = yOf(tf);
      grid += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)"/>
               <text x="${padL - 7}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">${tf}</text>`;
    });

    const ridge16 = r.fp16 / r.bw;
    const ridge8 = r.fp8 / r.bw;

    // Kernel trajectories
    let kernelsSvg = "";
    ROOFLINE_KERNELS.forEach((k, idx) => {
      const bCeil = k.beforeForceFp32 ? r.fp32 : r.fp16;
      const bTF = Math.max(minTF * 1.15, roofAt(k.beforeAI, bCeil) * k.beforePctRoof);
      const aCeil = k.afterTier === "fp8" ? r.fp8 : r.fp16;
      const aTF = Math.max(minTF * 1.2, roofAt(k.afterAI, aCeil) * k.afterPctRoof);

      const x1 = xOf(k.beforeAI), y1 = yOf(bTF);
      const x2 = xOf(k.afterAI), y2 = yOf(aTF);

      if (rooflineState === "both") {
        kernelsSvg += `
          <line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${k.col}" stroke-width="2" stroke-dasharray="4,3" opacity="0.8"/>
          <circle cx="${x1.toFixed(1)}" cy="${y1.toFixed(1)}" r="4.5" fill="var(--bg)" stroke="${k.col}" stroke-width="2" data-rk="${idx}" style="cursor:pointer;"/>
        `;
      }
      kernelsSvg += `
        <circle cx="${x2.toFixed(1)}" cy="${y2.toFixed(1)}" r="6" fill="${k.col}" stroke="#0a0e17" stroke-width="1.8" data-rk="${idx}" style="cursor:pointer;"/>
        <text x="${(x2 + (idx === 2 ? -8 : 0)).toFixed(1)}" y="${(y2 - 9).toFixed(1)}" text-anchor="middle" fill="${k.col}" font-size="9.2" font-weight="700" font-family="var(--font-mono)">${k.short}</text>
      `;
    });

    el.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}">
        ${grid}
        <!-- Ridge zone divider -->
        <line x1="${xOf(ridge16).toFixed(1)}" y1="${padT}" x2="${xOf(ridge16).toFixed(1)}" y2="${padT + plotH}" stroke="rgba(56,189,248,0.28)" stroke-dasharray="3,3"/>
        <text x="${padL + 10}" y="${padT + 14}" fill="var(--text-muted)" font-size="9.2" font-family="var(--font-mono)">← MEMORY-BOUND (${r.bw.toFixed(2)} TB/s)</text>
        <text x="${W - padR - 4}" y="${padT + 14}" text-anchor="end" fill="var(--text-muted)" font-size="9.2" font-family="var(--font-mono)">COMPUTE-BOUND →</text>

        <!-- Ceilings -->
        <path d="${roofPath(r.fp8)}" fill="none" stroke="#f59e0b" stroke-width="2.2"/>
        <path d="${roofPath(r.fp16)}" fill="none" stroke="#38bdf8" stroke-width="2"/>
        <path d="${roofPath(r.fp32)}" fill="none" stroke="#64748b" stroke-width="1.4" stroke-dasharray="3,3"/>

        <text x="${W - padR - 4}" y="${(yOf(r.fp8) - 5).toFixed(1)}" text-anchor="end" fill="#f59e0b" font-size="9.2" font-weight="700" font-family="var(--font-mono)">${r.fp8Label || "FP8"} ${r.fp8} TF</text>
        <text x="${W - padR - 4}" y="${(yOf(r.fp16) - 5).toFixed(1)}" text-anchor="end" fill="#38bdf8" font-size="9.2" font-weight="700" font-family="var(--font-mono)">FP16 ${r.fp16} TF</text>
        <text x="${W - padR - 4}" y="${(yOf(r.fp32) - 4).toFixed(1)}" text-anchor="end" fill="#94a3b8" font-size="8.8" font-family="var(--font-mono)">FP32 ${r.fp32} TF</text>

        ${kernelsSvg}
        <text x="${W / 2}" y="${H - 4}" text-anchor="middle" fill="var(--text-muted)" font-size="9.8">Arithmetic Intensity (FLOPs / Byte, log₂) · ○ Before  ● After</text>
        <text x="14" y="${H / 2}" text-anchor="middle" fill="var(--text-muted)" font-size="9.8" transform="rotate(-90 14 ${H / 2})">TFLOPS (log₁₀)</text>
      </svg>
    `;

    cap.innerHTML = `<strong>${r.name} Ridge Points:</strong> FP16 becomes compute-bound at <strong>${Math.round(ridge16)} FLOPs/Byte</strong>; ${r.fp8Label || "FP8"} needs <strong>${Math.round(ridge8)} FLOPs/Byte</strong>. Click any kernel dot above to see how <code>colabfold-cuda</code> moved it!`;

    el.querySelectorAll("circle[data-rk]").forEach((c) => {
      c.addEventListener("click", () => {
        const k = ROOFLINE_KERNELS[+c.dataset.rk];
        cap.innerHTML = `<strong style="color:${k.col}">${k.name}:</strong> ${k.why}`;
      });
    });
  }

  /* ------------------------------------------------------------------------
     7. SMEM 32-BANK CONFLICT & XOR-SWIZZLE LAB (glu80 · 6eef4c2c)
     ------------------------------------------------------------------------ */
  function initSwizzleLab() {
    const svgEl = document.getElementById("swizzle-svg");
    const cap = document.getElementById("swizzle-caption");
    if (!svgEl || !cap) return;

    let swzMode = "naive"; // naive | pad | xor
    let selectedCol = 0; // 0..7 (each col is an 8-half = 16B / 4-bank chunk; show 8 rows × 8 chunks)

    function bankOf(row, col) {
      // Model 8 rows × 8 16B chunks (each chunk = 4 banks of 4B; display starting bank 0..31 mod 32)
      if (swzMode === "naive") {
        // Row stride = 32 banks (64 halfs) -> same column in every row hits the EXACT SAME bank!
        return (row * 32 + col * 4) % 32;
      } else if (swzMode === "pad") {
        // +8 half padding (+4 banks per row): shifts by +4 banks each row -> 0 conflicts across 8 rows, but wastes 25% SMEM!
        return (row * 36 + col * 4) % 32;
      } else {
        // glu80 XOR swizzle: col' = col ^ row (on 3-bit chunk index -> 0 conflicts, ZERO extra bytes!)
        const physCol = col ^ (row & 7);
        return (row * 32 + physCol * 4) % 32;
      }
    }

    function render() {
      const W = 540, H = 278;
      const cellW = 54, cellH = 24, gap = 4, offX = 56, offY = 36;
      const colBanks = [];
      for (let r = 0; r < 8; r++) colBanks.push(bankOf(r, selectedCol));
      const uniqueBanks = new Set(colBanks).size;
      const conflictWay = Math.round(8 / uniqueBanks);

      let header = "";
      for (let c = 0; c < 8; c++) {
        const x = offX + c * (cellW + gap);
        const active = c === selectedCol;
        header += `<rect x="${x}" y="8" width="${cellW}" height="20" rx="4" fill="${active ? "rgba(56,189,248,0.25)" : "transparent"}" stroke="${active ? "#38bdf8" : "var(--border)"}" style="cursor:pointer;" data-col="${c}"/>
                   <text x="${x + cellW / 2}" y="22" text-anchor="middle" fill="${active ? "#38bdf8" : "var(--text-muted)"}" font-size="9.5" font-weight="700" font-family="var(--font-mono)" style="cursor:pointer;" data-col="${c}">col ${c}</text>`;
      }

      let cells = "";
      for (let r = 0; r < 8; r++) {
        const y = offY + r * (cellH + gap);
        cells += `<text x="${offX - 8}" y="${y + 16}" text-anchor="end" fill="var(--text-muted)" font-size="9.5" font-family="var(--font-mono)">row ${r}</text>`;
        for (let c = 0; c < 8; c++) {
          const x = offX + c * (cellW + gap);
          const b = bankOf(r, c);
          const isSel = c === selectedCol;
          let fill = "rgba(148,163,184,0.08)";
          let stroke = "var(--border)";
          let tCol = "var(--text-muted)";
          if (isSel) {
            if (conflictWay > 1) {
              fill = "rgba(244,63,94,0.32)"; stroke = "#f43f5e"; tCol = "#f43f5e";
            } else if (swzMode === "pad") {
              fill = "rgba(245,158,11,0.26)"; stroke = "#f59e0b"; tCol = "#f59e0b";
            } else {
              fill = "rgba(16,185,129,0.28)"; stroke = "#10b981"; tCol = "#10b981";
            }
          }
          cells += `
            <rect x="${x}" y="${y}" width="${cellW}" height="${cellH}" rx="4" fill="${fill}" stroke="${stroke}" stroke-width="${isSel ? 1.8 : 1}" style="cursor:pointer;" data-col="${c}"/>
            <text x="${x + cellW / 2}" y="${y + 15.5}" text-anchor="middle" fill="${tCol}" font-size="9.5" font-weight="${isSel ? "700" : "500"}" font-family="var(--font-mono)" style="cursor:pointer;" data-col="${c}">B${b}..${b + 3}</text>
          `;
        }
      }

      const stageBadge = swzMode === "pad" ? "80 KB → only 4 cp.async stages (padding overhead!)" : swzMode === "xor" ? "80 KB → 5 full cp.async stages · 0 extra bytes!" : "80 KB → serialized 8-way bank replay stall!";

      svgEl.innerHTML = `
        <svg viewBox="0 0 ${W} ${H}">
          ${header}
          ${cells}
          <text x="${offX}" y="${H - 8}" fill="var(--text-muted)" font-size="10" font-family="var(--font-mono)">Col ${selectedCol} bank load: <tspan fill="${conflictWay > 1 ? "#f43f5e" : "#10b981"}" font-weight="700">${conflictWay}-way (${uniqueBanks}/8 unique bank groups)</tspan> · ${stageBadge}</text>
        </svg>
      `;

      svgEl.querySelectorAll("[data-col]").forEach((el) => {
        el.addEventListener("click", () => {
          selectedCol = +el.dataset.col;
          render();
        });
      });

      if (swzMode === "naive") {
        cap.className = "callout rose";
        cap.innerHTML = `<strong>🚨 8-Way Bank Conflict!</strong> Every row of <code>col ${selectedCol}</code> lands on the exact same SMEM banks (<code>B${colBanks[0]}..${colBanks[0] + 3}</code>). The warp's <code>ldmatrix</code> stalls for <strong>8 serialized cycles</strong> instead of 1!`;
      } else if (swzMode === "pad") {
        cap.className = "callout amber";
        cap.innerHTML = `<strong>Works, But Wastes Precious SMEM:</strong> Adding <code>LDS = BK + 8</code> padding spreads banks cleanly (1 cycle!), <em>but</em> inflates each tile by +25%—evicting the 5th <code>cp.async</code> pipeline stage out of Ampere/Ada's 80 KB SMEM budget.`;
      } else {
        cap.className = "callout emerald";
        cap.innerHTML = `<strong>✓ <code>glu80</code> XOR Swizzle (<code>6eef4c2c</code>):</strong> Mapping <code>col' = col ^ row</code> spreads all 8 rows across <strong>8 distinct bank groups (0 conflicts!)</strong> with <strong>0 padding bytes</strong>—fitting all <strong>5 async stages in 80 KB</strong> (−4.5% Mol-1 on A100, bit-exact)!`;
      }
    }

    document.querySelectorAll("#swizzle-mode-btns .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#swizzle-mode-btns .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        swzMode = b.dataset.swz;
        render();
      });
    });
    render();
  }

  /* ------------------------------------------------------------------------
     INITIALIZE ALL GPU VISUALIZERS
     ------------------------------------------------------------------------ */
  window.initGpuVisualizers = function () {
    renderGpuArch("h100");
    renderRoofline("h100");
    document.querySelectorAll("#gpu-arch-btns .btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#gpu-arch-btns .btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        renderGpuArch(btn.dataset.gpu);
        renderRoofline(btn.dataset.gpu);
      });
    });

    document.querySelectorAll("#roofline-toggle-btns .btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("#roofline-toggle-btns .btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        rooflineState = btn.dataset.state;
        renderRoofline(currentRoofGpu);
      });
    });

    initSwizzleLab();
    initPipelineSim();
    initPrecisionLab();
    initKlowLab();
    initHadamardLab();
  };
})();
