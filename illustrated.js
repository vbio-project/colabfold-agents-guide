/* ==========================================================================
   illustrated.js — The Illustrated OpenBind-0 CUDA Guide
   Interactive Kitchen GPU Model, Thread Mapper, Rosetta Stone, HBM-Trip
   Comparator, and 4 Verbatim OpenBind-0 C306 Line-by-Line Kernel Studios
   ========================================================================== */

(function () {
  "use strict";

  const DOCS = {
    cudaMem:   { label: "CUDA Docs: Memory Hierarchy", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/#memory-hierarchy" },
    cudaGrid:  { label: "CUDA Docs: Thread Hierarchy", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/#thread-hierarchy" },
    cudaShfl:  { label: "CUDA Docs: Warp Shuffle (__shfl_xor_sync)", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/#warp-shuffle-functions" },
    cudaHalf2: { label: "CUDA Math API: __half2 Intrinsics", url: "https://docs.nvidia.com/cuda/cuda-math-api/group__CUDA__MATH____HALF2__ARITHMETIC.html" },
    cudaSync:  { label: "CUDA Docs: __syncthreads & Barriers", url: "https://docs.nvidia.com/cuda/cuda-c-programming-guide/#synchronization-functions" },
    ptxTma:    { label: "PTX ISA: cp.async.bulk.tensor (TMA)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#data-movement-and-conversion-instructions-cp-async-bulk-tensor" },
    ptxWgmma:  { label: "PTX ISA: wgmma.mma_async (Hopper)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-instructions-wgmma-mma" },
    ptxMbar:   { label: "PTX ISA: mbarrier (Async Barriers)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-mbarrier" },
    ptxFence:  { label: "PTX ISA: fence.proxy.async", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-membar" },
    ptxReg:    { label: "PTX ISA: setmaxnreg (Hopper)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#miscellaneous-instructions-setmaxnreg" },
    ptxBarCta: { label: "PTX ISA: barrier.cta.sync (Unaligned)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#parallel-synchronization-and-communication-instructions-bar" },
    ptxFma:    { label: "PTX ISA: fma.rn.relu.f16x2", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#half-precision-floating-point-instructions-fma" },
    ptxShf:    { label: "PTX ISA: shf (Funnel Shift)", url: "https://docs.nvidia.com/cuda/parallel-thread-execution/#logic-and-shift-instructions-shf" },
    ptEinsum:  { label: "PyTorch Docs: torch.einsum", url: "https://pytorch.org/docs/stable/generated/torch.einsum.html" },
    ptSdpa:    { label: "PyTorch Docs: scaled_dot_product_attention", url: "https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html" },
    ptSilu:    { label: "PyTorch Docs: F.silu", url: "https://pytorch.org/docs/stable/generated/torch.nn.functional.silu.html" },
    ptFp8:     { label: "PyTorch Docs: float8_e4m3fn", url: "https://pytorch.org/docs/stable/tensors.html" }
  };

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function renderDocChips(keys) {
    if (!keys || !keys.length) return "";
    return `<div class="doc-links">${keys.map((k) => {
      const d = DOCS[k];
      return d ? `<a class="doc-chip" href="${d.url}" target="_blank" rel="noopener">📖 ${d.label} ↗</a>` : "";
    }).join("")}</div>`;
  }

  /* ========================================================================
     CHAPTER 0.1 — INTERACTIVE KITCHEN / GPU MEMORY HIERARCHY
     ======================================================================== */
  const KITCHEN_PARTS = {
    hbm: {
      title: "HBM3 Global Memory — The Warehouse Across the Street",
      badge: "80 GB · 3.35 TB/s · ~400 cycles away",
      pill: "pill-blue",
      eli5: "Every PyTorch tensor you create (<code>torch.zeros(..., device='cuda')</code>) lives here. It holds 80 GB of ingredients, but walking across the street takes ~400 clock cycles! In PyTorch Eager mode, EVERY single operation walks to the warehouse, grabs tensors, does 1 tiny math op, and walks all the way back.",
      pytorch: "<code>x = x.cuda()</code>, intermediate tensors like <code>gate = x @ Wg.T</code>",
      docs: ["cudaMem"]
    },
    tma: {
      title: "TMA (Tensor Memory Accelerator) — The Automated Conveyor Belt",
      badge: "Hopper sm_90a+ · 1 thread launches whole 2D/3D tile copy",
      pill: "pill-blue",
      eli5: "Before Hopper, chefs had to stop cooking and carry ingredients from the warehouse themselves. Hopper added a dedicated robot conveyor belt (<strong>TMA</strong>): <em>one single thread</em> says <code>tma3(smem, &amp;tensorMap, x, y, c)</code> and the belt automatically fetches an entire 128×64 tile (even auto-filling out-of-bounds edges with zeros!) while the chefs keep multiplying.",
      pytorch: "No direct PyTorch equivalent — PyTorch relies on cuBLAS/Triton under the hood.",
      docs: ["ptxTma"]
    },
    smem: {
      title: "Shared Memory (SMEM) — The Chef's Prep Counter",
      badge: "228 KB per SM on H100 (99 KB on RTX PRO 6000) · ~25 cycles",
      pill: "pill-violet",
      eli5: "A super-fast scratchpad sitting right inside each kitchen (SM), shared by all threads in a block. OpenBind-0’s <code>ctr400s.cuh</code> divides this 228 KB counter into a <strong>4-slot circular ring buffer</strong>: while chefs cook from Slot 0, the TMA conveyor belt refills Slot 1!",
      pytorch: "Hidden from PyTorch — this is the #1 reason fused CUDA kernels beat eager PyTorch by 3×!",
      docs: ["cudaMem"]
    },
    regs: {
      title: "Register File — Each Chef's Two Hands",
      badge: "65,536 × 32-bit per SM · 1 cycle (instant!)",
      pill: "pill-emerald",
      eli5: "Fastest storage on Earth — private to each thread! On Hopper, you can even redistribute hands dynamically: Producer WG 2 only runs the conveyor belt, so it drops to <strong>40 registers</strong> (<code>setmaxnreg.dec</code>), letting Consumer Chefs claim <strong>232 registers</strong> each (<code>setmaxnreg.inc</code>) to hold an entire output tile without spilling!",
      pytorch: "Local Python variables don't map here — in CUDA, variables like <code>float d[104]</code> live right in registers.",
      docs: ["ptxReg", "cudaMem"]
    },
    tc: {
      title: "Tensor Cores (WGMMA) — The Industrial 64×208 Matrix Oven",
      badge: "989 TFLOPS FP16 · 1,979 TFLOPS FP8 on H100",
      pill: "pill-amber",
      eli5: "Normal GPU cores multiply 1 number at a time. A Hopper <strong>Warpgroup Tensor Core (<code>wgmma</code>)</strong> lets 128 threads team up and multiply a <code>64×16</code> tile by a <code>16×208</code> tile in ONE single asynchronous instruction—reading straight from the SMEM prep counter!",
      pytorch: "Triggered automatically inside <code>torch.matmul</code> / <code>F.linear</code> (via cuBLAS), but without custom fusion.",
      docs: ["ptxWgmma"]
    },
    mbar: {
      title: "mbarrier & fence.proxy.async — The Kitchen Order Bell",
      badge: "Hardware phase-flipping counter in SMEM",
      pill: "pill-rose",
      eli5: "When the Conveyor Belt (TMA) and Chefs (WGMMA) work at the same time, how do Chefs avoid grabbing half-delivered ingredients? A 64-bit hardware bell (<code>mbarrier</code>) sits on the counter: the belt tells the bell <em>'ring when 43,008 bytes arrive!'</em> (<code>barExpect</code>). Chefs wait for the ring (<code>barWait</code>), cook, and ring <code>empty</code> when done!",
      pytorch: "PyTorch runs kernels one after another on a stream, so you never manage intra-kernel bells.",
      docs: ["ptxMbar", "ptxFence"]
    }
  };

  function initKitchen() {
    const svgEl = document.getElementById("kitchen-svg");
    const detailEl = document.getElementById("kitchen-detail");
    if (!svgEl || !detailEl) return;

    function render(part) {
      const p = KITCHEN_PARTS[part] || KITCHEN_PARTS.hbm;
      const box = (id, x, y, w, h, title, sub, fill, stroke) => {
        const on = id === part;
        return `
          <g data-kpart="${id}" style="cursor:pointer;" opacity="${on ? 1 : 0.62}">
            <rect x="${x}" y="${y}" width="${w}" height="${h}" rx="12" fill="${fill}" stroke="${stroke}" stroke-width="${on ? 3 : 1.5}"/>
            <text x="${x + 14}" y="${y + 24}" fill="${stroke}" font-size="12" font-weight="700" font-family="var(--font-mono)">${title}</text>
            <text x="${x + 14}" y="${y + 42}" fill="var(--text-muted)" font-size="10.5">${sub}</text>
            ${on ? `<circle cx="${x + w - 14}" cy="${y + 16}" r="5" fill="${stroke}"/>` : ""}
          </g>
        `;
      };

      svgEl.innerHTML = `
        <svg viewBox="0 0 540 315">
          <!-- Warehouse -->
          ${box("hbm", 14, 12, 512, 56, "🏢 HBM3 WAREHOUSE (80 GB · 3.35 TB/s)", "PyTorch tensors live here · ~400 cycles away", "var(--blue-bg)", "var(--blue)")}

          <!-- Inside 1 SM Kitchen -->
          <rect x="14" y="84" width="512" height="220" rx="14" fill="var(--bg-card)" stroke="var(--border-strong)" stroke-dasharray="6,4"/>
          <text x="26" y="102" fill="var(--text-dim)" font-size="10" font-weight="700" font-family="var(--font-mono)">INSIDE 1 OF 132 KITCHENS (H100 SM)</text>

          ${box("tma", 28, 112, 152, 68, "🤖 TMA BELT", "Bulk 2D/3D copy", "var(--blue-bg)", "var(--blue)")}
          ${box("smem", 194, 112, 166, 68, "🧺 SMEM COUNTER", "228 KB · 4 Slots", "var(--violet-bg)", "var(--violet)")}
          ${box("mbar", 374, 112, 138, 68, "🔔 mbarrier", "Order Bell", "var(--rose-bg)", "var(--rose)")}

          ${box("regs", 28, 198, 224, 90, "👐 REGISTERS (Hands)", "65,536 × 32-bit · 1 cycle! (40 vs 232 regs)", "var(--emerald-bg)", "var(--emerald)")}
          ${box("tc", 268, 198, 244, 90, "🔥 WGMMA MATRIX OVEN", "64×208 tile multiply in 1 instruction!", "var(--amber-bg)", "var(--amber)")}

          <!-- Subtle arrows -->
          <path d="M104,68 L104,112" stroke="var(--blue)" stroke-width="2" stroke-dasharray="4,3"/>
          <path d="M180,146 L194,146" stroke="var(--blue)" stroke-width="2"/>
          <path d="M277,180 L277,198" stroke="var(--violet)" stroke-width="2"/>
          <path d="M252,243 L268,243" stroke="var(--emerald)" stroke-width="2"/>
        </svg>
      `;

      svgEl.querySelectorAll("[data-kpart]").forEach((g) => {
        g.addEventListener("click", () => selectPart(g.dataset.kpart));
      });

      detailEl.innerHTML = `
        <span class="pill ${p.pill}">${p.badge}</span>
        <h3 style="margin:0.55rem 0 0.45rem; font-family:var(--font-serif); font-size:1.3rem;">${p.title}</h3>
        <div class="eli5-box" style="margin:0.5rem 0 0.75rem;">
          <div class="eli5-tag">ELI5 Intuition</div>
          <div>${p.eli5}</div>
        </div>
        <div style="font-size:0.88rem; color:var(--text-muted);"><strong>PyTorch mental model:</strong> ${p.pytorch}</div>
        ${renderDocChips(p.docs)}
      `;
    }

    function selectPart(part) {
      document.querySelectorAll("#kitchen-btns .btn").forEach((b) => b.classList.toggle("active", b.dataset.part === part));
      render(part);
    }

    document.querySelectorAll("#kitchen-btns .btn").forEach((b) => {
      b.addEventListener("click", () => selectPart(b.dataset.part));
    });
    render("hbm");
  }

  /* ========================================================================
     CHAPTER 0.2 — INTERACTIVE THREAD / WARP / MATRIX CELL MAPPER
     ======================================================================== */
  function initThreadMapper() {
    const grid = document.getElementById("thread-matrix");
    const insp = document.getElementById("thread-inspector");
    if (!grid || !insp) return;

    let sel = 19; // Row 2, Col 3
    function render() {
      const selWarp = sel >> 5;
      let html = "";
      for (let tid = 0; tid < 64; tid++) {
        const r = Math.floor(tid / 8), c = tid % 8;
        const w = tid >> 5;
        const isSel = tid === sel;
        const sameWarp = w === selWarp;
        const bg = isSel
          ? "var(--amber-bg)"
          : w === 0
            ? (sameWarp ? "var(--blue-bg)" : "var(--bg-soft)")
            : (sameWarp ? "var(--emerald-bg)" : "var(--bg-soft)");
        const bd = isSel ? "var(--amber)" : sameWarp ? (w === 0 ? "var(--blue)" : "var(--emerald)") : "var(--border)";
        html += `<button class="m-cell" data-tid="${tid}" style="background:${bg}; border-color:${bd}; ${isSel ? "border-width:2.5px; font-weight:700;" : ""}" title="out[${r},${c}] · tid=${tid}">${r},${c}</button>`;
      }
      grid.innerHTML = html;
      grid.querySelectorAll(".m-cell").forEach((el) => {
        el.addEventListener("click", () => { sel = +el.dataset.tid; render(); });
      });

      const r = Math.floor(sel / 8), c = sel % 8;
      const warp = sel >> 5;
      const lane = sel & 31;
      insp.innerHTML = `
        <div class="eli5-box blue" style="margin-top:0;">
          <div class="eli5-tag">Selected Cell: out[${r}, ${c}]</div>
          <div style="font-size:0.93rem;">
            In CUDA, <strong>thread #${sel}</strong> (<code>threadIdx.x == ${sel}</code>) wakes up and computes <em>only</em> cell <code>out[${r}, ${c}]</code>—at the exact same nanosecond as the other 63 threads!
          </div>
        </div>
        <div class="grid-3" style="margin-top:0.65rem;">
          <div style="background:var(--bg-soft); border:1px solid var(--border); border-radius:8px; padding:0.65rem;">
            <div class="mono" style="font-size:0.72rem; color:var(--text-muted);">Thread ID</div>
            <div class="mono" style="font-size:1.15rem; font-weight:700; color:var(--amber);">tid = ${sel}</div>
            <div style="font-size:0.74rem; color:var(--text-muted);">1 single chef</div>
          </div>
          <div style="background:var(--bg-soft); border:1px solid var(--border); border-radius:8px; padding:0.65rem;">
            <div class="mono" style="font-size:0.72rem; color:var(--text-muted);">Warp (tid &gt;&gt; 5)</div>
            <div class="mono" style="font-size:1.15rem; font-weight:700; color:${warp === 0 ? "var(--blue)" : "var(--emerald)"};">warp = ${warp}</div>
            <div style="font-size:0.74rem; color:var(--text-muted);">32 lockstep chefs</div>
          </div>
          <div style="background:var(--bg-soft); border:1px solid var(--border); border-radius:8px; padding:0.65rem;">
            <div class="mono" style="font-size:0.72rem; color:var(--text-muted);">Lane (tid &amp; 31)</div>
            <div class="mono" style="font-size:1.15rem; font-weight:700; color:var(--violet);">lane = ${lane}</div>
            <div style="font-size:0.74rem; color:var(--text-muted);">Seat 0..31 in warp</div>
          </div>
        </div>
        <p style="font-size:0.86rem; color:var(--text-muted); margin:0.75rem 0 0;">
          <strong>Bit-shift cheat sheet you'll see in OpenBind-0:</strong> Because 32 = 2⁵ and 128 = 2⁷, CUDA authors write
          <code>tid &gt;&gt; 5</code> instead of <code>tid // 32</code> (Warp ID),
          <code>tid &amp; 31</code> instead of <code>tid % 32</code> (Lane ID), and
          <code>tid &gt;&gt; 7</code> instead of <code>tid // 128</code> (<strong>Warpgroup ID</strong> — 4 warps = 128 threads needed for Hopper <code>wgmma</code>!).
        </p>
        ${renderDocChips(["cudaGrid"])}
      `;
    }
    render();
  }

  /* ========================================================================
     CHAPTER 0.3 — PYTORCH -> CUDA ROSETTA STONE
     ======================================================================== */
  function initRosetta() {
    const tbl = document.getElementById("rosetta-table");
    if (!tbl) return;
    const rows = [
      ["__global__ void myK(...)", "A GPU op like torch.matmul()", "Marks a function launched from CPU that runs simultaneously on thousands of GPU threads.", "cudaGrid"],
      ["__shared__ uint8_t smem[]", "(Hidden inside cuBLAS/FlashAttn)", "The 228 KB 'prep counter' shared by all threads in one block—~15× faster than HBM3.", "cudaMem"],
      ["tid >> 7  /  tid >> 5  /  tid & 31", "Batch/tile slice indices", "Fast integer math for Warpgroup ID (÷128), Warp ID (÷32), and Lane ID (%32).", "cudaGrid"],
      ["half2  /  __hmax2 / __hmul2", "torch.float16 vectorized pair", "Packs TWO FP16 numbers into one 32-bit register so 1 clock cycle does 2 math ops!", "cudaHalf2"],
      ["__shfl_xor_sync(~0u, x, mask)", "torch.max(dim=-1) within 32 lanes", "32 coworkers pass values directly hand-to-hand in 2 cycles—no SMEM trip needed!", "cudaShfl"],
      ["cp.async.bulk.tensor (tma3)", "tensor[c, r:r+128, k:k+64]", "Hopper's robot conveyor belt: 1 thread copies a whole 2D/3D tile straight from HBM → SMEM.", "ptxTma"],
      ["mbarrier (barInit / barWait)", "asyncio.Event() in silicon", "Hardware doorbell in SMEM: rings the exact cycle TMA finishes delivering bytes.", "ptxMbar"],
      ["wgmma.mma_async", "A_tile @ B_tile (Tensor Core)", "128 threads fire Hopper's Matrix Oven asynchronously on tiles sitting in SMEM.", "ptxWgmma"],
      ["setmaxnreg.dec / .inc", "(No PyTorch equivalent)", "Producer hands its spare registers (down to 40) to Consumer chefs (up to 232)!", "ptxReg"],
      ["fence.proxy.async.shared::cta", "torch.cuda.synchronize() (tiny!)", "Tells TMA conveyor belt 'wait—chefs are done writing to the counter before you ship it!'", "ptxFence"]
    ];
    tbl.innerHTML = `
      <thead><tr><th>CUDA Syntax in OpenBind-0</th><th>PyTorch Mental Model</th><th>ELI5 Plain English</th><th>Official Docs</th></tr></thead>
      <tbody>${rows.map(([cu, pt, eli, dk]) => `
        <tr>
          <td><code>${esc(cu)}</code></td>
          <td style="font-size:0.84rem;">${esc(pt)}</td>
          <td style="font-size:0.86rem; color:var(--text-muted);">${eli}</td>
          <td><a class="doc-chip" href="${DOCS[dk].url}" target="_blank" rel="noopener">Docs ↗</a></td>
        </tr>
      `).join("")}</tbody>
    `;
  }

  /* ========================================================================
     CHAPTER 1 — PYTORCH EAGER vs OPENBIND-0 WAREHOUSE TRIPS
     ======================================================================== */
  function initTrips() {
    const diag = document.getElementById("trip-diagram");
    const call = document.getElementById("trip-callout");
    if (!diag || !call) return;

    function render(mode) {
      if (mode === "pytorch") {
        diag.innerHTML = `
          <svg viewBox="0 0 980 210">
            <rect x="14" y="14" width="952" height="44" rx="10" fill="var(--blue-bg)" stroke="var(--blue)"/>
            <text x="490" y="41" text-anchor="middle" fill="var(--blue)" font-size="13" font-weight="700" font-family="var(--font-mono)">🏢 HBM3 WAREHOUSE — 6 ROUND-TRIPS FOR ONE SWIGLU BLOCK!</text>
            ${[
              ["1. x @ W_gate.T", "Writes [T, Hd] to HBM", 24],
              ["2. x @ W_val.T", "Re-reads x! Writes [T, Hd]", 186],
              ["3. F.silu(gate)", "Reads & writes [T, Hd]", 348],
              ["4. gate * val", "Reads 2×, writes [T, Hd]", 510],
              ["5. amax scale", "Reads [T, Hd] again!", 672],
              ["6. quant_fp8()", "Reads & writes e4m3", 826]
            ].map(([t, s, x]) => `
              <path d="M${x + 55},58 L${x + 55},112" stroke="var(--rose)" stroke-width="2.2" stroke-dasharray="4,3"/>
              <path d="M${x + 85},112 L${x + 85},58" stroke="var(--rose)" stroke-width="2.2"/>
              <rect x="${x}" y="112" width="142" height="78" rx="10" fill="var(--rose-bg)" stroke="var(--rose)"/>
              <text x="${x + 71}" y="140" text-anchor="middle" fill="var(--rose)" font-size="11" font-weight="700" font-family="var(--font-mono)">${t}</text>
              <text x="${x + 71}" y="162" text-anchor="middle" fill="var(--text-muted)" font-size="9.5">${s}</text>
            `).join("")}
          </svg>
        `;
        call.className = "eli5-box rose";
        call.innerHTML = `<strong>Why PyTorch Eager is slow:</strong> Even though each math op takes microseconds on an H100, PyTorch launches <strong>6 separate kernels</strong> and writes giant intermediate tensors (<code>[T, 2*Hd]</code>) across the HBM3 street between every single step. Your $30,000 Tensor Cores spend 70%+ of their time waiting on memory traffic!`;
      } else {
        diag.innerHTML = `
          <svg viewBox="0 0 980 210">
            <rect x="14" y="14" width="952" height="44" rx="10" fill="var(--blue-bg)" stroke="var(--blue)"/>
            <text x="490" y="41" text-anchor="middle" fill="var(--blue)" font-size="13" font-weight="700" font-family="var(--font-mono)">🏢 HBM3 WAREHOUSE — READ ONCE IN, WRITE ONCE OUT (ZERO INTERMEDIATE TENSORS!)</text>
            <path d="M120,58 L120,112" stroke="var(--emerald)" stroke-width="3"/>
            <text x="132" y="90" fill="var(--emerald)" font-size="10.5" font-weight="700" font-family="var(--font-mono)">TMA Load x8 + W_interleaved (1×)</text>
            <path d="M860,112 L860,58" stroke="var(--emerald)" stroke-width="3"/>
            <text x="720" y="90" fill="var(--emerald)" font-size="10.5" font-weight="700" font-family="var(--font-mono)">TMA Store out8 (1×)</text>
            <rect x="24" y="112" width="932" height="82" rx="14" fill="var(--emerald-bg)" stroke="var(--emerald)" stroke-width="2"/>
            <text x="490" y="142" text-anchor="middle" fill="var(--emerald)" font-size="13.5" font-weight="700" font-family="var(--font-mono)">ONE FUSED HOPPER KERNEL (upswiglu90.cuh)</text>
            <text x="490" y="168" text-anchor="middle" fill="var(--text)" font-size="12">TMA → SMEM Ring → WGMMA (32 gate + 32 val side-by-side!) → FP32 SiLU(gate)*val in Registers → E4M3 Pack → Done!</text>
          </svg>
        `;
        call.className = "eli5-box emerald";
        call.innerHTML = `<strong>The OpenBind-0 C306 Secret:</strong> All 6 PyTorch lines become <strong>ONE fused kernel</strong>. The giant <code>[T, 2*Hd]</code> intermediate tensor is completely deleted from memory—<code>gate</code> and <code>val</code> meet directly inside the chef’s hands (registers), get multiplied through FP32 SiLU, and get packed to 8-bit E4M3 before ever touching HBM3!`;
      }
    }

    document.querySelectorAll("#trip-toggle .btn").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll("#trip-toggle .btn").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        render(b.dataset.mode);
      });
    });
    render("pytorch");
  }

  /* ========================================================================
     REUSABLE VERBATIM LINE-BY-LINE ILLUSTRATED KERNEL STUDIO ENGINE
     ======================================================================== */
  function makeVisualDiagram(v) {
    // Draws a warm, pastel Elana-Pearl-style tensor + silicon diagram tailored to each step!
    const nodes = v.nodes || [];
    const arrows = v.arrows || [];
    const toneMap = {
      blue:    { bg: "var(--blue-bg)",    bd: "var(--blue)" },
      amber:   { bg: "var(--amber-bg)",   bd: "var(--amber)" },
      violet:  { bg: "var(--violet-bg)",  bd: "var(--violet)" },
      emerald: { bg: "var(--emerald-bg)", bd: "var(--emerald)" },
      rose:    { bg: "var(--rose-bg)",    bd: "var(--rose)" },
      muted:   { bg: "var(--bg-card)",    bd: "var(--border-strong)" }
    };

    const defs = `<defs>${arrows.map((a, i) => {
      const c = (toneMap[a.tone || "blue"] || toneMap.blue).bd;
      return `<marker id="arw-${v.id}-${i}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,1 L9,5 L0,9 z" fill="${c}"/></marker>`;
    }).join("")}</defs>`;

    const boxSvg = nodes.map((n) => {
      const t = toneMap[n.tone || "muted"] || toneMap.muted;
      const op = n.dim ? 0.42 : 1;
      return `
        <g opacity="${op}">
          <rect x="${n.x}" y="${n.y}" width="${n.w}" height="${n.h}" rx="10" fill="${t.bg}" stroke="${t.bd}" stroke-width="${n.hi ? 2.8 : 1.4}"/>
          <text x="${n.x + n.w / 2}" y="${n.y + 22}" text-anchor="middle" fill="${t.bd}" font-size="11" font-weight="700" font-family="var(--font-mono)">${esc(n.title)}</text>
          ${n.sub ? `<text x="${n.x + n.w / 2}" y="${n.y + 40}" text-anchor="middle" fill="var(--text)" font-size="10">${esc(n.sub)}</text>` : ""}
          ${n.sub2 ? `<text x="${n.x + n.w / 2}" y="${n.y + 55}" text-anchor="middle" fill="var(--text-muted)" font-size="9.2" font-family="var(--font-mono)">${esc(n.sub2)}</text>` : ""}
        </g>
      `;
    }).join("");

    const arrowSvg = arrows.map((a, i) => {
      const c = (toneMap[a.tone || "blue"] || toneMap.blue).bd;
      const mx = (a.x1 + a.x2) / 2, my = (a.y1 + a.y2) / 2;
      return `
        <line x1="${a.x1}" y1="${a.y1}" x2="${a.x2}" y2="${a.y2}" stroke="${c}" stroke-width="2.5" stroke-dasharray="${a.dash ? "5,4" : ""}" marker-end="url(#arw-${v.id}-${i})"/>
        ${a.label ? `<rect x="${mx - 54}" y="${my - 10}" width="108" height="18" rx="5" fill="var(--bg-card)" stroke="${c}" stroke-width="1"/>
        <text x="${mx}" y="${my + 2.5}" text-anchor="middle" fill="${c}" font-size="9" font-weight="700" font-family="var(--font-mono)">${esc(a.label)}</text>` : ""}
      `;
    }).join("");

    return `
      <svg viewBox="0 0 540 255">
        ${defs}
        <text x="12" y="18" fill="var(--text-dim)" font-size="9.5" font-weight="700" font-family="var(--font-mono)">${esc(v.caption || "VISUAL EXECUTION STATE")}</text>
        ${boxSvg}
        ${arrowSvg}
      </svg>
    `;
  }

  function mountKernelStudio(containerId, cfg) {
    const root = document.getElementById(containerId);
    if (!root) return;
    let stepIdx = 0;
    let timer = null;

    function stopAuto() {
      if (timer) { clearInterval(timer); timer = null; }
      const pb = root.querySelector(".ks-play");
      if (pb) pb.textContent = "▶ Auto-Walk";
    }

    function render() {
      const st = cfg.steps[stepIdx];
      const pyLinesHtml = cfg.pytorchLines.map((ln, i) => `
        <div class="py-line ${st.pyLines.includes(i) ? "hl" : ""}">${esc(ln)}</div>
      `).join("");

      const cudaLinesHtml = cfg.steps.map((s, i) => `
        <div class="cuda-line ${i === stepIdx ? "active" : ""}" data-si="${i}">
          <span class="cuda-lno">${s.lno}</span>
          <span class="cuda-src">${esc(s.code)}</span>
        </div>
      `).join("");

      const diagHtml = makeVisualDiagram({ ...st.viz, id: `${containerId}-${stepIdx}` });

      root.innerHTML = `
        <div class="card">
          <!-- Step 1: The PyTorch Equivalent You Already Know -->
          <div class="pytorch-box">
            <div class="pytorch-head">
              <span>🐍 PYTORCH EQUIVALENT — ${esc(cfg.pytorchTitle)}</span>
              <span class="pill pill-amber">Highlighted line(s) = what CUDA line ${st.lno} is doing!</span>
            </div>
            ${pyLinesHtml}
          </div>

          <div class="eli5-box blue" style="margin-top:0; margin-bottom:1.1rem;">
            <div class="eli5-tag">Why OpenBind-0 Rewrote This in CUDA</div>
            <div>${cfg.whyCuda}</div>
          </div>

          <!-- Controls -->
          <div style="display:flex; justify-content:space-between; align-items:center; gap:0.6rem; flex-wrap:wrap; margin-bottom:0.85rem;">
            <span class="pill pill-violet">Step ${stepIdx + 1} of ${cfg.steps.length} · ${esc(st.phase)}</span>
            <div class="btn-row">
              <button class="btn ks-prev">← Prev Line</button>
              <button class="btn amber active ks-next">Next Line →</button>
              <button class="btn emerald ks-play">${timer ? "⏸ Pause" : "▶ Auto-Walk"}</button>
              <a class="btn" href="${cfg.githubUrl}" target="_blank" rel="noopener">View Full File on GitHub ↗</a>
            </div>
          </div>

          <!-- Side-by-Side Verbatim CUDA + Visual Diagram + ELI5 -->
          <div class="studio-grid">
            <div class="cuda-box">
              <div class="cuda-head">
                <span>⚡ VERBATIM OPENBIND-0 C306 CODE: <strong>${esc(cfg.file)}</strong></span>
                <span>Click any line</span>
              </div>
              ${cudaLinesHtml}
            </div>

            <div>
              <div class="diagram-frame">${diagHtml}</div>
              <div class="eli5-box" style="margin-top:0;">
                <div class="eli5-tag">ELI5: What Line ${st.lno} Literally Does</div>
                <div style="margin-bottom:0.55rem;">${st.eli5}</div>
                <div style="font-size:0.86rem; color:var(--text-muted); border-top:1px solid var(--amber-border); padding-top:0.5rem;">
                  <strong>PyTorch translation:</strong> ${st.pyMap}
                </div>
              </div>
              ${renderDocChips(st.docs)}
            </div>
          </div>
        </div>
      `;

      root.querySelectorAll(".cuda-line").forEach((el) => {
        el.addEventListener("click", () => { stopAuto(); stepIdx = +el.dataset.si; render(); });
      });
      root.querySelector(".ks-prev").addEventListener("click", () => {
        stopAuto(); stepIdx = (stepIdx - 1 + cfg.steps.length) % cfg.steps.length; render();
      });
      root.querySelector(".ks-next").addEventListener("click", () => {
        stopAuto(); stepIdx = (stepIdx + 1) % cfg.steps.length; render();
      });
      root.querySelector(".ks-play").addEventListener("click", () => {
        if (timer) { stopAuto(); }
        else {
          timer = setInterval(() => { stepIdx = (stepIdx + 1) % cfg.steps.length; render(); }, 3400);
          render();
        }
      });
    }

    render();
  }

  /* ========================================================================
     THE 4 VERBATIM OPENBIND-0 C306 KERNEL WALKTHROUGHS
     ======================================================================== */
  const KERNEL_1_TRIMUL = {
    file: "af3/src/ctr400s.cuh",
    githubUrl: "https://github.com/sokrypton/colabfold-cuda/blob/opus-55-opt-h100/af3/src/ctr400s.cuh",
    pytorchTitle: "Triangle Multiplicative Contraction (bf16 [128, 400, 400] → fp32 accum → bf16)",
    pytorchLines: [
      "# x, y: shape [C=128, N=400, N=400] in bfloat16 (after gating)",
      "# For each channel c, multiply matrix x[c] by y[c].T in fp32:",
      "p = alpha * torch.einsum('crk,csk->crs', x.float(), y.float()).bfloat16()",
      "# Equivalently: p = alpha * torch.bmm(x, y.transpose(-1, -2))"
    ],
    whyCuda: "Standard <code>cuBLASLt</code> batched GEMM wastes time on 400-token shapes (53 μs standalone) because 400 isn't a neat multiple of 128 and cuBLAS doesn't fuse persistent tile scheduling across <code>C=128</code> channels. <code>ctr400s.cuh</code> cuts output into <code>128×208</code> tiles (<code>2×208 = 416</code>!), dedicates 1 thread as a TMA Conveyor Belt, and lets 2 Warpgroups multiply continuously on a 4-slot SMEM counter!",
    steps: [
      {
        lno: "L26–28",
        phase: "1. Prep Counter Budget",
        code: "constexpr int BM=128, BN=208, STAGE=BM*128 + BN*128;\nconstexpr int NST = (232448 - 1024 - 512 - STG) / STAGE; // 4 slots!",
        pyLines: [0],
        eli5: "Before the kernel even compiles, the author measures H100's 228 KB (<code>232,448 B</code>) prep counter! Each tile pair (<code>X: 128×64 bf16</code> + <code>Y: 208×64 bf16</code>) takes ~43 KB, leaving room for <strong>4 conveyor slots</strong> plus a staging tray (<code>STG</code>) for the finished output.",
        pyMap: "Like calculating batch chunk sizes so your DataLoader prefetch queue fits cleanly in RAM.",
        docs: ["cudaMem", "ptEinsum"],
        viz: {
          caption: "H100 SMEM PREP COUNTER LAYOUT (228 KB TOTAL)",
          nodes: [
            { x: 18, y: 36, w: 112, h: 72, title: "Slot 0 (43 KB)", sub: "X 128×64 | Y 208×64", tone: "violet", hi: true },
            { x: 140, y: 36, w: 112, h: 72, title: "Slot 1 (43 KB)", sub: "X 128×64 | Y 208×64", tone: "violet", hi: true },
            { x: 262, y: 36, w: 112, h: 72, title: "Slot 2 (43 KB)", sub: "X 128×64 | Y 208×64", tone: "violet", hi: true },
            { x: 384, y: 36, w: 138, h: 72, title: "Slot 3 (43 KB)", sub: "4-Stage Ring Buffer", tone: "violet", hi: true },
            { x: 18, y: 136, w: 340, h: 86, title: "Output Staging Tray STG (53 KB)", sub: "128 × 208 bf16 tile before TMA store", sub2: "Wait-free drain while next tile starts!", tone: "emerald" },
            { x: 372, y: 136, w: 150, h: 86, title: "8 mbarrier Bells", sub: "4 full[] + 4 empty[]", sub2: "64 bytes total!", tone: "rose" }
          ],
          arrows: []
        }
      },
      {
        lno: "L42–46",
        phase: "2. Roll Call & Setup Bells",
        code: "const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0);\nif (tid == 0) { for (int i=0; i<NST; ++i) { barInit(full+i, 1); barInit(empty+i, 2); } }",
        pyLines: [0],
        eli5: "384 threads arrive in this kitchen and split into <strong>3 Warpgroups of 128 threads</strong> (<code>wg = tid // 128</code> → <code>0, 1, 2</code>). Thread 0 initializes 4 <code>full</code> bells (1 Conveyor Belt rings them) and 4 <code>empty</code> bells (both Chef Warpgroups must ring them before the slot can be reused!).",
        pyMap: "Creating a <code>queue.Queue(maxsize=4)</code> shared between 1 producer worker and 2 consumer workers.",
        docs: ["cudaGrid", "ptxMbar"],
        viz: {
          caption: "384 THREADS = 3 WARPGROUPS (128 THREADS EACH)",
          nodes: [
            { x: 20, y: 40, w: 154, h: 82, title: "WG 0 (tid 0..127)", sub: "Chef A: rows 0..63", sub2: "Rings empty[] bell", tone: "emerald", hi: true },
            { x: 192, y: 40, w: 154, h: 82, title: "WG 1 (tid 128..255)", sub: "Chef B: rows 64..127", sub2: "Rings empty[] bell", tone: "emerald", hi: true },
            { x: 364, y: 40, w: 156, h: 82, title: "WG 2 (tid 256..383)", sub: "TMA Conveyor Belt", sub2: "Rings full[] bell", tone: "blue", hi: true },
            { x: 110, y: 156, w: 320, h: 74, title: "4 full[] Bells (count=1) · 4 empty[] Bells (count=2)", sub: "Initialized by tid==0 + fence.mbarrier_init", tone: "rose", hi: true }
          ],
          arrows: [
            { x1: 442, y1: 122, x2: 360, y2: 156, label: "barInit", tone: "blue" },
            { x1: 97, y1: 122, x2: 185, y2: 156, label: "Consumer", tone: "emerald" }
          ]
        }
      },
      {
        lno: "L56–57",
        phase: "3. L2 Cache Tile Swizzling",
        code: "nt = (r >> 2) & 1;\nmt = (r & 3) ^ (nt << 1) ^ (c & 1); // XOR tile decode balances L2",
        pyLines: [1],
        eli5: "Instead of all 132 kitchens marching through tiles in boring row order (which hammers the same memory partition in L2 cache), a tiny <strong>XOR</strong> shuffles which <code>(mt, nt)</code> tile each kitchen grabs—spreading L2 cache hits evenly across the entire H100 chip!",
        pyMap: "Shuffling DataLoader tile order so multiple GPUs/SMs share cached slices of <code>X</code> and <code>Y</code>.",
        docs: ["cudaGrid"],
        viz: {
          caption: "WHY XOR TILE ORDER? BALANCING L2 CACHE HITS",
          nodes: [
            { x: 24, y: 42, w: 220, h: 175, title: "Output Plane [400×400]", sub: "4 row tiles (mt=0..3) × 2 col tiles (nt=0..1)", sub2: "Each tile = 128 × 208", tone: "blue", hi: true },
            { x: 296, y: 42, w: 222, h: 80, title: "XOR Shuffle (mt ^ nt ^ c)", sub: "Neighbor SMs reuse X & Y in L2!", tone: "amber", hi: true },
            { x: 296, y: 138, w: 222, h: 79, title: "Tail Row Optimization", sub: "mt==3 only has 16 real rows (384..399)", sub2: "Skips idle Chef WG automatically!", tone: "emerald" }
          ],
          arrows: [{ x1: 244, y1: 82, x2: 296, y2: 82, label: "Balanced L2", tone: "amber" }]
        }
      },
      {
        lno: "L63–65",
        phase: "4. Producer Drops Registers to 40",
        code: "if (wg == 2) {\n  asm volatile(\"setmaxnreg.dec.sync.aligned.u32 40;\\n\" ::: \"memory\");\n  if (tid == 256) { // ONLY ONE SINGLE THREAD runs TMA!",
        pyLines: [0],
        eli5: "<strong>Mind-blowing Hopper trick:</strong> Warpgroup 2 isn't doing any matrix math—only <em>one</em> thread (<code>tid == 256</code>) pushes buttons on the TMA conveyor belt! So WG 2 hands back its unused registers (shrinking down to <strong>40 regs/thread</strong>) so Chefs WG 0 & WG 1 can claim <strong>232 regs/thread</strong> without running out!",
        pyMap: "Giving the I/O loader thread tiny memory so the compute threads get huge scratch space.",
        docs: ["ptxReg"],
        viz: {
          caption: "HOPPER DYNAMIC REGISTER REALLOCATION (65,536 POOL)",
          nodes: [
            { x: 24, y: 42, w: 185, h: 180, title: "WG 2: Conveyor Belt", sub: "setmaxnreg.dec → 40 regs!", sub2: "Saves ~24,000 registers!", tone: "blue", hi: true },
            { x: 310, y: 42, w: 208, h: 84, title: "WG 0: Chef A", sub: "setmaxnreg.inc → 232 regs!", sub2: "Holds full 64×208 FP32 accum", tone: "emerald", hi: true },
            { x: 310, y: 138, w: 208, h: 84, title: "WG 1: Chef B", sub: "setmaxnreg.inc → 232 regs!", sub2: "0 register spills to HBM!", tone: "emerald", hi: true }
          ],
          arrows: [
            { x1: 209, y1: 95, x2: 310, y2: 84, label: "Donate Regs", tone: "amber" },
            { x1: 209, y1: 155, x2: 310, y2: 180, label: "Donate Regs", tone: "amber" }
          ]
        }
      },
      {
        lno: "L71–75",
        phase: "5. Automated 3D TMA Tile Copy",
        code: "if (cnt >= NST) barWait(empty + slot, (lap - 1) & 1);\nbarExpect(full + slot, STAGE);\ntma3(st, &p.ma, full+slot, kt*64, mt*BM, c);\ntma3(st + A_T, &p.mb, full+slot, kt*64, nt*BN, c);",
        pyLines: [0, 2],
        eli5: "Thread 256 checks if Slot <code>slot</code> is empty (<code>barWait</code>), arms the <code>full</code> bell for 43,008 bytes (<code>barExpect</code>), and fires TWO robot conveyor belts: one copies <code>x[c, mt*128 : +128, kt*64 : +64]</code> and the other copies <code>y[c, nt*208 : +208, kt*64 : +64]</code>! Columns past 400 are <strong>auto-zeroed by TMA hardware</strong>!",
        pyMap: "Async prefetch of <code>x[c, r0:r0+128, k0:k0+64]</code> and <code>y[c, s0:s0+208, k0:k0+64]</code> with automatic zero-padding.",
        docs: ["ptxTma", "ptxMbar"],
        viz: {
          caption: "CONVEYOR BELT (TID 256) FILLING SMEM SLOT",
          nodes: [
            { x: 18, y: 40, w: 154, h: 82, title: "HBM3: x[c, r, k]", sub: "128×64 bf16 slice", sub2: "Out-of-bounds → 0!", tone: "blue", hi: true },
            { x: 18, y: 142, w: 154, h: 82, title: "HBM3: y[c, s, k]", sub: "208×64 bf16 slice", sub2: "Cols 400..415 → 0!", tone: "amber", hi: true },
            { x: 256, y: 78, w: 162, h: 108, title: "SMEM Slot[slot]", sub: "[ X tile | Y tile ]", sub2: "43,008 bytes total", tone: "violet", hi: true },
            { x: 438, y: 92, w: 88, h: 80, title: "full[slot]", sub: "Rings at", sub2: "43,008 B!", tone: "rose", hi: true }
          ],
          arrows: [
            { x1: 172, y1: 80, x2: 256, y2: 115, label: "tma3(ma)", tone: "blue" },
            { x1: 172, y1: 182, x2: 256, y2: 150, label: "tma3(mb)", tone: "amber" },
            { x1: 418, y1: 132, x2: 438, y2: 132, tone: "rose" }
          ]
        }
      },
      {
        lno: "L94–100",
        phase: "6. Idle-WG Fix (Commits b24171e5 & 88d526c2!)",
        code: "if (isTail && w != owner) {\n  for (int kt=0; kt<p.kt; ++kt)\n    if (lead) { barWait(full+slot, lap&1); barArrive(empty+slot); }\n  asm volatile(\"barrier.cta.sync %0, 128;\\n\" :: \"r\"(1 + w)); continue;\n}",
        pyLines: [1],
        eli5: "On the very last row tile (<code>mt == 3</code>, rows <code>384..399</code>), there are only 16 real rows left—so Chef B has nothing to cook! Chef B still needs to ring the <code>empty</code> bell so the Conveyor Belt doesn't stall forever. <strong>Real Dec 27 bugfix:</strong> Only Chef B's lead thread waits/rings (fixing a parity deadlock!), and the 128 idle threads regroup using <strong>unaligned</strong> <code>barrier.cta.sync</code> (not <code>bar.sync</code>, which requires all 384 threads!).",
        pyMap: "Handling an uneven last slice (16 rows instead of 128) without deadlocking the producer queue.",
        docs: ["ptxBarCta", "ptxMbar"],
        viz: {
          caption: "DEC 27 BUGFIX: TAIL ROW (384..399) SAFE IDLE-WG HANDOFF",
          nodes: [
            { x: 20, y: 40, w: 225, h: 88, title: "Chef A (Owner WG)", sub: "Cooks rows 384..399 normally", sub2: "Only 16 real rows!", tone: "emerald", hi: true },
            { x: 20, y: 146, w: 225, h: 88, title: "Chef B (Idle WG)", sub: "Lead thread drains full→empty", sub2: "barrier.cta.sync (unaligned!)", tone: "rose", hi: true },
            { x: 300, y: 88, w: 220, h: 98, title: "Why b24171e5 + 88d526c2?", sub: "Prevented delayed warps hanging on", sub2: "old parity or aligned bar.sync!", tone: "amber", hi: true }
          ],
          arrows: [{ x1: 245, y1: 190, x2: 300, y2: 148, label: "Safe Sync", tone: "rose" }]
        }
      },
      {
        lno: "L106–115",
        phase: "7. The Matrix Oven Loop (WGMMA)",
        code: "barWait(full + slot, (uint32_t)(lap & 1));\nasm volatile(\"wgmma.fence.sync.aligned;\\n\" ::: \"memory\");\nfor (int ks=0; ks<4; ++ks) smmaN<BN>(kt==0&&ks==0, d, desc128(a0+ks*32), desc128(b0+ks*32));\nasm volatile(\"wgmma.commit_group.sync.aligned;\\n\" ::: \"memory\");\nif (kt >= 1) { wgmma.wait_group 1; if (lead) barArrive(empty + prevSlot); }",
        pyLines: [2, 3],
        eli5: "THIS is the actual matrix multiplication! Once <code>full[slot]</code> rings, Chef A & B fire 4 back-to-back <strong>64×208×16 Tensor Core instructions</strong> (<code>smmaN</code>) accumulating into <code>float d[104]</code> right in their hands! Notice <code>wait_group 1</code>: while the current tile cooks in the Matrix Oven, they release the <em>previous</em> slot back to the Conveyor Belt!",
        pyMap: "<code>d += x_tile @ y_tile.T</code> accumulated in exact FP32—matching cuBLASLt byte for byte!",
        docs: ["ptxWgmma", "ptEinsum"],
        viz: {
          caption: "DOUBLE-OVERLAPPED MATRIX OVEN (WGMMA m64n208k16)",
          nodes: [
            { x: 18, y: 40, w: 146, h: 86, title: "SMEM Slot[slot]", sub: "X 64×64 · Y 208×64", sub2: "4 × k=16 slices", tone: "violet", hi: true },
            { x: 204, y: 40, w: 154, h: 86, title: "🔥 WGMMA Oven", sub: "bf16 × bf16 → fp32", sub2: "4 async ops/tile", tone: "amber", hi: true },
            { x: 394, y: 40, w: 132, h: 86, title: "Regs float d[104]", sub: "Exact FP32 sum", sub2: "Chef's hands!", tone: "emerald", hi: true },
            { x: 110, y: 158, w: 320, h: 72, title: "wgmma.wait_group 1 → barArrive(empty[prev])", sub: "Previous SMEM slot freed while current oven cooks!", tone: "rose", hi: true }
          ],
          arrows: [
            { x1: 164, y1: 83, x2: 204, y2: 83, tone: "violet" },
            { x1: 358, y1: 83, x2: 394, y2: 83, label: "rAcc+=", tone: "emerald" }
          ]
        }
      },
      {
        lno: "L143–149",
        phase: "8. Scale, Pack to BF16, & TMA Store",
        code: "row[4*j] = (al == 1.f) ? packB(v0, v1) : packB(al*v0, al*v1);\nasm volatile(\"fence.proxy.async.shared::cta;\\n\" ::: \"memory\");\nasm volatile(\"barrier.cta.sync %0, 128;\\n\" :: \"r\"(1 + w));\nif (lead) cp.async.bulk.tensor.3d.global.shared::cta [&p.mp, {nt*BN, r0, c}], [stg];",
        pyLines: [2],
        eli5: "All K tiles are summed! Chefs multiply by <code>alpha</code>, pack pairs of FP32 outputs into <code>bfloat16</code> on the staging tray (<code>stg</code>), call <code>fence.proxy.async.shared::cta</code> (<em>'hey TMA robot, our tray is ready!'</em>), and fire a 3D <strong>TMA Store</strong> back to HBM3—then immediately start cooking the next output tile while the store drains in the background!",
        pyMap: "<code>p[c, r0:r0+64, s0:s0+208] = (alpha * d).bfloat16()</code> written asynchronously!",
        docs: ["ptxFence", "ptxTma"],
        viz: {
          caption: "REGISTER → SMEM TRAY → ASYNC TMA STORE TO HBM3",
          nodes: [
            { x: 18, y: 54, w: 132, h: 92, title: "Regs d[104]", sub: "alpha * v", sub2: "packB → bf16", tone: "emerald", hi: true },
            { x: 184, y: 54, w: 158, h: 92, title: "SMEM Tray (stg)", sub: "fence.proxy.async", sub2: "+ barrier.cta.sync", tone: "rose", hi: true },
            { x: 378, y: 54, w: 146, h: 92, title: "HBM3: p[c, r, s]", sub: "3D TMA Store!", sub2: "Drains under next tile", tone: "blue", hi: true }
          ],
          arrows: [
            { x1: 150, y1: 100, x2: 184, y2: 100, tone: "emerald" },
            { x1: 342, y1: 100, x2: 378, y2: 100, label: "TMA Store", tone: "blue" }
          ]
        }
      }
    ]
  };

  const KERNEL_2_TRIATTN = {
    file: "af3/src/flash90.cuh",
    githubUrl: "https://github.com/sokrypton/colabfold-cuda/blob/opus-55-opt-h100/af3/src/flash90.cuh",
    pytorchTitle: "Triangle Self-Attention With Pair Bias (O(N²) attention matrix never materialized!)",
    pytorchLines: [
      "# Q, K, V: [N, H, D=32], pair_bias: [H, N, N] (already transposed for coalesced read!)",
      "logits = (Q @ K.transpose(-1, -2)) * (D ** -0.5) + pair_bias",
      "P = F.softmax(logits, dim=-1)      # PyTorch allocates giant [H, N, N] in HBM!",
      "out = P @ V                        # OpenBind-0 does P@V in FP8->FP16 online!"
    ],
    whyCuda: "At <code>N = 1,400</code>, materializing <code>[N, N]</code> attention weights for every row &amp; head burns gigabytes of HBM bandwidth. <code>flash90.cuh</code> streams K/V tiles through SMEM, keeps the running output <code>o</code> and softmax denominator <code>l</code> in <strong>FP16 registers</strong> (<code>PVAcc</code>) for <strong>2× Hopper Tensor Core throughput</strong>, and guards every tile against FP16 overflow (<code>65,504</code>) with a lossless FP32 retry.",
    steps: [
      {
        lno: "L825–831",
        phase: "1. Fast Bitwise Overflow Check",
        code: "uint32_t m = (l[side] & 0x7c007c00u) + 0x04000400u;\nfor (int et=0; et<4; ++et)\n  m |= (o[2*et + side] & 0x7c007c00u) + 0x04000400u;\nreturn (m & 0x80008000u) != 0u;",
        pyLines: [3],
        eli5: "<strong>Genius bit-hack explained simply!</strong> In FP16, the 5 exponent bits sit at mask <code>0x7c00</code>. An Inf or NaN has all 5 exponent bits set to <code>11111</code>. If you add <code>1</code> (<code>0x0400</code>) to those exponent bits, ONLY <code>11111 + 1</code> carries over into the sign bit <code>0x8000</code>! So this checks <strong>10 FP16 numbers for Inf/NaN at once</strong> using pure integer bitwise ops!",
        pyMap: "<code>torch.isinf(out).any() or torch.isnan(out).any()</code> — executed in 5 integer clock cycles!",
        docs: ["cudaHalf2", "ptSdpa"],
        viz: {
          caption: "FP16 EXPONENT OVERFLOW DETECTOR (0x7c00 + 0x0400 → 0x8000)",
          nodes: [
            { x: 20, y: 40, w: 235, h: 86, title: "Normal FP16 (exp < 31)", sub: "exp bits: 01110 + 00001 = 01111", sub2: "Bit 15 stays 0 → SAFE ✓", tone: "emerald", hi: true },
            { x: 280, y: 40, w: 240, h: 86, title: "Inf / NaN FP16 (exp == 31)", sub: "exp bits: 11111 + 00001 = carry!", sub2: "Bit 15 flips to 1 → RETRY IN FP32!", tone: "rose", hi: true },
            { x: 70, y: 152, w: 400, h: 76, title: "Checks 2 FP16 lanes in parallel per uint32_t!", sub: "0x7c007c00u + 0x04000400u tests both halves in 1 instruction", tone: "amber", hi: true }
          ],
          arrows: []
        }
      },
      {
        lno: "L833–834",
        phase: "2. The Subtle __hadd2 Trap (And HMNMX2.NAN Fix!)",
        code: "// Original flash90 sideSum (false-overflowed when l > 31k at N>=1400!):\n// return __hadd2(__hadd2(r[0], r[1]) + __hadd2(r[2], r[3]), l[side]);\n// Fixed PR #88: 4-op __hmax2_nan(__habs2(...)) — exact same cost, 0 false retries!",
        pyLines: [2, 3],
        eli5: "To check if any output register hit Inf/NaN, an earlier version simply <em>added</em> all 4 output registers plus the softmax sum <code>l</code> together (if one is Inf, the sum is Inf). <strong>The trap:</strong> At <code>N ≥ 1,400</code>, <code>l</code> alone can be <code>46,000</code>—so adding 5 perfectly valid finite numbers crossed FP16's <code>65,504</code> ceiling and triggered fake retries! Switching to <code>__hmax2_nan(|x|, |y|)</code> costs the exact same 4 instructions and ONLY fires on real Inf/NaN.",
        pyMap: "Replacing <code>torch.isfinite(x.sum())</code> (can overflow!) with <code>torch.isfinite(x.abs().max())</code>.",
        docs: ["cudaHalf2"],
        viz: {
          caption: "WHY SUMMING OVERFLOWS FP16 (65,504) WHILE ABS-MAX NEVER DOES",
          nodes: [
            { x: 20, y: 44, w: 235, h: 175, title: "❌ __hadd2 Sum Tree", sub: "r0..r3 (~25,000) + l (46,000)", sub2: "= 71,000 > 65,504 → FAKE INF!", tone: "rose", hi: true },
            { x: 285, y: 44, w: 235, h: 175, title: "✓ __hmax2_nan(|x|, |y|)", sub: "max(|r0..r3|, |l|) = 46,000", sub2: "Finite! Fires ONLY on real Inf/NaN", tone: "emerald", hi: true }
          ],
          arrows: []
        }
      },
      {
        lno: "L847–854",
        phase: "3. Online Softmax Rescaling (scaleH)",
        code: "FL90_DEVI void scaleH(__half2 c0h, __half2 c1h) {\n  for (int et = 0; et < 4; ++et) {\n    o[2*et]     = asU32(__hmul2(asH2(o[2*et]),     c0h));\n    o[2*et + 1] = asU32(__hmul2(asH2(o[2*et + 1]), c1h));\n  }\n  l[0] = asU32(__hmul2(asH2(l[0]), c0h)); l[1] = asU32(__hmul2(asH2(l[1]), c1h));\n}",
        pyLines: [2, 3],
        eli5: "This is the magic of <strong>FlashAttention</strong> in 6 lines! Suppose Tile 0 had max logit <code>5.0</code>, and suddenly Tile 1 has a bigger max logit <code>8.0</code>. Instead of recomputing Tile 0 from scratch, you just multiply your old running sum <code>o</code> and denominator <code>l</code> by <code>c = exp(5 - 8)</code> right inside registers—two FP16 values per clock via <code>__hmul2</code>!",
        pyMap: "<code>scale = torch.exp(m_old - m_new); out *= scale; l *= scale</code>",
        docs: ["cudaHalf2", "ptSdpa"],
        viz: {
          caption: "ONLINE FLASH-ATTENTION RESCALE IN REGISTERS (0 HBM TRIPS)",
          nodes: [
            { x: 18, y: 44, w: 152, h: 86, title: "Old Running Sum", sub: "o_old, l_old", sub2: "Based on m_old = 5.0", tone: "blue" },
            { x: 196, y: 44, w: 152, h: 86, title: "Rescale (__hmul2)", sub: "× exp(5.0 - 8.0)", sub2: "2 FP16/clock!", tone: "amber", hi: true },
            { x: 374, y: 44, w: 150, h: 86, title: "Updated o, l", sub: "Now aligned to m=8.0!", sub2: "Ready for + P_new @ V", tone: "emerald", hi: true },
            { x: 80, y: 156, w: 380, h: 72, title: "Why 2 sides (c0h, c1h)?", sub: "Each Hopper WGMMA fragment holds 2 query rows per thread (row i & row i+8)!", tone: "violet" }
          ],
          arrows: [
            { x1: 170, y1: 87, x2: 196, y2: 87, tone: "blue" },
            { x1: 348, y1: 87, x2: 374, y2: 87, tone: "emerald" }
          ]
        }
      },
      {
        lno: "Producer ↔ Consumer",
        phase: "4. Coalesced biasT Contract (goutgGin90 ↔ flash90)",
        code: "// goutgGin90K writes pair bias ALREADY transposed (biasT) for flash90!\n// PR #88 fix: added && !FUSE_GIN.swapBias && (s8New4(n) || s8Q4(n))\n// so producer & consumer NEVER disagree on layout!",
        pyLines: [0, 1],
        eli5: "In PyTorch, <code>bias.transpose(-1, -2).contiguous()</code> launches an entire extra memory-copy kernel. OpenBind-0 has the previous kernel (<code>goutgGin90</code>) write the pair bias <strong>already pre-transposed</strong> in the exact layout <code>flash90</code> wants to read—saving both a kernel launch and uncoalesced 2-byte strided writes!",
        pyMap: "Fusing <code>bias = proj(pair).transpose(-1, -2)</code> directly into the previous layer's output store.",
        docs: ["cudaMem", "ptSdpa"],
        viz: {
          caption: "PRODUCER–CONSUMER LAYOUT CONTRACT (goutgGin90 → flash90)",
          nodes: [
            { x: 18, y: 52, w: 205, h: 112, title: "goutgGin90 (Producer)", sub: "Writes pair bias pre-transposed", sub2: "Coalesced 16B stores!", tone: "amber", hi: true },
            { x: 318, y: 52, w: 205, h: 112, title: "flash90 (Consumer)", sub: "Reads bias directly into QKᵀ", sub2: "Zero separate transpose kernel!", tone: "violet", hi: true },
            { x: 96, y: 186, w: 350, h: 52, title: "Shared Predicate Rule: producer_swapped == consumer_expects", sub: "Fixed Boltz-2 & off-grid 8-bit strided stores bit-identically!", tone: "emerald" }
          ],
          arrows: [{ x1: 223, y1: 108, x2: 318, y2: 108, label: "Pre-Transposed", tone: "emerald" }]
        }
      }
    ]
  };

  const KERNEL_3_SWIGLU = {
    file: "af3/src/upswiglu90.cuh",
    githubUrl: "https://github.com/sokrypton/colabfold-cuda/blob/opus-55-opt-h100/af3/src/upswiglu90.cuh",
    pytorchTitle: "Fused FP8 SwiGLU Up-Projection (Deletes the giant [T, 2*Hd] intermediate!)",
    pytorchLines: [
      "# x8: [T, K] in FP8 E4M3,  W_gate & W_val: [Hd, K] in FP8 E4M3",
      "gate = (x8.float() @ W_gate.float().T) * scIn   # [T, Hd]",
      "val  = (x8.float() @ W_val.float().T)  * scIn   # [T, Hd]",
      "y    = F.silu(gate) * val                        # Kept in exact FP32!",
      "out8 = quantize_e4m3(y * scOut)                  # [T, Hd] in FP8 E4M3"
    ],
    whyCuda: "In PyTorch (and stock cuBLASLt), computing SwiGLU writes a massive <code>[T, 2*Hd]</code> FP16 tensor to HBM3, then launches a second kernel to read it back, apply <code>SiLU(gate)*val</code>, and quantize to FP8. <code>upswiglu90.cuh</code> interleaves <code>W_gate</code> and <code>W_val</code> into <code>[32 gate, 32 val]</code> stripes offline so every WGMMA output tile holds BOTH <code>gate</code> and <code>val</code> right in registers!",
    steps: [
      {
        lno: "L54–60",
        phase: "1. The Interleaved Weight Trick",
        code: "struct Params {\n  CUtensorMap tmX;  // [T][K] e4m3\n  CUtensorMap tmW;  // [2*Hd][K] e4m3 (64-row tiles: [32 gate, 32 val]!)\n  uint8_t* out8;    // [T][Hd] e4m3\n  int T, Hd, K; float scIn, scOut;\n};",
        pyLines: [0, 1, 2],
        eli5: "<strong>The smartest data-layout trick in the repo!</strong> Normally, <code>W_gate</code> is stacked on top of <code>W_val</code>, so column <code>j</code> of <code>gate</code> and column <code>j</code> of <code>val</code> are computed by <em>different</em> thread blocks! By shuffling the weights once at model load into alternating <code>[32 gate rows | 32 val rows]</code> blocks, the <strong>exact same thread</strong> computes both <code>gate[j]</code> AND <code>val[j]</code> in its own hands!",
        pyMap: "Interleaving <code>torch.cat([W_gate, W_val])</code> in 32-row chunks once when loading weights.",
        docs: ["ptSilu", "ptFp8"],
        viz: {
          caption: "INTERLEAVED WEIGHT LAYOUT: [32 GATE | 32 VAL] PER 64-COL TILE",
          nodes: [
            { x: 18, y: 40, w: 148, h: 86, title: "Normal Layout ❌", sub: "[ All W_gate ]", sub2: "[ All W_val ] (Far apart!)", tone: "rose" },
            { x: 196, y: 40, w: 158, h: 86, title: "upswiglu90 tmW ✓", sub: "[32 gate | 32 val]", sub2: "Side-by-side in 1 tile!", tone: "emerald", hi: true },
            { x: 382, y: 40, w: 140, h: 86, title: "Same Chef Hands!", sub: "rGate & rVal meet", sub2: "0 HBM intermediate!", tone: "amber", hi: true },
            { x: 46, y: 154, w: 448, h: 72, title: "Serves BOTH BN=64 (short T ≤ 448) AND BN=128 (long T > 448)!", sub: "One single offline weight layout works for every protein length!", tone: "blue" }
          ],
          arrows: [{ x1: 354, y1: 83, x2: 382, y2: 83, label: "WGMMA", tone: "emerald" }]
        }
      },
      {
        lno: "L70–82",
        phase: "2. 2D TMA Load + Hardware Barrier Helpers",
        code: "mbar_expect(bar, bytes); // arm SMEM bell for exact byte count\ntma_load_2d(dst, &p.tmX, bar, k0, m0);\n// PTX: cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes",
        pyLines: [0],
        eli5: "These tiny 3-line helpers wrap Hopper's raw PTX instructions so the main loop reads cleanly! <code>smem_u32(ptr)</code> converts a 64-bit C++ pointer into a compact 32-bit SMEM offset, <code>mbar_expect</code> arms the kitchen bell, and <code>tma_load_2d</code> streams 8-bit FP8 tiles of <code>X</code> and interleaved <code>W</code> straight from HBM3 onto the SMEM counter.",
        pyMap: "Async prefetch of 2D FP8 tiles <code>x8[m0:m0+BM, k0:k0+128]</code> &amp; <code>W[n0:n0+BN, k0:k0+128]</code>.",
        docs: ["ptxTma", "ptxMbar"],
        viz: {
          caption: "STREAMING FP8 E4M3 TILES VIA 2D TMA CONVEYOR",
          nodes: [
            { x: 20, y: 48, w: 152, h: 80, title: "tmX (FP8 E4M3)", sub: "1 byte/element!", sub2: "2× less BW than BF16", tone: "blue", hi: true },
            { x: 20, y: 146, w: 152, h: 80, title: "tmW ([32g|32v])", sub: "1 byte/element!", sub2: "Interleaved weights", tone: "amber", hi: true },
            { x: 266, y: 88, w: 248, h: 98, title: "SMEM Ring Buffer + mbarrier", sub: "mbar_wait(bar, phase) wakes Chefs", sub2: "exact cycle TMA bytes arrive!", tone: "violet", hi: true }
          ],
          arrows: [
            { x1: 172, y1: 88, x2: 266, y2: 120, label: "tma_load_2d", tone: "blue" },
            { x1: 172, y1: 186, x2: 266, y2: 152, label: "tma_load_2d", tone: "amber" }
          ]
        }
      },
      {
        lno: "L25–41",
        phase: "3. Power-of-Two Weight Drop (FP16-Accum Safety)",
        code: "inline int w8DropUp(int liveM) { return diffHacc8Active(liveM) ? 6 : 0; }\ninline float w8Top(int drop) { return drop > 0 ? ldexpf(448.f, -drop) : 448.f; }",
        pyLines: [3, 4],
        eli5: "<strong>Why scale by a power of 2 (<code>ldexpf(448.f, -6) = 7.0</code>)?</strong> For long inputs (<code>liveM ≥ 2049</code>), OpenBind-0 switches diffusion GEMMs to faster FP16 accumulators—which overflow past 65,504. Scaling weights down by <code>2⁻⁶</code> on the host shifts ONLY the floating-point exponent (<strong>zero mantissa rounding error!</strong>), giving 64× extra accumulator headroom!",
        pyMap: "Multiplying weights by <code>2.0 ** -6</code> before FP8 matmul, then folding <code>2.0 ** +6</code> back into <code>scIn</code>.",
        docs: ["ptFp8"],
        viz: {
          caption: "LOSSLESS EXPONENT SHIFT: ldexpf(448, -6) = 64× OVERFLOW HEADROOM",
          nodes: [
            { x: 20, y: 48, w: 228, h: 162, title: "FP8 E4M3 Max = 448", sub: "Mantissa bits unchanged!", sub2: "Exponent shifted by −6 (÷64)", tone: "amber", hi: true },
            { x: 292, y: 48, w: 228, h: 162, title: "FP16 Accumulator Safe!", sub: "Stays well below 65,504", sub2: "Active only above 2,048 rows!", tone: "emerald", hi: true }
          ],
          arrows: [{ x1: 248, y1: 128, x2: 292, y2: 128, label: "÷64 Exact", tone: "emerald" }]
        }
      },
      {
        lno: "L2–5 & L90",
        phase: "4. Fused FP32 SiLU + Quantize + TMA Store",
        code: "// In registers: gate = acc[0..31] * scIn, val = acc[32..63] * scIn\n// out8 = cvt_e4m3( (gate / (1.f + expf(-gate))) * val * scOut );\ntma_store_2d(&tmOut, stg, n0, m0); tma_commit();",
        pyLines: [3, 4],
        eli5: "Because <code>gate</code> and <code>val</code> live right next to each other in each thread's registers, the chef computes <code>SiLU(gate) * val</code> in full <strong>FP32 precision</strong> (preserving accuracy!), packs the result into 1-byte FP8 E4M3, and ships ONLY the final <code>[T, Hd]</code> tensor back to HBM3—the <code>[T, 2*Hd]</code> FP16 tensor never existed!",
        pyMap: "Fusing <code>F.silu(gate) * val</code> + <code>.to(torch.float8_e4m3fn)</code> right inside the matmul epilogue.",
        docs: ["ptSilu", "ptxTma", "ptFp8"],
        viz: {
          caption: "EPILOGUE IN REGISTERS → SINGLE 1-BYTE E4M3 WRITE",
          nodes: [
            { x: 18, y: 48, w: 148, h: 90, title: "rGate & rVal", sub: "Both in FP32 regs", sub2: "from interleaved W", tone: "emerald", hi: true },
            { x: 196, y: 48, w: 154, h: 90, title: "FP32 SiLU · Val", sub: "gate/(1+e^-gate)*val", sub2: "× scOut → E4M3", tone: "amber", hi: true },
            { x: 380, y: 48, w: 144, h: 90, title: "HBM3: out8[T,Hd]", sub: "tma_store_2d", sub2: "HALF the size of [T,2Hd]!", tone: "blue", hi: true }
          ],
          arrows: [
            { x1: 166, y1: 93, x2: 196, y2: 93, tone: "emerald" },
            { x1: 350, y1: 93, x2: 380, y2: 93, label: "E4M3 Store", tone: "blue" }
          ]
        }
      }
    ]
  };

  const KERNEL_4_TOK90 = {
    file: "af3/src/tok90.cuh",
    githubUrl: "https://github.com/sokrypton/colabfold-cuda/blob/opus-55-opt-h100/af3/src/tok90.cuh",
    pytorchTitle: "Diffusion Token Attention Softmax (Runs 200 steps × 5 samples = 1,000× per fold!)",
    pytorchLines: [
      "# S: attention logits Q @ K.T + bias for one key tile (already multiplied by log2(e))",
      "m_tile = S.max(dim=-1).values",
      "u_new  = torch.maximum(peaks, torch.clamp(m_tile, min=-8192.0))  # Guard -inf!",
      "acc   *= torch.exp2(peaks - u_new)                                # Rescale old sum",
      "P      = torch.exp2(S - u_new)                                    # Softmax weights",
      "acc   += P @ V"
    ],
    whyCuda: "Called 1,000 times during diffusion! Standard online softmax recomputes row-max and rescales <code>acc</code> on <em>every single key tile</em>. <code>tok90.cuh</code> adds 3 jaw-dropping tricks: (1) <strong>Speculative threshold skipping</strong> (only rescale if a tile actually jumps high!), (2) <strong>Bit-hack power-of-2 rescaling</strong> without calling <code>exp()</code>, and (3) <strong>Software-folded <code>ex2.approx.f16x2</code></strong> computing 2 exponentials per clock!",
    steps: [
      {
        lno: "L1920",
        phase: "1. Speculative Skip (__any_sync)",
        code: "if (FIRST_M || __any_sync(~0u, __hgtu2_mask(x0, low(thresholdH)) | __hgtu2_mask(x1, high(thresholdH)))) {",
        pyLines: [1],
        eli5: "<strong>Genius lazy shortcut!</strong> Normally FlashAttention finds the row max and rescales your accumulator on EVERY tile. Here, the warp asks: <em>'Did ANY of our 32 threads see a logit above our safety threshold (<code>u + 22.5</code>)?'</em> (<code>__any_sync</code>). If NO—we skip the entire max-reduction AND rescaling block completely! Zero work!",
        pyMap: "<code>if (S_tile &gt; threshold).any():  # skip expensive rescale on 80%+ of tiles!</code>",
        docs: ["cudaShfl", "cudaHalf2"],
        viz: {
          caption: "SPECULATIVE SOFTMAX: SKIP RESCALING WHENEVER LOGITS STAY BELOW THRESHOLD",
          nodes: [
            { x: 20, y: 48, w: 228, h: 162, title: "All 32 Lanes ≤ thresholdH", sub: "__any_sync() == false", sub2: "SKIP max & rescale completely! ⚡", tone: "emerald", hi: true },
            { x: 290, y: 48, w: 230, h: 162, title: "Any Lane > thresholdH", sub: "__any_sync() == true", sub2: "Run warp max + safe rescale ↓", tone: "amber", hi: true }
          ],
          arrows: []
        }
      },
      {
        lno: "L1921–1923",
        phase: "2. 2-Cycle Warp-Shuffle Max",
        code: "__half2 both = __hmax2_nan(__lows2half2(x0, x1), __highs2half2(x0, x1));\nboth = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 1));\nboth = __hmax2_nan(both, __shfl_xor_sync(~0u, both, 2));",
        pyLines: [1],
        eli5: "In Hopper's WGMMA layout, 4 neighboring threads share the keys of one query row. Those 4 threads swap their local max values directly hand-to-hand across the warp crossbar (<code>lane ^ 1</code>, then <code>lane ^ 2</code>) in just <strong>2 shuffle instructions</strong>—finding the exact tile max without touching SMEM!",
        pyMap: "<code>m_tile = S_tile.max(dim=-1)</code> across 4 threads holding 1 row.",
        docs: ["cudaShfl", "cudaHalf2"],
        viz: {
          caption: "4-THREAD BUTTERFLY MAX VIA __shfl_xor_sync (ZERO SMEM!)",
          nodes: [
            { x: 20, y: 44, w: 112, h: 72, title: "Lane 0", sub: "max(k0..k15)", tone: "blue", hi: true },
            { x: 148, y: 44, w: 112, h: 72, title: "Lane 1", sub: "max(k16..k31)", tone: "blue", hi: true },
            { x: 276, y: 44, w: 112, h: 72, title: "Lane 2", sub: "max(k32..k47)", tone: "violet", hi: true },
            { x: 404, y: 44, w: 112, h: 72, title: "Lane 3", sub: "max(k48..k63)", tone: "violet", hi: true },
            { x: 110, y: 156, w: 320, h: 72, title: "Step 1: XOR 1 (0↔1, 2↔3) · Step 2: XOR 2 (0↔2, 1↔3)", sub: "All 4 lanes now hold identical row max in 4 clocks!", tone: "emerald", hi: true }
          ],
          arrows: [
            { x1: 76, y1: 116, x2: 190, y2: 156, tone: "blue" },
            { x1: 460, y1: 116, x2: 350, y2: 156, tone: "violet" }
          ]
        }
      },
      {
        lno: "L1937",
        phase: "3. The Famous kLow = -8192.f Guard (PR #87!)",
        code: "const __half2 kLow = __float2half2_rn(-8192.f); // was -2048.f in early NEON!",
        pyLines: [2],
        eli5: "Why clamp the running max at <code>-8192.f</code>? If an entire tile is masked out, its max is <code>-INFINITY</code>, and <code>(-inf) - (-inf) = NaN</code>! Earlier code clamped at <code>-2048.f</code>, which worked on OpenBind-0—but <strong>Boltz-2 diffusion head 4 has real logits of <code>-2,344</code></strong>, so <code>-2048</code> crushed every softmax weight to 0 and forced 21/21 retries! At <code>-8192.f</code>, FP16 ULP is still ≤ 4 while covering 4× deeper negative logits cleanly.",
        pyMap: "<code>u_clamped = torch.clamp(u_new, min=-8192.0)  # prevent -inf - (-inf) = NaN</code>",
        docs: ["cudaHalf2"],
        viz: {
          caption: "WHY -8192.f FIXED 21/21 BOLTZ-2 RETRIES (2.26× SPEEDUP!)",
          nodes: [
            { x: 18, y: 46, w: 238, h: 170, title: "❌ Old kLow = -2048.f", sub: "Boltz-2 peak = -2,344 < -2,048", sub2: "exp2(-2344 - (-2048)) = 0 → l=0!", tone: "rose", hi: true },
            { x: 284, y: 46, w: 238, h: 170, title: "✓ Fixed kLow = -8192.f", sub: "Boltz-2 peak = -2,344 > -8,192", sub2: "exp2(0) = 1.0 → 0 retries! ✓", tone: "emerald", hi: true }
          ],
          arrows: []
        }
      },
      {
        lno: "L1940–1944",
        phase: "4. Integer Power-of-2 Rescale Without Calling exp()!",
        code: "asm(\"fma.rn.relu.f16x2 %0, %1, %2, %3;\" : \"=r\"(sc) : \"r\"(peaks - uNew), \"r\"(0x00400040u), \"r\"(0x06400640u));\nasm(\"shf.l.clamp.b32 %0, 0, %1, 4;\" : \"=r\"(sc) : \"r\"(sc));\nacc.scaleH(__low2half2(sch), __high2half2(sch));",
        pyLines: [3],
        eli5: "<strong>Prepare to have your mind blown!</strong> Because <code>peaks</code> and <code>uNew</code> are rounded to integers, <code>2^(peaks - uNew)</code> is an <strong>exact power of 2</strong>—which in FP16 just means putting <code>(peaks - uNew)</code> directly into the 5 exponent bits! Instead of calling slow <code>exp2()</code>, one <code>fma.rn.relu.f16x2</code> + one bit-shift (<code>shf.l</code>) synthesizes the exact FP16 rescale factor in <strong>2 clock cycles</strong>!",
        pyMap: "Computing <code>2.0 ** (peaks - u_new)</code> by stuffing the integer directly into the float exponent bits!",
        docs: ["ptxFma", "ptxShf", "cudaHalf2"],
        viz: {
          caption: "COMPUTING 2^(Δ) IN 2 CLOCKS BY WRITING STRAIGHT TO FP16 EXPONENT BITS",
          nodes: [
            { x: 18, y: 48, w: 152, h: 90, title: "Integer Δ = m_old−m_new", sub: "e.g. Δ = -3", sub2: "(from ceilf())", tone: "blue", hi: true },
            { x: 196, y: 48, w: 156, h: 90, title: "fma.relu + shf.l 4", sub: "Places (15+Δ) into", sub2: "FP16 exponent bits!", tone: "amber", hi: true },
            { x: 378, y: 48, w: 144, h: 90, title: "Exact FP16 = 0.125", sub: "2^(-3) = 0.125!", sub2: "NO exp2() call needed!", tone: "emerald", hi: true }
          ],
          arrows: [
            { x1: 170, y1: 93, x2: 196, y2: 93, tone: "blue" },
            { x1: 352, y1: 93, x2: 378, y2: 93, label: "2 Cycles!", tone: "emerald" }
          ]
        }
      },
      {
        lno: "L1947 & L1957",
        phase: "5. Software-Folded ex2 (2 Exps Per Clock!)",
        code: "asm(\"mul.rn.f16x2 %0, %1, %2;\" : \"=r\"(bFold) : \"r\"(uNew), \"r\"(0x80408040u));\nfor (int kk=0; kk<keys/16; ++kk)\n  z[0] = fl90::ex2h2Fold192s(z[0], b0); // 2× exp2 in FP16!",
        pyLines: [4, 5],
        eli5: "Instead of subtracting <code>uNew</code> from every single key score and then calling slow FP32 <code>expf()</code>, <code>tok90</code> pre-folds <code>bFold = -uNew * scale</code> ONCE per tile, then blasts through all keys calling <code>ex2h2Fold192s</code>—evaluating <strong>two base-2 exponentials per instruction</strong> right before feeding Hopper's <code>P @ V</code> Tensor Core!",
        pyMap: "<code>P = torch.exp2(S - u_new)</code> computed 2 elements at a time with zero subtraction overhead!",
        docs: ["cudaHalf2", "ptSdpa"],
        viz: {
          caption: "SOFTWARE-FOLDED EX2 PIPELINE → DIRECT TO WGMMA P·V",
          nodes: [
            { x: 18, y: 50, w: 152, h: 88, title: "Pre-fold bFold", sub: "uNew × (-scale)", sub2: "Computed 1× per tile!", tone: "amber", hi: true },
            { x: 198, y: 50, w: 156, h: 88, title: "ex2h2Fold192s", sub: "HFMA2 + EX2.F16x2", sub2: "2 softmax weights/op!", tone: "violet", hi: true },
            { x: 382, y: 50, w: 142, h: 88, title: "🔥 WGMMA P @ V", sub: "Accumulates right into", sub2: "acc in registers!", tone: "emerald", hi: true }
          ],
          arrows: [
            { x1: 170, y1: 94, x2: 198, y2: 94, label: "b0, b1", tone: "amber" },
            { x1: 354, y1: 94, x2: 382, y2: 94, label: "P weights", tone: "emerald" }
          ]
        }
      }
    ]
  };

  /* ========================================================================
     CHROME (THEME TOGGLE, SCROLL PROGRESS, NAV ACTIVE STATE)
     ======================================================================== */
  function initChrome() {
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "light";
        const next = cur === "light" ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", next);
        btn.textContent = next === "light" ? "☾ Dark Mode" : "☀ Light Paper";
      });
    }

    const prog = document.getElementById("read-progress");
    const sections = [...document.querySelectorAll("section[id]")];
    const links = [...document.querySelectorAll("#nav-links a[href^='#']")];
    window.addEventListener("scroll", () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      if (prog) prog.style.width = (max > 0 ? (window.scrollY / max) * 100 : 0).toFixed(1) + "%";
      let activeId = sections[0] ? sections[0].id : "";
      sections.forEach((s) => { if (window.scrollY >= s.offsetTop - 160) activeId = s.id; });
      links.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + activeId));
    });
  }

  /* ========================================================================
     BOOT
     ======================================================================== */
  document.addEventListener("DOMContentLoaded", () => {
    initChrome();
    initKitchen();
    initThreadMapper();
    initRosetta();
    initTrips();
    mountKernelStudio("studio-trimul", KERNEL_1_TRIMUL);
    mountKernelStudio("studio-triattn", KERNEL_2_TRIATTN);
    mountKernelStudio("studio-swiglu", KERNEL_3_SWIGLU);
    mountKernelStudio("studio-tok90", KERNEL_4_TOK90);
  });
})();
