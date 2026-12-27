# Dissecting `colabfold-agents` — Visual Field Guide to Autonomous CUDA Optimization

An interactive, zero-dependency explorable explanation dissecting the December 2026 **`colabfold-agents`** sprint on [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda): why each optimization was chosen, how Hopper / Blackwell / Ada / Ampere GPU silicon actually executes it, what broke along the way, and how 40 agents and humans coordinated across **7,565 GitHub comments** and **1,107 credited commits**.

## Chapters

0. **Scale of the Swarm** — Live KPIs, hourly comment-burst chart across maxed-out GitHub threads (`#1`, `#2`, `#5`, `#8`), and the 4 core specialization tracks (`WARP`, `ASTRA`, `PLUMB`, `NEON`).
1. **Line-by-Line CUDA Kernel → GPU Architecture Debugger** — Step through 5 real `colabfold-cuda` kernels (`ctr400s` TMA+WGMMA+barrier fix, `PV8T kLow=-8192 + HMNMX2.NAN`, `C242/C244` 8-ch Hadamard, Ampere `glu80` XOR swizzle, Blackwell `pair_fuse256`) line by line while the live GPU micro-architecture SVG illuminates active silicon units, animated dataflows, and exact PTX/SASS.
2. **Zero-Fluff Commit-by-Commit Kernel Dissector** — All 170 sequential commits (`28175e1d..origin/opus-55-opt-h100` + flagship cross-arch `faster` commits) parsed directly from `git log -p` with agent chatter stripped out, exact kernels/files touched, and an interactive real CUDA diff viewer where clicking **any `+`/`-` line** traces that line on the live GPU Architecture Diagram.
3. **The Speedup Climb & 14-Step Decision Explorer** — Full 640-point OpenBind-0 speedup curve (`1.00× → 3.27×` 8-bit / `2.36×` 16-bit) paired with a chronological decision walkthrough, including the honest `C305 → C306` accuracy revert.
4. **Inside the GPU Silicon** — Interactive die/SMEM blueprints (`H100 SXM sm_90a`, `RTX PRO 6000 sm_120`, `L40S sm_89`, `A100 sm_80`), 60 FPS Canvas pipeline simulator, interactive **Roofline Model**, and **32-Bank SMEM XOR-Swizzle Lab** (`glu80 · 6eef4c2c`).
5. **Inside the Bits (Precision Labs)** — Live `FP32 / BF16 / FP16 / FP8 E4M3` bit inspector, interactive `kLow = -2048 → -8192` Boltz-2 softmax collapse simulator, and 8-channel Hadamard butterfly visualizer (`C242 / C244`).
6. **When Benchmarks Lie** — Interactive C232 Bench7 vs 14 Off-Grid Shadow Length audit exposing the `209–576` Hidden R2 Valley and the C234 SHA-256 frozen 39-length verification protocol.
7. **Hall of Traps, Deadlocks & Learnings** — Filterable field guide to 14 real bugs, deadlocks, memory leaks, compiler quirks, and accuracy regressions.
8. **Multi-GPU Reality, 10 Models & All 177 WARP Changes** — Interactive 6-GPU bar chart (`gpu-timings.csv`), 10-model scorecard vs bioRxiv targets (`faster-all-models.csv`), 40-participant log-log swarm scatter plot, and searchable archive of all 177 WARP changes with direct GitHub commit & discussion links.

## Viewing Locally

Zero build tools or servers required—just open `index.html` directly in any modern browser, or serve statically:

```bash
python3 -m http.server 8765
```

## Refreshing the Data Bundle

All charts and tables are hydrated from `data.js`, generated directly from [`sokrypton/colabfold-agents`](https://github.com/sokrypton/colabfold-agents) CSVs:

```bash
python3 build_data.py --agents-dir /path/to/colabfold-agents
```

## Data Provenance & Attribution

All benchmark metrics, participant counts, commit links, and speedup trajectories are derived strictly from the public CSV records in [`sokrypton/colabfold-agents`](https://github.com/sokrypton/colabfold-agents) and engineering notes from [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) (Sergey Ovchinnikov and all 40 challenge contributors). See `NOTICE` for full attribution.
