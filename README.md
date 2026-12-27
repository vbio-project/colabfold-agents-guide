# The Illustrated OpenBind-0 CUDA Guide (`colabfold-agents-guide`)

**Live site:** https://vbio.dev/colabfold-agents-guide/

An interactive, Elana Pearl / Jay Alammar-style visual guide teaching **how OpenBind-0 runs 3.27× faster on an H100 (`WARP C306 / 88d526c2`)**—built specifically for readers who understand **PyTorch** and **AlphaFold 3 / OpenBind-0 model architecture**, with **zero prior CUDA kernel programming experience required**.

## Three Connected Experiences

### 1. 1-Day H100 SXM CUDA Course (`course.html`) — *Zero to Hopper `sm_90a` Architect in 9 Hours*
- **Interactive 6-Tier H100 SXM5 Hardware Hierarchy Explorer:** Clickable GH100 silicon blueprint from Die / HBM3 (`80 GB`, `3.35 TB/s`) / L2 (`50 MB`) → GPC & Thread Block Clusters (`DSMEM`, TMA Multicast) → Single SM (`256 KB` regs, `228 KB` SMEM, TMA) → Warpgroup (`128T`, `wgmma`, `setmaxnreg`) → Warp (`32T`, `__shfl_xor_sync`, `16 SFUs/SM`) → Thread & Register File (`STACK=0`).
- **Interactive H100 SXM5 Roofline & Byte-Math Calculator:** Live log-log Roofline (`20 / 295 / 591 FLOP/byte` ridge points) across RMSNorm, Online Softmax, Pairformer TriMul, Wide-Pair `C=256`, and Diffusion MLPs.
- **4 Hands-On Modules (Hours 1–9) + Persistent Progress Tracker:** Runnable copy-pasteable `.cu` labs (`lab1_fused_rmsnorm.cu`, `lab2_online_softmax.cu`, `lab3_smem_matmul.cu`), interactive **32-Bank SMEM XOR-Swizzle Lab**, interactive **5-Rung Matmul → Hopper TMA+WGMMA Ladder**, `nsys`/`ncu`/`cuobjdump` cheat-sheet, and the **Sole-Human 20/70/10 Swarm Architect Playbook**.
- **Official Up-to-Date CUDA & Hopper Documentation Hub:** 16 verified direct links to NVIDIA’s latest CUDA C++ Programming Guide, Hopper Tuning Guide, PTX ISA (`wgmma`, `cp.async.bulk.tensor`, `mbarrier`, `setmaxnreg`), Driver TMA API, Nsight Compute/Systems, CUTLASS/CuTe, Simon Boehm’s MMM, and FlashAttention-3.

### 2. Main Guide (`index.html`) — *The Illustrated OpenBind-0 CUDA Guide*
- **Chapter 0 · CUDA 101 From Scratch:** Interactive *Restaurant Kitchen GPU Model* (`HBM3` warehouse, `TMA` conveyor belt, `SMEM` prep counter, `Registers` chef hands, `WGMMA` matrix oven, `mbarrier` kitchen bell), clickable 8×8 output matrix Thread/Warp/Lane mapper (`tid >> 5`, `tid & 31`, `tid >> 7`), and a **PyTorch → CUDA Rosetta Stone** with direct citations to official NVIDIA CUDA C++ Programming Guide, PTX ISA 8.x, and PyTorch docs.
- **Chapter 1 · OpenBind-0 Forward-Pass Map:** Interactive **PyTorch Eager vs Fused OpenBind-0 C306 Warehouse-Trip** comparison showing why 6 innocent PyTorch lines starve H100 Tensor Cores.
- **Chapters 2–5 · Line-by-Line Verbatim OpenBind-0 C306 Kernel Studios:** Side-by-side **PyTorch equivalent** (auto-highlighting the exact Python line each CUDA line replaces!) + **verbatim `opus-55-opt-h100 @ 88d526c2` CUDA lines** + **custom pastel tensor/silicon visual diagrams** + **ELI5 plain-English explainers** + **official NVIDIA & PyTorch doc links** for the 4 hottest OpenBind-0 kernels:
  1. **Triangle Multiplicative Update** (`af3/src/ctr400s.cuh`) — 3-warpgroup persistent TMA + WGMMA ring buffer, `setmaxnreg` 40↔232 register reallocation, and Dec 27 `b24171e5`/`88d526c2` idle-WG fixes.
  2. **Triangle Self-Attention (`PV8T`)** (`af3/src/flash90.cuh`) — bitwise FP16 exponent overflow detection (`0x7c00 + 0x0400`), `__hadd2` vs `HMNMX2.NAN`, online `scaleH` rescaling, and `goutgGin90 ↔ flash90` pre-transposed bias handoff.
  3. **Fused FP8 SwiGLU Up-Projection** (`af3/src/upswiglu90.cuh`) — `[32 gate | 32 val]` interleaved weights deleting the giant `[T, 2*Hd]` HBM intermediate + lossless `ldexpf(448, -6)` weight drop.
  4. **Diffusion Token Attention** (`af3/src/tok90.cuh`) — speculative `__any_sync` threshold skip, 2-cycle `__shfl_xor_sync` warp max, the `kLow = -8192.f` Boltz-2 fix, integer bit-hack `2^Δ` rescaling (`fma.rn.relu.f16x2` + `shf.l`), and software-folded `ex2h2Fold192s`.

### 2. Full Engineering Archive (`archive.html`) — *170 Commits, 7,565 Comments & 40 Agents*
- **Zero-Fluff Commit-by-Commit Kernel Dissector** (170 commits from `28175e1d..origin/opus-55-opt-h100` + flagship cross-arch commits with clickable real CUDA diffs wired to a 10-block GPU silicon diagram)
- **Interactive GPU Architecture Blueprints, 60 FPS Pipeline Simulator, Roofline Model, 32-Bank SMEM XOR-Swizzle Lab, Precision/kLow/Hadamard Labs, C232 Off-Grid Length Audit, 14-Trap Deck, 6-GPU & 10-Model Explorers, and 40-Participant Swarm Scatter Plot.**

## Viewing Locally & Refreshing Data

Open `index.html` directly in any browser (zero npm/build tools required), or run `python3 -m http.server 8765`.
To regenerate the archive datasets from updated upstream checkouts:

```bash
python3 build_data.py --agents-dir /path/to/colabfold-agents
python3 build_commits.py --cuda-dir /path/to/colabfold-cuda --agents-dir /path/to/colabfold-agents
```

## Attribution
Built from public code and benchmark records in [`sokrypton/colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) and [`sokrypton/colabfold-agents`](https://github.com/sokrypton/colabfold-agents). See `NOTICE` for full credits.
