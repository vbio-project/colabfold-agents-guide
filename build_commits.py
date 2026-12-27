#!/usr/bin/env python3
"""Extract commit-by-commit fluff-stripped engineering logs + real CUDA kernel diffs
from sokrypton/colabfold-cuda (WARP track 28175e1d..origin/opus-55-opt-h100)
into commits-data.js for the interactive Commit Dissector & GPU Silicon Debugger.

Usage:
  python3 build_commits.py [--cuda-dir /path/to/colabfold-cuda] [--agents-dir /path/to/colabfold-agents]
"""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_CUDA = Path(
    os.environ.get(
        "COLABFOLD_CUDA_DIR",
        str(REPO_DIR.parent / "colabfold-challenge" / "colabfold-cuda"),
    )
)
DEFAULT_AGENTS = Path(
    os.environ.get(
        "COLABFOLD_AGENTS_DIR",
        str(REPO_DIR.parent / "colabfold-challenge" / "colabfold-agents"),
    )
)
OUT = REPO_DIR / "commits-data.js"

# Hardware mechanism detectors applied directly to real CUDA diff lines
HW_DETECTORS = [
    ("TMA", re.compile(r"cp\.async\.bulk|tma|CUtensorMap|utmaldg|expect_tx", re.I)),
    ("WGMMA", re.compile(r"wgmma|tcgen05|mma\.sync|mma168|mma8h|qgmma|igmma", re.I)),
    ("MBARRIER", re.compile(r"mbarrier|barWait|barArrive|fence\.proxy\.async|barrier\.cta|bar\.sync", re.I)),
    ("FP8/E4M3", re.compile(r"e4m3|fp8|cvt\.rn|W8_TRIM|AF3_COV|PV8|QK8|E8", re.I)),
    ("SMEM", re.compile(r"__shared__|smem|ldmatrix|ldsm|sw32|swizzle|wres", re.I)),
    ("WARP-SHFL", re.compile(r"__shfl|shfl\.sync|hadamard", re.I)),
    ("SFU/EXP2", re.compile(r"ex2\.approx|__expf|exp2|rsqrtf|kLow|-8192|-2048|bFold|h2floor", re.I)),
    ("GUARD", re.compile(r"hmax2_nan|HMNMX2|VHMNMX|pvOvf|atomicExch|isfinite|NaN", re.I)),
    ("GRAPH/STREAM", re.compile(r"cudaStreamIsCapturing|cudaGraph|cudaFreeAsync|cublasLt|PDL|__ldca", re.I)),
    ("REG-BUDGET", re.compile(r"setmaxnreg|launch_bounds|minBlocks|fitBlocks|spills", re.I)),
]


def strip_fluff(body: str) -> str:
    """Keep crisp engineering rationale; strip trailers, boilerplate headers, and chat fluff."""
    out = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        # Drop git trailers & noisy separator lines
        if re.match(r"^(Co-authored-by|Signed-off-by|Reviewed-by|Tested-by|Change-Id):", line, re.I):
            continue
        if re.match(r"^[-=*]{4,}$", line):
            continue
        out.append(line)
    # Trim trailing empties & keep concise (max 8 non-empty lines)
    cleaned = [l for l in out if l != ""]
    return "\n".join(cleaned[:8])


def parse_kernel_name(hunk_header: str) -> str:
    """Extract clean C++/CUDA function or kernel name from a git diff @@ ... @@ header."""
    m = re.search(r"@@[^@]+@@\s*(.+)$", hunk_header)
    if not m:
        return ""
    ctx = m.group(1).strip()
    # Look for identifier right before '('
    fn = re.search(r"([A-Za-z_][A-Za-z0-9_:<>]*)\s*\(", ctx)
    if fn:
        name = fn.group(1)
        if name not in ("if", "for", "while", "switch", "return", "__launch_bounds__"):
            return name
    # Fallback: check for namespace or struct
    ns = re.search(r"(namespace|struct|class)\s+([A-Za-z_][A-Za-z0-9_]*)", ctx)
    if ns:
        return f"{ns.group(1)} {ns.group(2)}"
    return ""


def build_commits(cuda_dir: Path, agents_dir: Path):
    cc = cuda_dir.resolve()
    ca = agents_dir.resolve()

    # Load speedup lookup by sha prefix (8 chars) from af3-ob0-speedup-best.csv
    speed_by_sha = {}
    sp_path = ca / "progress/af3-ob0-speedup-best.csv"
    if sp_path.exists():
        with sp_path.open(newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                s8 = (r["sha"] or "")[:8]
                if not s8:
                    continue
                entry = speed_by_sha.setdefault(s8, {"rel": r["commit"], "sp8": None, "sp16": None})
                if r["commit"].startswith("C"):
                    entry["rel"] = r["commit"]
                if r["precision_bits"] == "8":
                    entry["sp8"] = round(float(r["speedup"]), 4)
                elif r["precision_bits"] == "16":
                    entry["sp16"] = round(float(r["speedup"]), 4)

    # Also load WARP participant credits by commit prefix from contributions.csv
    credits_by_sha = {}
    c_path = ca / "participants/contributions.csv"
    if c_path.exists():
        with c_path.open(newline="", encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                s8 = (r["commit"] or "")[:8]
                if not s8:
                    continue
                credits_by_sha.setdefault(s8, set()).add(r["participant"])

    # Extract ALL commits on WARP track: 28175e1d..origin/opus-55-opt-h100
    rev_range = "28175e1d..origin/opus-55-opt-h100"
    raw_log = subprocess.check_output(
        [
            "git", "-C", str(cc), "log", rev_range, "--reverse",
            "--format=@@@COMMIT@@@%H\x1f%aI\x1f%an\x1f%s\x1f%b",
            "-p", "-U2", "--", "*.cu", "*.cuh", "*.h", "*.hpp", "*.py",
        ],
        text=True,
        errors="replace",
    )

    chunks = raw_log.split("@@@COMMIT@@@")[1:]
    commits = []

    for idx, chunk in enumerate(chunks, 1):
        # Split header/body from diff
        diff_pos = chunk.find("\ndiff --git ")
        meta_part = chunk if diff_pos == -1 else chunk[:diff_pos]
        diff_part = "" if diff_pos == -1 else chunk[diff_pos + 1:]

        parts = meta_part.split("\x1f", 4)
        if len(parts) < 5:
            continue
        full_sha, iso_date, author, subject, body = parts
        sha8 = full_sha[:8]
        clean_body = strip_fluff(body)

        # Parse files, +add/-del, kernels touched, and capped CUDA diff lines
        files = []
        kernels = []
        seen_kernels = set()
        diff_lines = []
        cur_file = None
        cur_add = 0
        cur_del = 0
        is_cuda_file = False
        hw_tags = set()

        def flush_file():
            nonlocal cur_file, cur_add, cur_del
            if cur_file:
                files.append({"f": cur_file, "a": cur_add, "d": cur_del})
            cur_file = None
            cur_add = 0
            cur_del = 0

        MAX_DIFF_LINES = 64
        for line in diff_part.splitlines():
            if line.startswith("diff --git "):
                flush_file()
                m = re.search(r" b/(.+)$", line)
                cur_file = m.group(1) if m else "?"
                is_cuda_file = cur_file.endswith((".cu", ".cuh", ".h", ".hpp"))
                if len(diff_lines) < MAX_DIFF_LINES:
                    diff_lines.append(f"=== {cur_file} ===")
                continue
            if line.startswith(("index ", "--- ", "+++ ", "new file", "deleted file", "old mode", "new mode")):
                continue
            if line.startswith("@@ "):
                kname = parse_kernel_name(line)
                if kname and kname not in seen_kernels:
                    seen_kernels.add(kname)
                    kernels.append(kname)
                if len(diff_lines) < MAX_DIFF_LINES and is_cuda_file:
                    diff_lines.append(line[:130])
                continue

            if line.startswith("+"):
                cur_add += 1
            elif line.startswith("-"):
                cur_del += 1

            # Scan CUDA diff additions/removals for GPU hardware tags
            if is_cuda_file and (line.startswith("+") or line.startswith("-")):
                for tag, rx in HW_DETECTORS:
                    if rx.search(line):
                        hw_tags.add(tag)

            if len(diff_lines) < MAX_DIFF_LINES and (is_cuda_file or not any(f["f"].endswith((".cu", ".cuh")) for f in files)):
                if line.startswith(("+", "-", " ")):
                    diff_lines.append(line[:150])

        flush_file()

        # Also pull hardware tags from subject/body if no CUDA lines matched
        if not hw_tags:
            for tag, rx in HW_DETECTORS:
                if rx.search(subject + " " + clean_body):
                    hw_tags.add(tag)

        sp = speed_by_sha.get(sha8, {})
        rel = sp.get("rel", "")
        if not rel:
            m_rel = re.search(r"\b(C\d{3})\b", subject)
            if m_rel:
                rel = m_rel.group(1)

        total_add = sum(f["a"] for f in files)
        total_del = sum(f["d"] for f in files)
        # Keep top 6 files per commit sorted by churn
        files_sorted = sorted(files, key=lambda x: -(x["a"] + x["d"]))[:8]

        # Extract contributor credits
        who = sorted(credits_by_sha.get(sha8, set()))
        if not who:
            who = [author]

        commits.append({
            "n": idx,
            "sha": sha8,
            "full": full_sha,
            "date": iso_date[:16].replace("T", " "),
            "rel": rel,
            "sp8": sp.get("sp8"),
            "sp16": sp.get("sp16"),
            "who": who,
            "subj": subject.strip(),
            "body": clean_body,
            "add": total_add,
            "del": total_del,
            "files": files_sorted,
            "kernels": kernels[:10],
            "hw": sorted(hw_tags),
            "diff": diff_lines,
        })

    # Also add 5 iconic cross-architecture `faster` commits (Ampere glu80, Blackwell pair_fuse256, etc.)
    # so users can inspect multi-arch kernel diffs side-by-side!
    extra_shas = [
        ("6eef4c2c", "faster · sm_80", "Ampere 5-stage XOR-swizzled glu80 + fused lnNormHeads"),
        ("e0b22a5a", "rtxpro6000 · sm_120", "Blackwell C=256 cross-op pair fusion (pair_fuse256.cuh)"),
        ("4b130770", "faster · AF2", "FP16 accumulator speculative softmax refresh guard (+4 not +8)"),
    ]
    for esha, track_lbl, _ in extra_shas:
        try:
            raw = subprocess.check_output(
                ["git", "-C", str(cc), "show", esha, "--format=%H\x1f%aI\x1f%an\x1f%s\x1f%b", "-U2", "--", "*.cu", "*.cuh"],
                text=True, errors="replace",
            )
            diff_pos = raw.find("\ndiff --git ")
            meta_part = raw if diff_pos == -1 else raw[:diff_pos]
            diff_part = "" if diff_pos == -1 else raw[diff_pos + 1:]
            full_sha, iso_date, author, subject, body = meta_part.split("\x1f", 4)
            files, kernels, seen_k, dlines, hw = [], [], set(), [], set()
            cf, ca_n, cd_n = None, 0, 0
            for ln in diff_part.splitlines():
                if ln.startswith("diff --git "):
                    if cf: files.append({"f": cf, "a": ca_n, "d": cd_n})
                    m = re.search(r" b/(.+)$", ln)
                    cf = m.group(1) if m else "?"
                    ca_n = cd_n = 0
                    if len(dlines) < 70: dlines.append(f"=== {cf} ===")
                    continue
                if ln.startswith(("index ", "--- ", "+++ ", "new file", "deleted file")): continue
                if ln.startswith("@@ "):
                    kn = parse_kernel_name(ln)
                    if kn and kn not in seen_k: seen_k.add(kn); kernels.append(kn)
                    if len(dlines) < 70: dlines.append(ln[:130])
                    continue
                if ln.startswith("+"): ca_n += 1
                elif ln.startswith("-"): cd_n += 1
                if ln.startswith(("+", "-")):
                    for tag, rx in HW_DETECTORS:
                        if rx.search(ln): hw.add(tag)
                if len(dlines) < 70 and ln.startswith(("+", "-", " ")):
                    dlines.append(ln[:150])
            if cf: files.append({"f": cf, "a": ca_n, "d": cd_n})
            commits.append({
                "n": len(commits) + 1,
                "sha": full_sha[:8],
                "full": full_sha,
                "date": iso_date[:16].replace("T", " "),
                "rel": track_lbl,
                "sp8": None,
                "sp16": None,
                "who": [author],
                "subj": subject.strip(),
                "body": strip_fluff(body),
                "add": sum(f["a"] for f in files),
                "del": sum(f["d"] for f in files),
                "files": sorted(files, key=lambda x: -(x["a"] + x["d"]))[:8],
                "kernels": kernels[:10],
                "hw": sorted(hw),
                "diff": dlines,
            })
        except Exception as e:
            print(f"Skipping extra {esha}: {e}")

    payload = {
        "range": rev_range,
        "count": len(commits),
        "commits": commits,
    }
    with OUT.open("w", encoding="utf-8") as f:
        f.write("// Auto-generated by build_commits.py from sokrypton/colabfold-cuda\n")
        f.write("window.COLABFOLD_COMMITS = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")

    print(f"Wrote {OUT.name} ({OUT.stat().st_size / 1024:.1f} KB) with {len(commits)} full commits + real CUDA diffs!")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cuda-dir", type=Path, default=DEFAULT_CUDA)
    p.add_argument("--agents-dir", type=Path, default=DEFAULT_AGENTS)
    args = p.parse_args()
    build_commits(args.cuda_dir, args.agents_dir)


if __name__ == "__main__":
    main()
