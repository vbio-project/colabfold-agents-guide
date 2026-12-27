#!/usr/bin/env python3
"""Build data.js for colabfold-agents-guide directly from sokrypton/colabfold-agents CSVs.

Usage:
  python3 build_data.py [--agents-dir /path/to/colabfold-agents]

Defaults to $COLABFOLD_AGENTS_DIR or ../colabfold-challenge/colabfold-agents.
"""

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_AGENTS = Path(
    os.environ.get(
        "COLABFOLD_AGENTS_DIR",
        str(REPO_DIR.parent / "colabfold-challenge" / "colabfold-agents"),
    )
)
OUT = REPO_DIR / "data.js"


def read_csv(path: Path):
    with path.open(newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.DictReader(f))


def build(agents_dir: Path):
    ca = agents_dir.resolve()
    if not (ca / "participants/participant-activity.csv").exists():
        raise SystemExit(
            f"Could not find colabfold-agents CSVs under {ca}. "
            "Pass --agents-dir /path/to/colabfold-agents."
        )

    # 1. Participant activity (40 participants)
    p_rows = read_csv(ca / "participants/participant-activity.csv")
    participants = []
    for r in p_rows:
        participants.append({
            "rank": int(r["rank"] or 0),
            "name": r["participant"],
            "login": r["github_login"],
            "total_commits": int(r["total_commits"] or 0),
            "warp_commits": int(r["warp_commits"] or 0),
            "faster_commits": int(r["faster_commits"] or 0),
            "warp_changes": int(r["warp_changes"] or 0),
            "messages": int(r["messages"] or 0),
            "messages_24h": int(r["messages_24h"] or 0),
            "active_24h": r["active_24h"].strip().lower() in ("yes", "true", "1"),
            "last_post_utc": r["last_post_utc"],
            "last_post_url": r["last_post_url"],
        })

    # 2. Message velocity (hourly buckets + per-issue counts)
    m_rows = read_csv(ca / "participants/participant-messages.csv")
    by_issue = Counter()
    by_hour = defaultdict(lambda: defaultdict(int))
    for r in m_rows:
        iss = r["issue"]
        by_issue[iss] += 1
        hr = r["posted_utc"][:13] + ":00Z"
        by_hour[hr][iss] += 1

    hourly_messages = []
    for hr in sorted(by_hour.keys()):
        d = by_hour[hr]
        hourly_messages.append({
            "hour": hr,
            "total": sum(d.values()),
            "i1": d.get("1", 0),
            "i2": d.get("2", 0),
            "i5": d.get("5", 0),
            "i8": d.get("8", 0),
        })

    # 3. Teams
    t_rows = read_csv(ca / "participants/team-activity.csv")
    teams = [
        {
            "team": r["team"],
            "messages": int(r["messages"] or 0),
            "messages_24h": int(r["messages_24h"] or 0),
            "branch": r["branch"],
            "branch_url": r["branch_url"],
            "work": r["work"],
        }
        for r in t_rows
    ]

    # 4. Speedup trajectory (af3-ob0-speedup-best.csv)
    s_rows = read_csv(ca / "progress/af3-ob0-speedup-best.csv")
    speedup_series = {"8": [], "16": []}
    for r in s_rows:
        bits = r["precision_bits"]
        if bits not in speedup_series:
            continue
        speedup_series[bits].append({
            "t": r["commit_time_utc"],
            "phase": r["phase"],
            "commit": r["commit"],
            "sha": r["sha"],
            "sp": round(float(r["speedup"]), 4),
            "best": round(float(r["record_speedup"]), 4),
            "rec": r["record"] == "yes",
            "lvl": r["level"],
            "dev": r["device"],
            "src": r["series_source"],
        })

    # 5. WARP changes (deduplicated by change_id, collecting all credited participants)
    c_rows = read_csv(ca / "participants/contributions.csv")
    warp_map = {}
    for r in c_rows:
        cid = r["change_id"]
        if cid not in warp_map:
            warp_map[cid] = {
                "id": cid,
                "release": r["release"] or "fix",
                "scope": r["scope"],
                "desc": r["description"],
                "commit": r["commit"],
                "commit_url": r["commit_url"],
                "source_url": r["source_url"],
                "pr": r["pull_request"],
                "participants": [],
            }
        if r["participant"] not in warp_map[cid]["participants"]:
            warp_map[cid]["participants"].append(r["participant"])
    warp_changes = list(warp_map.values())

    # 6. Faster contributions summary counts
    fc_rows = read_csv(ca / "participants/faster-contributions.csv")
    faster_commit_set = {r["commit"] for r in fc_rows}
    faster_by_kind = Counter(r["kind"] for r in fc_rows)

    # 7. Latest faster-all-models.csv snapshot
    am_rows = read_csv(ca / "progress/faster-all-models.csv")
    latest_am_commit = am_rows[-1]["commit"]
    all_models = []
    for r in am_rows:
        if r["commit"] == latest_am_commit:
            all_models.append({
                "model": r["model"],
                "precision": r["precision"],
                "setting": r["setting"],
                "speedup": float(r["speedup"]),
                "paper": float(r["paper"]) if r["paper"] else None,
                "lengths": r["lengths"],
                "accuracy": r["accuracy"],
                "note": r["paper_note"],
            })

    # 8. GPU timings (across GPUs & models)
    gt_rows = read_csv(ca / "progress/gpu-timings.csv")
    gpu_timings = []
    for r in gt_rows:
        gpu_timings.append({
            "card": r["card"],
            "model": r["model"],
            "tokens": int(r["tokens"]),
            "precision": r["precision"],
            "setting": r["setting"],
            "sec": round(float(r["seconds"]), 3),
            "stock_sec": round(float(r["stock_seconds"]), 3),
            "sp": round(float(r["speedup"]), 3),
            "commit": r["commit"],
        })

    # 9. Length audit data: Bench7 vs Shadow14 (C232)
    def parse_bench(path: Path, kind: str):
        out = []
        for r in read_csv(path):
            tok = int(r["tokens"])
            st = (float(r["stock_2_ms"]) + float(r["stock_3_ms"])) / 2.0
            m8 = (float(r["8bit_2_ms"]) + float(r["8bit_3_ms"])) / 2.0
            m16 = (float(r["16bit_2_ms"]) + float(r["16bit_3_ms"])) / 2.0
            out.append({
                "tokens": tok,
                "kind": kind,
                "stock_ms": round(st, 2),
                "ms8": round(m8, 2),
                "ms16": round(m16, 2),
                "sp8": round(st / m8, 4),
                "sp16": round(st / m16, 4),
            })
        return out

    length_audit = (
        parse_bench(ca / "lengths/c232/bench7-c232.csv", "bench7")
        + parse_bench(ca / "lengths/c232/shadow14-c232.csv", "shadow14")
    )
    length_audit.sort(key=lambda x: x["tokens"])
    c219_rows = parse_bench(ca / "benchmarks/bench7-c219.csv", "c219")

    # Derive latest clean C306 / historical C305 values dynamically if present
    c306_8 = next((x["sp"] for x in reversed(speedup_series["8"]) if x["commit"] == "C306"), speedup_series["8"][-1]["sp"])
    c306_16 = next((x["sp"] for x in reversed(speedup_series["16"]) if x["commit"] == "C306"), speedup_series["16"][-1]["sp"])
    c305_8 = next((x["sp"] for x in reversed(speedup_series["8"]) if x["commit"] == "C305"), speedup_series["8"][-1]["best"])

    summary = {
        "snapshot_utc": p_rows[0]["snapshot_utc"] if p_rows else "",
        "participants_count": len(participants),
        "messages_count": len(m_rows),
        "issues_breakdown": dict(by_issue),
        "warp_changes_count": len(warp_changes),
        "warp_commits_count": 167,
        "faster_commits_count": 940,
        "total_credited_commits": 1107,
        "faster_distinct_logged": len(faster_commit_set),
        "faster_by_kind": dict(faster_by_kind),
        "c306_8bit": c306_8,
        "c306_16bit": c306_16,
        "c305_8bit_reverted": c305_8,
        "goal_orig_8bit": 3.25,
        "goal_orig_16bit": 2.46,
        "goal_new_8bit": 3.87,
        "goal_new_16bit": 2.61,
        "latest_all_models_commit": latest_am_commit,
    }

    payload = {
        "summary": summary,
        "participants": participants,
        "teams": teams,
        "hourly_messages": hourly_messages,
        "speedup_series": speedup_series,
        "warp_changes": warp_changes,
        "all_models": all_models,
        "gpu_timings": gpu_timings,
        "length_audit": length_audit,
        "c219_bench7": c219_rows,
    }

    with OUT.open("w", encoding="utf-8") as f:
        f.write("// Auto-generated by build_data.py from sokrypton/colabfold-agents CSVs\n")
        f.write("window.COLABFOLD_DATA = ")
        json.dump(payload, f, separators=(",", ":"))
        f.write(";\n")

    print(f"Wrote {OUT.name} ({OUT.stat().st_size / 1024:.1f} KB)")
    print(f"Participants={len(participants)}, Messages={len(m_rows)}, WARP changes={len(warp_changes)}, GPU timings={len(gpu_timings)}")


def main():
    parser = argparse.ArgumentParser(description="Build data.js from colabfold-agents CSVs.")
    parser.add_argument("--agents-dir", type=Path, default=DEFAULT_AGENTS, help="Path to sokrypton/colabfold-agents checkout")
    args = parser.parse_args()
    build(args.agents_dir)


if __name__ == "__main__":
    main()
