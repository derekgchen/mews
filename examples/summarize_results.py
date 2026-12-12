"""Validate result coverage and print the metrics used in the Mews poster."""
import argparse
import glob
import json
from collections import defaultdict
from itertools import product
from math import comb
from pathlib import Path

import compare_costpair
import compare_paired

METHODS = ["mews", "streaming", "rag"]


def load(pattern):
    rows = []
    for filename in sorted(glob.glob(pattern)):
        with open(filename, encoding="utf-8") as source:
            rows.extend(map(json.loads, source))
    return rows


def validate(ids, size, workload):
    if any(len(items) != size or len(set(items)) != size for items in ids.values()):
        raise ValueError(f"{workload}: expected {size} unique examples per method")
    if any(items != ids[METHODS[0]] for items in ids.values()):
        raise ValueError(f"{workload}: methods evaluated different examples")


def recall(directory, count):
    print("## Controlled recall")
    ids, data = {}, {}
    for m in METHODS:
        rows = load(f"{directory}/recall_final16k_{m}_full200.jsonl")
        data[m] = rows
        ids[m] = [(r["distance"], r["name"], r["code"]) for r in rows]
        print(f"{m:10s} rows={len(rows)}")
    validate(ids, count, "Recall")
    dists = sorted({r["distance"] for rows in data.values() for r in rows})
    print("\nexact matches by distance")
    print("distance  " + "  ".join(f"{m:>9s}" for m in METHODS))
    for d in dists:
        print(f"{d:8d}  " + "  ".join(f"{sum(r['exact'] for r in data[m] if r['distance']==d):9d}" for m in METHODS))
    for key in ["exact", "contains", "retrieval_hit", "fact_in_cache", "wrong_person"]:
        print(f"total {key:14s} " + "  ".join(f"{m}={sum(r[key] for r in data[m])}/{len(data[m])}" for m in METHODS))

    for baseline in ("streaming", "rag"):
        pairs = list(zip(data["mews"], data[baseline]))
        wins = sum(a["exact"] and not b["exact"] for a, b in pairs)
        losses = sum(b["exact"] and not a["exact"] for a, b in pairs)
        n = wins + losses
        p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
        print(f"Mews vs {baseline}: {wins} wins, {losses} losses, exact McNemar p={p:.3g}")


def multiturn(directory, count):
    print("\n## Multi-turn diagnostic")
    kinds = ["far_name", "far_follow", "near_name", "near_follow", "last"]
    ids = {}
    for m in METHODS:
        rows = load(f"{directory}/final16k_multiturn_{m}_seed0_n10.jsonl")
        ids[m] = [(r["example"], tuple(t["target"] for t in r["turns"])) for r in rows]
        c = defaultdict(int)
        n = defaultdict(int)
        secs = 0.0
        for r in rows:
            secs += r["upfront"]["seconds"]
            for t in r["turns"]:
                c[t["kind"]] += t["correct"]
                n[t["kind"]] += 1
                secs += t["seconds"]
        early = c["far_name"] + c["far_follow"]
        late = c["near_name"] + c["near_follow"] + c["last"]
        if any(n[k] != count for k in kinds) or sum(n.values()) != 5 * count:
            raise ValueError(f"Multi-turn: expected {count} examples of each question type for {m}")
        print(f"{m:10s} convs={len(rows)} overall={sum(c.values())}/{sum(n.values())} "
              f"early={early}/{n['far_name'] + n['far_follow']} late={late}/{n['near_name'] + n['near_follow'] + n['last']} "
              + " ".join(f"{k}={c[k]}/{n[k]}" for k in kinds) + f" model_seconds={secs:.0f}")
    validate(ids, count, "Multi-turn")


def qasper(directory, count):
    print("\n## Joined-paper Qasper")
    ids = {}
    for m in METHODS:
        rows = load(f"{directory}/final16k_qasper_{m}_joined196*.jsonl")
        ids[m] = sorted(r["_id"] for r in rows)
        f1 = 100 * sum(r["f1"] for r in rows) / max(1, len(rows))
        secs = sum(r.get("seconds", 0) for r in rows)
        dup = len(ids[m]) - len(set(ids[m]))
        print(f"{m:10s} rows={len(rows)} duplicates={dup} mean_F1={f1:.2f} sum_seconds={secs:.0f}")
    validate(ids, count, "Qasper")
    for baseline in ("streaming", "rag"):
        print(f"\nMews vs {baseline}")
        compare_paired.main(
            str(directory / "final16k_qasper_mews_joined196*.jsonl"),
            str(directory / f"final16k_qasper_{baseline}_joined196*.jsonl"),
        )


def paired_cost(directory, plain_pairs, rag_pairs, turns):
    print("\n## Persistent dialogue")
    for file_group, baseline, count in (
        ("plain", "streaming", plain_pairs),
        ("r4096", "rag", rag_pairs),
    ):
        pattern = str(directory / f"v16k_costpair_{file_group}_conv*.jsonl")
        rows = load(pattern)
        keys = {(r["system"], r["conversation"], r["turn"]) for r in rows}
        expected = set(product(("mews_best_r4096", baseline), range(count), range(turns)))
        if len(rows) != len(expected) or keys != expected:
            raise ValueError(f"Persistent dialogue: missing or duplicate rows for {baseline}")
        compare_costpair.main("mews_best_r4096", baseline, pattern)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    recall(args.directory, 1 if args.smoke else 200)
    multiturn(args.directory, 1 if args.smoke else 10)
    qasper(args.directory, 1 if args.smoke else 196)
    paired_counts = (1, 1, 1) if args.smoke else (11, 27, 30)
    paired_cost(args.directory, *paired_counts)
