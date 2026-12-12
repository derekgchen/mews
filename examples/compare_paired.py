"""Paired comparison of two Qasper result sets (same questions), resampling by
paper because questions on the same paper are not independent.

Reports: mean score of each (x100), mean difference A - B, questions where A
is higher / lower / tied, a 95% interval for the difference from a paper-level
bootstrap, and a two-sided paired sign-flip test at paper level (each paper's
summed difference keeps or flips sign at random).

Usage:
  python examples/compare_paired.py "results/qtest_long_mews_r1024k4_part*.jsonl" "results/qtest_long_rag_part*.jsonl"
"""
import glob
import json
import random
import sys
from collections import defaultdict


def load(pattern):
    rows = {}
    for path in sorted(glob.glob(pattern)):
        for line in open(path):
            r = json.loads(line)
            rows[r["_id"]] = r
    return rows


def paper(_id):
    return _id.split(":")[0]


def main(pa, pb, n_boot=10000, n_perm=20000, seed=0):
    A, B = load(pa), load(pb)
    ids = sorted(set(A) & set(B))
    assert ids, "no shared questions"
    print(f"questions: A={len(A)} B={len(B)} shared={len(ids)}")
    d = {i: A[i]["f1"] - B[i]["f1"] for i in ids}
    by_paper = defaultdict(list)
    for i in ids:
        by_paper[paper(i)].append(d[i])
    papers = list(by_paper)
    n = len(ids)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    print(f"papers: {len(papers)}")
    print(f"mean score A={100 * mean([A[i]['f1'] for i in ids]):.1f}  B={100 * mean([B[i]['f1'] for i in ids]):.1f}")
    obs = sum(d.values()) / n
    print(f"mean difference A-B = {100 * obs:+.1f}")
    print(f"A higher {sum(v > 0 for v in d.values())}, lower {sum(v < 0 for v in d.values())}, tied {sum(v == 0 for v in d.values())}")
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        sample = [rng.choice(papers) for _ in papers]
        tot = sum(sum(by_paper[p]) for p in sample)
        cnt = sum(len(by_paper[p]) for p in sample)
        boots.append(tot / cnt)
    boots.sort()
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]
    print(f"95% interval (paper bootstrap): {100 * lo:+.1f} to {100 * hi:+.1f}")
    sums = [sum(by_paper[p]) for p in papers]
    obs_abs = abs(sum(sums))
    hits = sum(abs(sum(s * rng.choice((1, -1)) for s in sums)) >= obs_abs - 1e-12 for _ in range(n_perm))
    print(f"two-sided p (paper-level sign flip): {hits / n_perm:.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
