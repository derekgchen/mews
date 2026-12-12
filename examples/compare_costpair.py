"""Compare two systems from eval_cost_paired.py results (same questions).

Accuracy: each system's correct count; questions where only one is right;
mean difference (A - B, as a share of questions) with a 95% interval from a
bootstrap over conversations and a two-sided conversation-level sign-flip
test (questions in one conversation are not independent).
Speed: median ratio B/A of time to the first answer token and of the whole
turn, and how often A was faster.

Usage:
  python examples/compare_costpair.py mews_best_r4096 rag "results/v16k_costpair_r4096_conv*.jsonl" [--convs 3 4 5 ...]
"""
import argparse
import glob
import json
import random
from collections import defaultdict


def main(a, b, pattern, convs=None, n_boot=10000, n_perm=20000, seed=0):
    rows = [json.loads(l) for f in sorted(glob.glob(pattern)) for l in open(f)]
    if convs is not None:
        rows = [r for r in rows if r["conversation"] in convs]
    key = lambda r: (r["conversation"], r["turn"])  # noqa: E731
    A = {key(r): r for r in rows if r["system"] == a}
    B = {key(r): r for r in rows if r["system"] == b}
    ks = sorted(set(A) & set(B))
    cs = sorted({k[0] for k in ks})
    n = len(ks)
    print(f"{a} vs {b}: {n} questions, {len(cs)} conversations {cs}")
    print(f"correct: {a} {sum(A[k]['correct'] for k in ks)}/{n}, {b} {sum(B[k]['correct'] for k in ks)}/{n}")
    print(f"only {a} right: {sum(A[k]['correct'] and not B[k]['correct'] for k in ks)}, "
          f"only {b} right: {sum(B[k]['correct'] and not A[k]['correct'] for k in ks)}")
    print("per conversation (A, B):", [(sum(A[k]['correct'] for k in ks if k[0] == c), sum(B[k]['correct'] for k in ks if k[0] == c)) for c in cs])
    d = defaultdict(list)
    for k in ks:
        d[k[0]].append(int(A[k]["correct"]) - int(B[k]["correct"]))
    obs = sum(sum(v) for v in d.values()) / n
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = [rng.choice(cs) for _ in cs]
        boots.append(sum(sum(d[c]) for c in s) / sum(len(d[c]) for c in s))
    boots.sort()
    print(f"accuracy difference A-B: {100 * obs:+.1f} points; 95% interval (conversation bootstrap) "
          f"{100 * boots[int(.025 * n_boot)]:+.1f} to {100 * boots[int(.975 * n_boot)]:+.1f}")
    sums = [sum(d[c]) for c in cs]
    hits = sum(abs(sum(x * rng.choice((1, -1)) for x in sums)) >= abs(sum(sums)) for _ in range(n_perm))
    print(f"two-sided p (conversation-level sign flip): {hits / n_perm:.4f}")
    for m in ("first", "total"):
        ratio = sorted(B[k][m] / A[k][m] for k in ks)
        print(f"{m:5s}: median {b}/{a} time ratio {ratio[n // 2]:.2f}; {a} faster on {sum(A[k][m] < B[k][m] for k in ks)}/{n}; "
              f"median times {sorted(A[k][m] for k in ks)[n // 2]:.1f}s vs {sorted(B[k][m] for k in ks)[n // 2]:.1f}s")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b"); p.add_argument("pattern")
    p.add_argument("--convs", type=int, nargs="+", default=None)
    args = p.parse_args()
    main(args.a, args.b, args.pattern, set(args.convs) if args.convs else None)
