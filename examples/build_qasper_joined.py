"""Build joined-paper Qasper documents for the 16K-window test.

Each question's paper is placed at a random position among other, unrelated
Qasper test papers, so the whole document is about --target_tokens long
(default 28,000, like the cost-test conversations). Because the document now
holds several papers, the question names its paper by title:
  'Question about the paper "<title>": <question>'

Input:  data/qasper_orig/qasper_test_long.jsonl (196 held-out questions)
Pool:   data/qasper_orig/qasper_test_all.jsonl (other papers, any length)
Output: one row per question with "parts" (paper texts in order), "target"
        (index of the question's paper in parts), "input" (with title) and
        "input_orig".

Usage (from the repository root):
  python examples/build_qasper_joined.py
"""
import argparse
import json
import random
import zlib

from transformers import AutoTokenizer


def main(a):
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = [json.loads(l) for l in open(a.questions)]
    pool = {}
    for r in map(json.loads, open(a.pool)):
        pool.setdefault(r["paper"], r["context"])
    n_tok = {p: len(tok(c, add_special_tokens=False).input_ids) for p, c in pool.items()}
    with open(a.out, "w") as f:
        for r in rows:
            rng = random.Random(a.seed * 1_000_003 + zlib.crc32(r["_id"].encode()))
            others = [p for p in sorted(pool) if p != r["paper"]]
            rng.shuffle(others)
            total, picked = n_tok.get(r["paper"]) or len(tok(r["context"], add_special_tokens=False).input_ids), []
            for p in others:
                if total >= a.target_tokens:
                    break
                picked.append(p)
                total += n_tok[p]
            target = rng.randint(0, len(picked))
            parts = [pool[p] for p in picked]
            parts.insert(target, r["context"])
            title = r["context"].split("\n\n")[0].strip()
            f.write(json.dumps(dict(
                r, context=None, parts=parts, target=target, papers=picked[:target] + [r["paper"]] + picked[target:],
                title=title, input_orig=r["input"], input=f'Question about the paper "{title}": {r["input"]}',
                approx_tokens=total,
            )) + "\n")
    print(f"wrote {len(rows)} questions to {a.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", default="lmsys/vicuna-7b-v1.5-16k")
    p.add_argument("--questions", default="data/qasper_orig/qasper_test_long.jsonl")
    p.add_argument("--pool", default="data/qasper_orig/qasper_test_all.jsonl")
    p.add_argument("--target_tokens", type=int, default=28000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/qasper_orig/qasper_test_long_joined28k.jsonl")
    main(p.parse_args())
