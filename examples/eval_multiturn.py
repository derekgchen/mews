"""Multi-turn test: several questions in a row about the same notes.

Notes (~6,000 tokens of filler) hold 8 booking facts:
    " <First Last> booked room <NNN>, and the reservation code is <ABC-1234>."
Six facts sit in the first 4,500 tokens (long evicted by question time), two in
the last 400 tokens (still in view for the streaming systems). First and last
names are all different within an example (no shared-name look-alikes).

Five questions, asked as one Vicuna conversation:
  1 far_name     code of an early person, asked by name
  2 far_follow   "Which room did that person book?"  (no name)
  3 near_name    code of the second-to-last person, by name
  4 near_follow  "Which room did that person book?"
  5 last         whose booking is described last (scored on that person's code)

Methods:
  streaming  plain StreamingLLM (4 + 2000)
  mews       StreamingLLM + memory (4 + 512 retrieved + 1488 recent), searches
             with the current question
  rag        fresh prompt per question: intro + top pieces + conversation so
             far + question; searches with the current question
  rag_hq     same, but searches with previous question + answer + current
             question (a common fix for follow-ups)

Per question we record correctness and the work done: tokens fed through the
model before answering, and seconds (GPU-synchronised).

Usage (from streaming-llm/):
  CUDA_VISIBLE_DEVICES=3 HF_HOME=../.cache/huggingface HF_HUB_OFFLINE=1 \
    ../.envs/streaming/bin/python examples/eval_multiturn.py --method mews --n 10
"""
import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_llm.utils import load  # noqa: E402
from streaming_llm.enable_streaming_llm import enable_streaming_llm  # noqa: E402
from streaming_llm.mews import Embedder, MemoryStore, StreamSession  # noqa: E402
from eval_recall import FIRST, LAST, INTRO, SYSTEM, filler_ids, make_code, norm, segment_ids  # noqa: E402

KINDS = ["far_name", "far_follow", "near_name", "near_follow", "last"]
BRIEF = " Answer briefly."


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def find_sub(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i : i + len(sub)] == sub:
            return i
    raise ValueError("fact not found")


def build_example(tok, rng, n_tokens=6000, early_tokens=4500, late_tokens=400, n_early=6):
    firsts, lasts = rng.sample(FIRST, n_early + 2), rng.sample(LAST, n_early + 2)
    rooms = rng.sample(range(100, 900), n_early + 2)
    people = [dict(name=f"{f} {l}", room=str(r), code=make_code(rng)) for f, l, r in zip(firsts, lasts, rooms)]
    sent = lambda p: tok(f" {p['name']} booked room {p['room']}, and the reservation code is {p['code']}.",  # noqa: E731
                         add_special_tokens=False).input_ids
    prefix = tok(SYSTEM + INTRO, add_special_tokens=True).input_ids
    early, _ = segment_ids(tok, rng, early_tokens, [sent(p) for p in people[:n_early]])
    middle = filler_ids(tok, rng, n_tokens - early_tokens - late_tokens)
    late, _ = segment_ids(tok, rng, late_tokens, [sent(p) for p in people[n_early:]])
    doc = prefix + early + middle + late
    for p in people:
        s = find_sub(doc, sent(p))
        p["span"] = (s, s + len(sent(p)))
    people.sort(key=lambda p: p["span"][0])
    assert all(p["span"][0] >= len(prefix) + early_tokens + len(middle) for p in people[-2:])
    far = rng.choice(people[:n_early])
    near, last = people[-2], people[-1]
    turns = [
        ("far_name", f"What is the reservation code for {far['name']}?", far, "code"),
        ("far_follow", "Which room did that person book?", far, "room"),
        ("near_name", f"What is the reservation code for {near['name']}?", near, "code"),
        ("near_follow", "Which room did that person book?", near, "room"),
        ("last", "In the notes, whose booking is described last? Give their name and reservation code.", last, "code"),
    ]
    return dict(doc=doc, prefix_len=len(prefix), people=people, turns=turns)


def turn_ids(tok, j, question):
    """Turn 1 continues the USER message that holds the notes; later turns
    follow Vicuna's layout: '... ASSISTANT: a</s>USER: q ASSISTANT:'."""
    if j == 0:
        return tok(f"\n\nQuestion: {question}{BRIEF} ASSISTANT:", add_special_tokens=False).input_ids
    return [tok.eos_token_id] + tok(f"USER: {question}{BRIEF} ASSISTANT:", add_special_tokens=False).input_ids


def score(answer, person, field, people):
    target = person[field]
    others = [p[field] for p in people if p is not person]
    a = norm(answer)
    return dict(correct=norm(target) in a, wrong_person=any(norm(o) in a for o in others))


# ---- streaming systems ----------------------------------------------------
def run_stream(model, tok, kv, ex, args, embedder):
    sess = StreamSession(model, tok, kv, use_memory=(args.method == "mews"), embedder=embedder,
                         retrieval_size=args.retrieval_size, top_k=args.top_k, mem_chunk=args.mem_chunk,
                         save_turns=args.save_turns, insert_at=args.insert_at)
    if args.prefill_chunk:
        sess.insert_chunk = args.prefill_chunk
    sync(); t0 = time.time()
    sess.stream(ex["doc"], chunk=args.chunk)
    sync(); upfront = dict(tokens=len(ex["doc"]), seconds=time.time() - t0)
    out, prev = [], None
    for j, (kind, q, person, field) in enumerate(ex["turns"]):
        ids = turn_ids(tok, j, q)
        query = f"{prev[0]} {prev[1]} {q}" if (args.query_prev and prev) else q
        sync(); t0 = time.time()
        answer, info = sess.ask(ids, query, max_gen_len=args.max_gen_len)
        prev = (q, answer)
        sync(); secs = time.time() - t0
        fs, fe = person["span"]
        out.append(dict(kind=kind, question=q, answer=answer, target=person[field],
                        in_view=all(p in info["recent_positions"] for p in range(fs, fe)),
                        hit=any(norm(person[field]) in norm(t) and norm(person["name"]) in norm(t) for t in info["retrieved"]),
                        fed_tokens=len(ids) + info.get("n_retrieved", 0), seconds=secs,
                        **score(answer, person, field, ex["people"])))
    return upfront, out


# ---- RAG ------------------------------------------------------------------
@torch.no_grad()
def greedy(model, tok, ids, max_gen_len, prefill_chunk=None):
    past, step = None, prefill_chunk or len(ids)
    for i in range(0, len(ids), step):
        out = model(input_ids=torch.tensor([ids[i : i + step]], device=model.device),
                    past_key_values=past, use_cache=True)
        past = out.past_key_values
    gen = []
    t = out.logits[:, -1, :].argmax(dim=-1).item()
    for _ in range(max_gen_len):
        if t == tok.eos_token_id:
            break
        gen.append(t)
        out = model(input_ids=torch.tensor([[t]], device=model.device), past_key_values=past, use_cache=True)
        past = out.past_key_values
        t = out.logits[:, -1, :].argmax(dim=-1).item()
    return tok.decode(gen, skip_special_tokens=True).strip(), gen


def run_rag(model, tok, ex, args, embedder):
    doc, c, s0 = ex["doc"], args.mem_chunk, args.start_size
    sync(); t0 = time.time()
    store = MemoryStore(embedder)
    for i in range(s0, len(doc), c):
        store.add(tok.decode(doc[i : i + c], skip_special_tokens=True), (i, min(i + c, len(doc))))
    sync(); upfront = dict(tokens=0, seconds=time.time() - t0)
    enc = lambda t: tok(t, add_special_tokens=False).input_ids  # noqa: E731
    sep, prefix = enc(" ..."), doc[: ex["prefix_len"]]
    budget = args.start_size + args.recent_size - args.max_gen_len
    history, prev, out = [], None, []  # history: token ids of finished turns
    for j, (kind, q, person, field) in enumerate(ex["turns"]):
        sync(); t0 = time.time()
        convo = history + turn_ids(tok, j, q)
        query = q if (args.method == "rag" or prev is None) else f"{prev[0]} {prev[1]} {q}"
        avail = budget - len(prefix) - len(convo)
        k = max(1, (avail + len(sep)) // (c + len(sep)))
        hits = sorted(store.search(query, k), key=lambda h: store.spans[h[0]][0])
        texts = [store.texts[i] for i, _ in hits]
        share = (avail - len(sep) * (len(texts) - 1)) // len(texts)
        ids = list(prefix)
        for i, t in enumerate(texts):
            ids += (sep if i else []) + enc(t)[:share]
        ids += convo
        assert len(ids) <= budget, (len(ids), budget)
        answer, gen = greedy(model, tok, ids, args.max_gen_len, args.prefill_chunk)
        sync(); secs = time.time() - t0
        history = convo + gen
        prev = (q, answer)
        out.append(dict(kind=kind, question=q, answer=answer, target=person[field], in_view=False,
                        hit=any(norm(person[field]) in norm(t) and norm(person["name"]) in norm(t) for t in texts),
                        fed_tokens=len(ids), seconds=secs, rag_k=len(texts),
                        **score(answer, person, field, ex["people"])))
    return upfront, out


def main(args):
    model, tok = load(args.model_name_or_path)
    kv, embedder = None, None
    if args.method != "streaming":
        embedder = Embedder(device=model.device)
    if args.method in ("streaming", "mews"):
        recent = args.recent_size - (args.retrieval_size if args.method == "mews" else 0)
        kv = enable_streaming_llm(model, start_size=args.start_size, recent_size=recent)
    print(f"method={args.method}")
    args.out = args.out or f"results/multiturn_{args.method}.jsonl"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    with open(args.out, "w") as f:
        for e in range(args.n):
            ex = build_example(tok, rng, n_tokens=args.n_tokens,
                               early_tokens=args.early_tokens,
                               late_tokens=args.late_tokens,
                               n_early=args.n_early)
            if args.method in ("rag", "rag_hq"):
                upfront, turns = run_rag(model, tok, ex, args, embedder)
            else:
                upfront, turns = run_stream(model, tok, kv, ex, args, embedder)
            row = dict(example=e, method=args.method, upfront=upfront, turns=turns,
                       people=[{k: p[k] for k in ("name", "room", "code")} for p in ex["people"]])
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"[#{e}] " + " ".join(f"{t['kind']}={'Y' if t['correct'] else 'n'}" for t in turns), flush=True)
            for t in turns:
                print(f"     {t['kind']:12s} target={t['target']:9s} answer={t['answer']!r}", flush=True)

    n = len(rows)
    print(f"\nmethod={args.method} examples={n}")
    print("question      correct  wrong_person  in_view  hit   fed_tokens  seconds")
    for k in KINDS:
        ts = [t for r in rows for t in r["turns"] if t["kind"] == k]
        print(f"{k:12s} {sum(t['correct'] for t in ts):3d}/{n:<4d} {sum(t['wrong_person'] for t in ts):5d}/{n:<6d}"
              f"{sum(t['in_view'] for t in ts):3d}/{n:<4d}{sum(t['hit'] for t in ts):2d}/{n:<4d}"
              f"{sum(t['fed_tokens'] for t in ts) / n:9.0f} {sum(t['seconds'] for t in ts) / n:8.2f}")
    up = [r["upfront"] for r in rows]
    print(f"upfront (reading the notes): {sum(u['tokens'] for u in up) / n:.0f} tokens, {sum(u['seconds'] for u in up) / n:.2f} s")
    print(f"Per-example results: {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--method", choices=["streaming", "mews", "rag", "rag_hq"], default="mews")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retrieval_size", type=int, default=512)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--mem_chunk", type=int, default=256)
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=40)
    p.add_argument("--query_prev", action="store_true", help="mews: search with previous question + answer + current question")
    p.add_argument("--no_save_turns", dest="save_turns", action="store_false",
                   help="mews: do not add evicted questions/answers to memory")
    p.set_defaults(save_turns=True)
    p.add_argument("--insert_at", choices=["front", "end"], default="front",
                   help="mews: where looked-up text is processed")
    p.add_argument("--prefill_chunk", type=int, default=None,
                   help="mews: process looked-up text in chunks of this many tokens")
    p.add_argument("--n_tokens", type=int, default=6000,
                   help="number of filler tokens in each conversation's notes")
    p.add_argument("--early_tokens", type=int, default=4500,
                   help="filler tokens in the early section containing evictable facts")
    p.add_argument("--late_tokens", type=int, default=400,
                   help="filler tokens in the final section containing recent facts")
    p.add_argument("--n_early", type=int, default=6,
                   help="number of facts placed in the early section")
    p.add_argument("--out", default=None)
    main(p.parse_args())
