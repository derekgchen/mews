"""Cost test: time per question over a long conversation.

Each conversation: ~6,000 tokens of notes with 12 booking facts
    " <First Last> booked room <NNN>, and the reservation code is <ABC-1234>."
then `--turns` turns. Each turn: ~150 tokens of new notes arrive (half the
time containing a new booking), then one question by name about a random
person seen so far: "What is the reservation code for <name>?"

All work is timed (GPU-synchronised), split per turn into:
  read    reading the new notes. streaming/mews: fed through the LLM (with
          eviction; Mews also saves evicted text). rag: only the search
          vectors for new or changed 256-token pieces are computed.
  first   question arrives -> first answer token ready. mews: search, run the
          looked-up text through the LLM, put it into the cache, read the
          question. rag: search, build and read the whole fresh prompt.
  total   read + first + writing the rest of the answer (+ Mews removing the
          looked-up text again).
Accuracy (answer contains the code) is recorded too.

RAG here is the recall-test RAG (fresh prompt: intro + top pieces filling the
budget + question, no conversation history). Streaming systems keep the
conversation in their cache as usual.

Usage (from streaming-llm/):
  CUDA_VISIBLE_DEVICES=0 HF_HOME=../.cache/huggingface HF_HUB_OFFLINE=1 \
    ../.envs/streaming/bin/python examples/eval_cost.py --method mews --n 3
"""
import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_llm.utils import load  # noqa: E402
from streaming_llm.enable_streaming_llm import enable_streaming_llm  # noqa: E402
from streaming_llm.mews import Embedder, MemoryStore, StreamSession  # noqa: E402
from eval_recall import FIRST, LAST, INTRO, SYSTEM, make_code, norm, segment_ids  # noqa: E402


def sync():
    torch.cuda.synchronize()


def new_person(rng, used):
    while True:
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if name not in used:
            used.add(name)
            return dict(name=name, room=str(rng.randint(100, 899)), code=make_code(rng))


def build_conversation(tok, rng, turns, n_start=12, start_tokens=6000, turn_tokens=150):
    sent = lambda p: tok(f" {p['name']} booked room {p['room']}, and the reservation code is {p['code']}.",  # noqa: E731
                         add_special_tokens=False).input_ids
    used = set()
    people = [new_person(rng, used) for _ in range(n_start)]
    prefix = tok(SYSTEM + INTRO, add_special_tokens=True).input_ids
    notes, _ = segment_ids(tok, rng, start_tokens, [sent(p) for p in people])
    steps = []
    for _ in range(turns):
        new = [new_person(rng, used)] if rng.random() < 0.5 else []
        seg, _ = segment_ids(tok, rng, turn_tokens, [sent(p) for p in new])
        people += new
        target = rng.choice(people)
        steps.append(dict(new_ids=seg, target=dict(target), people=[dict(p) for p in people]))
    return dict(prefix=prefix, start=notes, steps=steps)


def fact_ids(tok, p):
    return tok(f" {p['name']} booked room {p['room']}, and the reservation code is {p['code']}.", add_special_tokens=False).input_ids


def last_pos(seq, sub):
    for i in range(len(seq) - len(sub), -1, -1):
        if seq[i : i + len(sub)] == sub:
            return i
    raise ValueError("fact not found")


def hit(texts, p):
    """Looked-up text contains this person's name and code (the fact may be
    split across two pieces; then this counts as a miss)."""
    return any(norm(p["code"]) in norm(t) and norm(p["name"]) in norm(t) for t in texts)


def q_text(p):
    return f"What is the reservation code for {p['name']}?"


def q_ids(tok, j, p):
    """First question continues the USER message holding the notes; later
    ones follow Vicuna's layout. In the streaming systems the new notes of a
    turn arrive as a new USER message."""
    return tok(f"\n\nQuestion: {q_text(p)} Answer briefly. ASSISTANT:", add_special_tokens=False).input_ids


def note_ids(tok, j, seg):
    if j == 0:
        return seg
    return [tok.eos_token_id] + tok("USER: More notes:", add_special_tokens=False).input_ids + seg


def score(answer, step):
    a = norm(answer)
    return dict(correct=norm(step["target"]["code"]) in a,
                wrong_person=any(norm(p["code"]) in a for p in step["people"] if p["name"] != step["target"]["name"]))


def run_stream(model, tok, kv, conv, args, embedder):
    sess = StreamSession(model, tok, kv, use_memory=(args.method == "mews"), embedder=embedder,
                         retrieval_size=args.retrieval_size, top_k=args.top_k, mem_chunk=args.mem_chunk,
                         save_turns=not args.no_save_turns, insert_at=args.insert_at)
    sync(); t0 = time.time()
    sess.stream(conv["prefix"] + conv["start"], chunk=args.chunk)
    sync(); upfront = time.time() - t0
    rows = []
    for j, st in enumerate(conv["steps"]):
        sync(); t0 = time.time()
        sess.stream(note_ids(tok, j, st["new_ids"]), chunk=args.chunk)
        sync(); t1 = time.time()
        answer, info = sess.ask(q_ids(tok, j, st["target"]), q_text(st["target"]), max_gen_len=args.max_gen_len)
        sync(); t2 = time.time()
        fact = fact_ids(tok, st["target"])
        fpos = last_pos(sess.ids, fact)
        rows.append(dict(turn=j, read=t1 - t0, first=sess.t_first - t1, total=t2 - t0,
                         fed_question=len(q_ids(tok, j, st["target"])) + info.get("n_retrieved", 0),
                         back=len(sess.ids) - fpos, in_view=all(p in info["recent_positions"] for p in range(fpos, fpos + len(fact))),
                         hit=hit(info["retrieved"], st["target"]), retrieved=info["retrieved"],
                         answer=answer, target=st["target"]["code"], **score(answer, st)))
    return upfront, rows


@torch.no_grad()
def run_rag(model, tok, conv, args, embedder):
    c, s0 = args.mem_chunk, args.start_size
    enc = lambda t: tok(t, add_special_tokens=False).input_ids  # noqa: E731
    sep, prefix = enc(" ..."), conv["prefix"]
    budget = args.start_size + args.recent_size - args.max_gen_len
    store = MemoryStore(embedder)
    text = list(conv["prefix"] + conv["start"])

    def update_store():
        # pieces of 256 tokens from position s0; (re)embed only new or changed ones
        starts = list(range(s0, len(text), c))
        for k, i in enumerate(starts):
            piece = text[i : i + c]
            if k < len(store.texts) and store.spans[k] == (i, i + len(piece)):
                continue
            t = tok.decode(piece, skip_special_tokens=True)
            v = embedder([t])[0]
            if k < len(store.texts):
                store.texts[k], store.spans[k], store.vecs[k] = t, (i, i + len(piece)), v
            else:
                store.texts.append(t); store.spans.append((i, i + len(piece))); store.vecs.append(v)

    sync(); t0 = time.time()
    update_store()
    sync(); upfront = time.time() - t0
    rows = []
    for j, st in enumerate(conv["steps"]):
        sync(); t0 = time.time()
        text.extend(st["new_ids"])
        update_store()
        sync(); t1 = time.time()
        q = q_ids(tok, j, st["target"])
        avail = budget - len(prefix) - len(q)
        k = max(1, (avail + len(sep)) // (c + len(sep)))
        hits = sorted(store.search(q_text(st["target"]), k), key=lambda h: store.spans[h[0]][0])
        texts = [store.texts[i] for i, _ in hits]
        share = (avail - len(sep) * (len(texts) - 1)) // len(texts)
        ids = list(prefix)
        for i, t in enumerate(texts):
            ids += (sep if i else []) + enc(t)[:share]
        ids += q
        out = model(input_ids=torch.tensor([ids], device=model.device), use_cache=True)
        past, gen = out.past_key_values, []
        nxt = out.logits[:, -1, :].argmax(dim=-1).item()
        t_first = time.time()
        for _ in range(args.max_gen_len):
            if nxt == tok.eos_token_id:
                break
            gen.append(nxt)
            out = model(input_ids=torch.tensor([[nxt]], device=model.device), past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1).item()
        answer = tok.decode(gen, skip_special_tokens=True).strip()
        sync(); t2 = time.time()
        fact = fact_ids(tok, st["target"])
        rows.append(dict(turn=j, read=t1 - t0, first=t_first - t1, total=t2 - t0, fed_question=len(ids),
                         back=len(text) - last_pos(text, fact), in_view=False,
                         hit=hit(texts, st["target"]), retrieved=texts,
                         answer=answer, target=st["target"]["code"], **score(answer, st)))
    return upfront, rows


def main(args):
    model, tok = load(args.model_name_or_path)
    kv, embedder = None, None
    if args.method != "streaming":
        embedder = Embedder(device=model.device)
    if args.method != "rag":
        recent = args.recent_size - (args.retrieval_size if args.method == "mews" else 0)
        kv = enable_streaming_llm(model, start_size=args.start_size, recent_size=recent)
    label = args.label or args.method
    args.out = args.out or f"results/cost_{label}.jsonl"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rng = random.Random(args.seed)
    convs = [build_conversation(tok, rng, args.turns) for _ in range(args.n)]
    # warm-up so the first timed turn is not paying one-off GPU start-up costs
    warm = build_conversation(tok, random.Random(999), 2)
    (run_rag(model, tok, warm, args, embedder) if args.method == "rag" else run_stream(model, tok, kv, warm, args, embedder))
    allrows = []
    with open(args.out, "w") as f:
        for e, conv in enumerate(convs):
            upfront, rows = (run_rag(model, tok, conv, args, embedder) if args.method == "rag"
                             else run_stream(model, tok, kv, conv, args, embedder))
            for r in rows:
                r.update(conversation=e, method=label)
                f.write(json.dumps(r) + "\n")
            allrows += rows
            print(f"[conv {e}] upfront={upfront:.2f}s correct={sum(r['correct'] for r in rows)}/{len(rows)}", flush=True)
    n = len(allrows)
    avg = lambda k: sum(r[k] for r in allrows) / n  # noqa: E731
    med = lambda k: sorted(r[k] for r in allrows)[n // 2]  # noqa: E731
    print(f"\n{label}: questions={n} correct={sum(r['correct'] for r in allrows)}/{n} "
          f"wrong_person={sum(r['wrong_person'] for r in allrows)}")
    print(f"  per turn (s): read avg={avg('read'):.3f}  first-token avg={avg('first'):.3f} median={med('first'):.3f}  "
          f"total avg={avg('total'):.3f}")
    print(f"  tokens read by the LLM for the question: avg={avg('fed_question'):.0f}")
    print(f"  fact in view {sum(r['in_view'] for r in allrows)}/{n}; looked-up text had the fact {sum(r['hit'] for r in allrows)}/{n}")
    for name, rs in (("in view", [r for r in allrows if r["in_view"]]), ("out of view, found", [r for r in allrows if not r["in_view"] and r["hit"]]),
                     ("out of view, not found", [r for r in allrows if not r["in_view"] and not r["hit"]])):
        print(f"  {name:24s} correct {sum(r['correct'] for r in rs)}/{len(rs)}")
    print(f"Per-turn results: {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--method", choices=["streaming", "mews", "rag"], default="mews")
    p.add_argument("--label", default=None)
    p.add_argument("--n", type=int, default=3)
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--retrieval_size", type=int, default=512)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--mem_chunk", type=int, default=256)
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=32)
    p.add_argument("--no_save_turns", action="store_true", help="mews: keep questions/answers out of memory")
    p.add_argument("--insert_at", choices=["front", "end"], default="front")
    p.add_argument("--out", default=None)
    main(p.parse_args())
