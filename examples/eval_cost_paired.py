"""Paired cost test: several systems answer the same conversation turn by turn
inside one process on one GPU, so machine load affects them equally.

Conversations, timing and scoring are the same as eval_cost.py. Each turn,
every system reads the new notes and answers the question before the next
turn starts; the order of systems rotates every turn. One warm-up
conversation is run first.

Systems (fixed):
  mews_best  Mews, 1,024 looked-up tokens / 4 pieces, conversation turns kept
             out of memory, looked-up text placed right before the question
  mews_orig  original Mews: 512 / 2 pieces, turns saved, text at the front
  rag        standard RAG (fresh prompt, no conversation history)

The model gets StreamingLLM's position-shift attention once; each streaming
system has its own cache-size object.

Usage (from streaming-llm/):
  CUDA_VISIBLE_DEVICES=0 HF_HOME=../.cache/huggingface HF_HUB_OFFLINE=1 \
    ../.envs/streaming/bin/python examples/eval_cost_paired.py --seed 1 --n 6 --conv 0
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
from streaming_llm.kv_cache import StartRecentKVCache  # noqa: E402
from streaming_llm.mews import Embedder, MemoryStore, StreamSession  # noqa: E402
from eval_cost import build_conversation, fact_ids, hit, last_pos, note_ids, q_ids, q_text, score, sync  # noqa: E402

ALL_SYSTEMS = {
    "mews_best": dict(retrieval_size=1024, top_k=4, save_turns=False, insert_at="end"),
    "mews_orig": dict(retrieval_size=512, top_k=2, save_turns=True, insert_at="front"),
    "mews_best_r4096": dict(retrieval_size=4096, top_k=16, save_turns=False, insert_at="end"),
    "streaming": dict(retrieval_size=0, top_k=0, save_turns=False, insert_at="end", use_memory=False),  # plain StreamingLLM
    "rag": None,
}
SYSTEMS = {k: ALL_SYSTEMS[k] for k in ("mews_best", "mews_orig", "rag")}  # default set (Run 14)


def stream_turns(model, tok, conv, args, embedder, cfg):
    kv = StartRecentKVCache(start_size=args.start_size, recent_size=args.recent_size - cfg["retrieval_size"],
                            k_seq_dim=2, v_seq_dim=2)
    sess = StreamSession(model, tok, kv, use_memory=cfg.get("use_memory", True), embedder=embedder,
                         retrieval_size=cfg["retrieval_size"], top_k=cfg["top_k"], mem_chunk=args.mem_chunk,
                         save_turns=cfg["save_turns"], insert_at=cfg["insert_at"])
    if args.prefill_chunk:
        sess.insert_chunk = args.prefill_chunk
    sess.stream(conv["prefix"] + conv["start"], chunk=args.chunk)
    yield None  # upfront done
    for j, st in enumerate(conv["steps"]):
        sync(); t0 = time.time()
        sess.stream(note_ids(tok, j, st["new_ids"]), chunk=args.chunk)
        sync(); t1 = time.time()
        q = q_ids(tok, j, st["target"])
        answer, info = sess.ask(q, q_text(st["target"]), max_gen_len=args.max_gen_len)
        sync(); t2 = time.time()
        fact = fact_ids(tok, st["target"])
        fpos = last_pos(sess.ids, fact)
        yield dict(turn=j, read=t1 - t0, first=sess.t_first - t1, total=t2 - t0,
                   fed_question=len(q) + info.get("n_retrieved", 0),
                   in_view=all(p in info["recent_positions"] for p in range(fpos, fpos + len(fact))),
                   hit=hit(info["retrieved"], st["target"]), retrieved=info["retrieved"],
                   answer=answer, target=st["target"]["code"], **score(answer, st))


@torch.no_grad()
def rag_turns(model, tok, conv, args, embedder):
    c, s0 = args.mem_chunk, args.start_size
    enc = lambda t: tok(t, add_special_tokens=False).input_ids  # noqa: E731
    sep, prefix = enc(" ..."), conv["prefix"]
    budget = args.start_size + args.recent_size - args.max_gen_len
    store = MemoryStore(embedder)
    text = list(conv["prefix"] + conv["start"])

    def update_store():
        for k, i in enumerate(range(s0, len(text), c)):
            piece = text[i : i + c]
            if k < len(store.texts) and store.spans[k] == (i, i + len(piece)):
                continue
            t = tok.decode(piece, skip_special_tokens=True)
            v = embedder([t])[0]
            if k < len(store.texts):
                store.texts[k], store.spans[k], store.vecs[k] = t, (i, i + len(piece)), v
            else:
                store.texts.append(t); store.spans.append((i, i + len(piece))); store.vecs.append(v)

    update_store()
    yield None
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
        past = None
        step = args.prefill_chunk or len(ids)  # read the prompt in pieces if asked (same result)
        for i in range(0, len(ids), step):
            out = model(input_ids=torch.tensor([ids[i : i + step]], device=model.device), past_key_values=past, use_cache=True)
            past = out.past_key_values
        gen = []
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
        del past, out  # free RAG's prompt cache before the other systems run
        yield dict(turn=j, read=t1 - t0, first=t_first - t1, total=t2 - t0, fed_question=len(ids),
                   in_view=False, hit=hit(texts, st["target"]), retrieved=texts,
                   answer=answer, target=st["target"]["code"], **score(answer, st))


def run_paired(model, tok, conv, args, embedder, f=None, conv_id=None):
    gens = {name: (rag_turns(model, tok, conv, args, embedder) if cfg is None
                   else stream_turns(model, tok, conv, args, embedder, cfg)) for name, cfg in SYSTEMS.items()}
    for g in gens.values():
        next(g)  # read the opening notes
    names = list(gens)
    for j in range(len(conv["steps"])):
        order = names[j % len(names):] + names[: j % len(names)]
        for name in order:
            row = next(gens[name])
            row.update(system=name, conversation=conv_id, order=order.index(name))
            if f:
                f.write(json.dumps(row) + "\n")
                f.flush()


def main(args):
    model, tok = load(args.model_name_or_path)
    enable_streaming_llm(model, start_size=args.start_size, recent_size=args.recent_size)  # patches attention only
    embedder = Embedder(device=model.device)
    rng = random.Random(args.seed)
    global SYSTEMS
    if args.systems:
        SYSTEMS = {k: ALL_SYSTEMS[k] for k in args.systems}
    size = dict(n_start=args.n_start, start_tokens=args.start_tokens)
    convs = [build_conversation(tok, rng, args.turns, **size) for _ in range(args.n)]
    run_paired(model, tok, build_conversation(tok, random.Random(999), 2, **size), args, embedder)  # warm-up
    args.out = args.out or f"results/costpair_seed{args.seed}_conv{args.conv}.jsonl"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        run_paired(model, tok, convs[args.conv], args, embedder, f, conv_id=args.conv)
    rows = [json.loads(l) for l in open(args.out)]
    for name in SYSTEMS:
        rs = [r for r in rows if r["system"] == name]
        n = len(rs)
        avg = lambda k: sum(r[k] for r in rs) / n  # noqa: E731
        print(f"{name:10s} correct {sum(r['correct'] for r in rs)}/{n}  found {sum(r['hit'] for r in rs)}/{n}  "
              f"first-token {avg('first'):.3f}s  whole turn {avg('total'):.3f}s  read {avg('read'):.3f}s")
    print(f"Per-turn results: {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--n", type=int, default=6, help="conversations generated for this seed")
    p.add_argument("--conv", type=int, default=0, help="which of them to run")
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--mem_chunk", type=int, default=256)
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=32)
    p.add_argument("--systems", nargs="+", choices=list(ALL_SYSTEMS), default=None)
    p.add_argument("--n_start", type=int, default=12, help="bookings in the opening notes")
    p.add_argument("--start_tokens", type=int, default=6000, help="length of the opening notes")
    p.add_argument("--prefill_chunk", type=int, default=None, help="read RAG's prompt and Mews's looked-up text in pieces of this many tokens")
    p.add_argument("--out", default=None)
    main(p.parse_args())
