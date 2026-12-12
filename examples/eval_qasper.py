"""Qasper long-document QA (LongBench version): plain StreamingLLM vs Mews vs
standard RAG (Vicuna-13B).

Prompt, answer length (128 tokens) and score follow LongBench exactly
(data/longbench/official/: dataset2prompt.json, dataset2maxlen.json,
metrics.py, eval.py). Score = word-overlap F1 between the answer and each
reference answer after LongBench's normalisation (lowercase, drop punctuation
and a/an/the), best over the references, averaged and x100.

The LongBench prompt is wrapped in Vicuna's chat layout (as LongBench does for
Vicuna) and split in two:
  document = system + " USER: " + instruction + "Article: <paper>"
  question = "\n\n Answer the question ... Question: <q>\n\nAnswer: ASSISTANT:"
The document is streamed in 256-token chunks with eviction (same as the
recall test); the question is then asked as in eval_recall.py. Mews and RAG
search with the question text alone.

Usage (from streaming-llm/):
  CUDA_VISIBLE_DEVICES=5 HF_HOME=../.cache/huggingface HF_HUB_OFFLINE=1 \
    ../.envs/streaming/bin/python examples/eval_qasper.py --method mews --limit 3
"""
import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
import re
import string
import sys
import time
from collections import Counter

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from streaming_llm.utils import load  # noqa: E402
from streaming_llm.enable_streaming_llm import enable_streaming_llm  # noqa: E402
from streaming_llm.mews import Embedder, MemoryStore, StreamSession  # noqa: E402

SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)
OFFICIAL = os.path.join(os.path.dirname(__file__), "..", "data", "longbench", "official")


# ---- LongBench scoring, copied from official/metrics.py -------------------
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def f1_score(prediction, ground_truth):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    return (2 * precision * recall) / (precision + recall)


def qa_f1_score(prediction, ground_truth):
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def best_f1(prediction, answers):
    return max(qa_f1_score(prediction, a) for a in answers)


# ---- building examples ----------------------------------------------------
def build_example(tokenizer, row, template):
    head, tail = template.split("{context}")
    prefix = tokenizer(SYSTEM + " USER: " + head, add_special_tokens=True).input_ids
    span = None
    if row.get("parts"):  # joined papers (build_qasper_joined.py): record where the question's paper is
        context = []
        for j, part in enumerate(row["parts"]):
            ids = tokenizer(part + ("\n\n" if j < len(row["parts"]) - 1 else ""), add_special_tokens=False).input_ids
            if j == row["target"]:
                span = (len(prefix) + len(context), len(prefix) + len(context) + len(ids))
            context += ids
    else:
        context = tokenizer(row["context"], add_special_tokens=False).input_ids
    question = tokenizer(
        tail.replace("{input}", row["input"]) + " ASSISTANT:", add_special_tokens=False
    ).input_ids
    target_text = row["parts"][row["target"]] if row.get("parts") else row["context"]
    return dict(doc=prefix + context, question=question, prefix_len=len(prefix), query=row["input"],
                span=span, target_text=target_text)


def from_target(texts, target_text):
    """How many retrieved pieces come from the question's paper (rough text match)."""
    t = normalize_answer(target_text)
    return sum(normalize_answer(x)[:120] in t for x in texts if normalize_answer(x))


def answer_in(answers, texts):
    """Rough check: some reference answer (normalised) appears word-for-word in
    the given text. Only meaningful for short extractive answers."""
    t = " " + " ".join(normalize_answer(x) for x in texts) + " "
    return any(
        normalize_answer(a) not in ("", "yes", "no", "unanswerable")
        and " " + normalize_answer(a) + " " in t
        for a in answers
    )


# ---- running --------------------------------------------------------------
@torch.no_grad()
def greedy(model, tokenizer, ids, max_gen_len, prefill_chunk=None):
    past, step = None, prefill_chunk or len(ids)  # read the prompt in pieces if asked (same result)
    for i in range(0, len(ids), step):
        out = model(input_ids=torch.tensor([ids[i : i + step]], device=model.device), past_key_values=past, use_cache=True)
        past = out.past_key_values
    gen = []
    tok = out.logits[:, -1, :].argmax(dim=-1).item()
    for _ in range(max_gen_len):
        if tok == tokenizer.eos_token_id:
            break
        gen.append(tok)
        out = model(input_ids=torch.tensor([[tok]], device=model.device), past_key_values=past, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1).item()
    return tokenizer.decode(gen, skip_special_tokens=True).strip(), len(gen)


def run_stream(model, tokenizer, kv_cache, ex, args, embedder):
    sess = StreamSession(
        model, tokenizer, kv_cache,
        use_memory=(args.method == "mews"), embedder=embedder,
        retrieval_size=args.retrieval_size, top_k=args.top_k, mem_chunk=args.mem_chunk,
        insert_at=args.insert_at,
    )
    if args.prefill_chunk:
        sess.insert_chunk = args.prefill_chunk
    sess.stream(ex["doc"], chunk=args.chunk)
    answer, info = sess.ask(ex["question"], ex["query"], max_gen_len=args.max_gen_len)
    recent = sorted(info["recent_positions"])
    if ex["span"]:
        a, b = ex["span"]
        info["target_in_view"] = sum(a <= p < b for p in recent) / (b - a)
    info["recent_text"] = tokenizer.decode([ex["doc"][p] for p in recent if p < len(ex["doc"])], skip_special_tokens=True)
    return answer, info


def run_rag(model, tokenizer, ex, args, embedder):
    """Same as eval_recall.run_rag_example: pieces with Mews's boundaries, as
    many top pieces as fit the budget, fresh prompt prefix + pieces + question."""
    doc, q = ex["doc"], ex["question"]
    store = MemoryStore(embedder)
    s0, c = args.start_size, args.mem_chunk
    for i in range(s0, len(doc), c):
        store.add(tokenizer.decode(doc[i : i + c], skip_special_tokens=True), (i, min(i + c, len(doc))))
    enc = lambda t: tokenizer(t, add_special_tokens=False).input_ids  # noqa: E731
    sep = enc(" ...")
    prefix = doc[: ex["prefix_len"]]
    budget = args.start_size + args.recent_size - args.max_gen_len
    avail = budget - len(prefix) - len(q)
    k = args.rag_k or max(1, (avail + len(sep)) // (c + len(sep)))
    hits = sorted(store.search(ex["query"], k), key=lambda h: store.spans[h[0]][0])
    texts = [store.texts[i] for i, _ in hits]
    share = (avail - len(sep) * (len(texts) - 1)) // len(texts)
    ids = list(prefix)
    for j, t in enumerate(texts):
        ids += (sep if j else []) + enc(t)[:share]
    ids += q
    assert len(ids) <= budget, (len(ids), budget)
    answer, n_gen = greedy(model, tokenizer, ids, args.max_gen_len, args.prefill_chunk)
    return answer, dict(retrieved=texts, cache_len=len(ids) + n_gen, n_saved=len(store.texts), rag_k=len(texts), recent_text="")


def main(args):
    template = json.load(open(os.path.join(OFFICIAL, "dataset2prompt.json")))["qasper"]
    assert args.max_gen_len == json.load(open(os.path.join(OFFICIAL, "dataset2maxlen.json")))["qasper"]
    rows = [json.loads(l) for l in open(args.data)]
    rows = rows[args.start : args.start + args.limit if args.limit else None]

    model, tokenizer = load(args.model_name_or_path)
    embedder, kv_cache = None, None
    if args.method in ("mews", "rag"):
        embedder = Embedder(device=model.device)
    if args.method == "rag":
        print(f"method=rag budget={args.start_size + args.recent_size}")
    else:
        recent = args.recent_size - (args.retrieval_size if args.method == "mews" else 0)
        kv_cache = enable_streaming_llm(model, start_size=args.start_size, recent_size=recent)
        print(f"method={args.method} sinks={args.start_size} recent={recent}")

    args.out = args.out or f"results/qasper_{args.method}.jsonl"
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    scores = []
    with open(args.out, "w") as f:
        for i, row in enumerate(rows):
            t0 = time.time()
            ex = build_example(tokenizer, row, template)
            if args.method == "rag":
                answer, info = run_rag(model, tokenizer, ex, args, embedder)
            else:
                answer, info = run_stream(model, tokenizer, kv_cache, ex, args, embedder)
            score = best_f1(answer, row["answers"])
            scores.append(score)
            out = dict(
                idx=args.start + i, _id=row["_id"], method=args.method, question=row["input"],
                answers=row["answers"], answer=answer, f1=score,
                total_tokens=len(ex["doc"]) + len(ex["question"]),
                answer_in_recent=answer_in(row["answers"], [info["recent_text"]]),
                answer_in_retrieved=answer_in(row["answers"], info["retrieved"]),
                retrieved=info["retrieved"], cache_len_at_answer=info["cache_len"],
                n_saved=info["n_saved"], rag_k=info.get("rag_k"), seconds=round(time.time() - t0, 1),
                paper=row.get("paper"), target_span=ex["span"], doc_tokens=len(ex["doc"]),
                target_in_view=info.get("target_in_view"),
                retrieved_from_target=from_target(info["retrieved"], ex["target_text"]),
            )
            f.write(json.dumps(out) + "\n")
            f.flush()
            print(f"[{args.start + i:3d}] tok={out['total_tokens']:5d} f1={score:.2f} "
                  f"{time.time() - t0:5.1f}s answer={answer!r} gold={row['answers'][0]!r}", flush=True)
    print(f"\nmethod={args.method} n={len(scores)} LongBench score={100 * sum(scores) / len(scores):.2f}")
    print(f"Per-example results: {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--method", choices=["streaming", "mews", "rag"], default="streaming")
    p.add_argument("--data", default="data/longbench/qasper.jsonl")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--retrieval_size", type=int, default=512)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--mem_chunk", type=int, default=256)
    p.add_argument("--rag_k", type=int, default=None)
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=128)
    p.add_argument("--insert_at", choices=["front", "end"], default="front", help="Mews: where looked-up text goes")
    p.add_argument("--prefill_chunk", type=int, default=None, help="read RAG's prompt and Mews's looked-up text in pieces")
    p.add_argument("--out", default=None)
    main(p.parse_args())
