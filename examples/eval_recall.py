"""Controlled-recall test: plain StreamingLLM vs Mews (Vicuna-13B).

Each example: a made-up fact ("The reservation code for <name> is <code>."),
then unrelated filler text of a chosen length (the "distance", in tokens),
then a question asking for the code. The text is streamed through the model in
fixed-size chunks with StreamingLLM eviction (4 sink tokens + recent window),
so the fact is dropped from the cache once it is far enough back.

Per example we record whether the fact was still in the cache when the question
was asked, the model's answer, and two scores (after uppercasing and removing
everything except letters and digits):
  exact    - answer equals the code
  contains - answer contains the code

Usage:
  CUDA_VISIBLE_DEVICES=7 HF_HOME=../.cache/huggingface HF_HUB_OFFLINE=1 \
    ../.envs/streaming/bin/python examples/eval_recall.py --method mews --n_per_distance 4
"""
import warnings

warnings.filterwarnings("ignore")

import argparse
import json
import os
import random
import re
import string
import sys
from collections import defaultdict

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
INTRO = (
    " USER: Please read the following notes carefully. "
    "I will ask you a question about them at the end.\n\n"
)

FIRST = ["Priya", "Marcus", "Elena", "Tobias", "Aiko", "Diego", "Fatima", "Jonas",
         "Lucia", "Omar", "Ingrid", "Kwame", "Sofia", "Ravi", "Hannah", "Mateo",
         "Yuki", "Nadia", "Felix", "Amara"]
LAST = ["Natarajan", "Okafor", "Lindqvist", "Moreau", "Tanaka", "Castillo",
        "Haddad", "Becker", "Romano", "Farouk", "Sorensen", "Mensah", "Petrova",
        "Iyer", "Kowalski", "Alvarez", "Nakamura", "Rahimi", "Weber", "Diallo"]

# Unrelated filler: short neutral sentences, shuffled per example.
FILLER = [
    "The river near the old mill freezes over most winters.",
    "Many bakeries start preparing dough well before sunrise.",
    "A typical honeybee visits hundreds of flowers in a single trip.",
    "The library extended its weekend hours during exam season.",
    "Copper turns green over time as it reacts with the air.",
    "Some mountain roads close entirely when heavy snow arrives.",
    "The museum's newest exhibit focuses on early printing presses.",
    "Tomatoes grow best with steady watering and plenty of sun.",
    "The ferry schedule changes slightly between summer and autumn.",
    "Owls can rotate their heads much farther than most birds.",
    "Local farmers often trade seeds at the spring market.",
    "The train station was renovated with a larger waiting hall.",
    "Clouds that look like stacked cotton usually mean fair weather.",
    "A good cast iron pan can last for several generations.",
    "The choir rehearses every Thursday evening in the town hall.",
    "Some deserts bloom with wildflowers after rare heavy rains.",
    "The bridge was painted a darker shade of red last year.",
    "Glass is made by melting sand at very high temperatures.",
    "The park added new benches along the walking trail.",
    "Dolphins communicate using a wide range of clicks and whistles.",
    "The bookstore on the corner sells mostly used paperbacks.",
    "Maple syrup is produced by boiling down the sap of maple trees.",
    "Lighthouses once relied on oil lamps and large lenses.",
    "The school garden grows beans, squash, and sunflowers.",
    "Wind patterns shift noticeably as the seasons change.",
    "The orchestra tuned their instruments before the concert began.",
    "Penguins huddle together to stay warm during storms.",
    "The city replaced its old streetlights with brighter ones.",
    "Fresh bread tends to go stale faster in dry climates.",
    "Volcanic soil is often very fertile for growing crops.",
    "The hiking club meets at the trailhead on Saturday mornings.",
    "Coral reefs support an enormous variety of marine life.",
    "The cafe changes its seasonal menu four times a year.",
    "Old maps sometimes show islands that do not actually exist.",
    "Sunflowers tend to face east as they mature.",
    "The bus route was extended to reach the new neighborhood.",
    "Salt was once valuable enough to be used as payment.",
    "The pottery class uses a kiln behind the community center.",
    "Thunder is the sound produced by the rapid expansion of air.",
    "The marathon route passes through five different districts.",
]


def make_code(rng):
    letters = "".join(rng.choice(string.ascii_uppercase) for _ in range(3))
    digits = "".join(rng.choice(string.digits) for _ in range(4))
    return f"{letters}-{digits}"


def norm(s):
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def filler_ids(tokenizer, rng, n_tokens):
    """Token ids of shuffled filler sentences, cut to exactly n_tokens."""
    ids = []
    pool = []
    while len(ids) < n_tokens:
        if not pool:
            pool = FILLER[:]
            rng.shuffle(pool)
        ids += tokenizer(" " + pool.pop(), add_special_tokens=False).input_ids
    return ids[:n_tokens]


def segment_ids(tokenizer, rng, n_tokens, inserts):
    """Exactly n_tokens of filler with the sentences in `inserts` (token-id
    lists) placed at random sentence boundaries. Inserts that do not fit are
    dropped. Returns (ids, kept_inserts)."""
    kept, used = [], 0
    for ins in inserts:
        if used + len(ins) <= n_tokens:
            kept.append(ins)
            used += len(ins)
    filler = filler_ids(tokenizer, rng, n_tokens - used)
    # split filler into sentence-sized pieces at the "." token boundaries
    pieces, cur = [], []
    for t in filler:
        cur.append(t)
        if tokenizer.convert_ids_to_tokens(t) == ".":
            pieces.append(cur)
            cur = []
    if cur:
        pieces.append(cur)
    # never insert after the last (possibly cut-off) piece
    for ins in kept:
        pieces.insert(rng.randint(0, max(len(pieces) - 1, 0)), ins)
    return [t for piece in pieces for t in piece], kept


def build_example(tokenizer, rng, distance, lead_tokens, n_distractors=0):
    name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
    code = make_code(rng)
    fact_sent = lambda n, c: tokenizer(  # noqa: E731
        f" The reservation code for {n} is {c}.", add_special_tokens=False
    ).input_ids
    # look-alike facts: other people (distinct full names), random codes
    others, distractors = {name}, []
    while len(distractors) < n_distractors:
        n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        if n not in others:
            others.add(n)
            distractors.append((n, make_code(rng)))
    # place each look-alike before or after the real fact, in proportion to
    # how much text there is on each side
    before = [d for d in distractors if rng.random() < lead_tokens / (lead_tokens + distance)]
    after = [d for d in distractors if d not in before]
    prefix = tokenizer(SYSTEM + INTRO, add_special_tokens=True).input_ids
    lead, kept_b = segment_ids(tokenizer, rng, lead_tokens, [fact_sent(*d) for d in before])
    fact = fact_sent(name, code)
    gap, kept_a = segment_ids(tokenizer, rng, distance, [fact_sent(*d) for d in after])
    kept_ids = kept_b + kept_a
    kept = [d for d in distractors if fact_sent(*d) in kept_ids]
    question = tokenizer(
        f"\n\nQuestion: What is the reservation code for {name}? "
        "Reply with only the code. ASSISTANT:",
        add_special_tokens=False,
    ).input_ids
    doc = prefix + lead + fact + gap
    fact_span = (len(prefix) + len(lead), len(prefix) + len(lead) + len(fact))
    query = f"What is the reservation code for {name}?"
    return dict(
        name=name, code=code, doc=doc, question=question, fact_span=fact_span,
        query=query, distractors=kept, prefix_len=len(prefix),
    )


def run_example(model, tokenizer, kv_cache, ex, args, embedder):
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
    fs, fe = ex["fact_span"]
    in_cache = all(p in info["recent_positions"] for p in range(fs, fe))
    hit = any(norm(ex["code"]) in norm(t) for t in info["retrieved"])
    return answer, in_cache, hit, info


@torch.no_grad()
def run_rag_example(model, tokenizer, ex, args, embedder):
    """Standard RAG: no streaming cache. Cut all text received so far into
    mem_chunk-token pieces (same boundaries as Mews: consecutive runs starting
    after the sink tokens), retrieve as many top pieces as fit in the same
    total budget, and answer from a fresh prompt:
        system + intro, retrieved pieces (stream order), question."""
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
    past, step = None, args.prefill_chunk or len(ids)  # read the prompt in pieces if asked (same result)
    for i in range(0, len(ids), step):
        out = model(input_ids=torch.tensor([ids[i : i + step]], device=model.device), past_key_values=past, use_cache=True)
        past = out.past_key_values
    gen = []
    tok = out.logits[:, -1, :].argmax(dim=-1).item()
    for _ in range(args.max_gen_len):
        if tok == tokenizer.eos_token_id:
            break
        gen.append(tok)
        out = model(input_ids=torch.tensor([[tok]], device=model.device), past_key_values=past, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1, :].argmax(dim=-1).item()
    answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
    hit = any(norm(ex["code"]) in norm(t) for t in texts)
    info = dict(retrieved=texts, cache_len=len(ids) + len(gen), n_saved=len(store.texts), rag_k=len(texts))
    return answer, False, hit, info


def main(args):
    model, tokenizer = load(args.model_name_or_path)
    recent = args.recent_size
    embedder = None
    if args.method == "mews":
        # same total budget as plain StreamingLLM: carve the retrieved region
        # out of the recent window
        recent = args.recent_size - args.retrieval_size
        embedder = Embedder(device=model.device)
    if args.method == "rag":
        # fresh prompt per question; no streaming cache or position shift
        embedder = Embedder(device=model.device)
        kv_cache = None
        print(f"method=rag budget={args.start_size + args.recent_size} pieces={args.rag_k or 'fill budget'}")
    else:
        kv_cache = enable_streaming_llm(model, start_size=args.start_size, recent_size=recent)
        print(f"method={args.method} sinks={args.start_size} retrieved<={args.retrieval_size if args.method == 'mews' else 0} recent={recent}")
    args.out = args.out or f"results/recall_{args.method}.jsonl"
    rng = random.Random(args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    rows = []
    with open(args.out, "w") as f:
        for d in args.distances:
            for k in range(args.n_per_distance):
                ex = build_example(tokenizer, rng, d, args.lead_tokens, args.n_distractors)
                if args.method == "rag":
                    answer, in_cache, hit, info = run_rag_example(model, tokenizer, ex, args, embedder)
                else:
                    answer, in_cache, hit, info = run_example(
                        model, tokenizer, kv_cache, ex, args, embedder
                    )
                row = dict(
                    distance=d,
                    name=ex["name"],
                    code=ex["code"],
                    answer=answer,
                    method=args.method,
                    fact_in_cache=in_cache,
                    retrieval_hit=hit,
                    retrieved=info["retrieved"],
                    exact=norm(answer) == norm(ex["code"]),
                    contains=norm(ex["code"]) in norm(answer),
                    wrong_person=any(norm(c) in norm(answer) for _, c in ex["distractors"]),
                    n_distractors=len(ex["distractors"]),
                    distractors=ex["distractors"],
                    total_tokens=len(ex["doc"]) + len(ex["question"]),
                    cache_len_at_answer=info["cache_len"],
                    n_saved=info["n_saved"],
                    rag_k=info.get("rag_k"),
                )
                rows.append(row)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"[d={d:5d} #{k}] in_cache={in_cache!s:5} hit={hit!s:5} "
                    f"contains={row['contains']!s:5} code={ex['code']} answer={answer!r}",
                    flush=True,
                )

    by_d = defaultdict(list)
    for r in rows:
        by_d[r["distance"]].append(r)
    print(f"\nmethod={args.method}")
    print("distance  n  fact_in_cache  retrieval_hit  exact  contains  wrong_person")
    for d in sorted(by_d):
        rs = by_d[d]
        n = len(rs)
        print(
            f"{d:8d} {n:2d}  {sum(r['fact_in_cache'] for r in rs):>6d}/{n:<6d}"
            f"{sum(r['retrieval_hit'] for r in rs):>7d}/{n:<6d}"
            f"{sum(r['exact'] for r in rs):>3d}/{n:<3d}"
            f"{sum(r['contains'] for r in rs):>4d}/{n:<6d}"
            f"{sum(r['wrong_person'] for r in rs):>4d}/{n}"
        )
    print(f"\nPer-example results: {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--method", choices=["streaming", "mews", "rag"], default="streaming")
    p.add_argument("--retrieval_size", type=int, default=512)
    p.add_argument("--top_k", type=int, default=2)
    p.add_argument("--mem_chunk", type=int, default=256)
    p.add_argument(
        "--insert_at", choices=["front", "end"], default="front",
        help="Mews: where looked-up text goes (default preserves prior behavior)",
    )
    p.add_argument(
        "--prefill_chunk", type=int, default=None,
        help="Mews: process looked-up text in chunks; RAG: read the prompt in chunks",
    )
    p.add_argument("--rag_k", type=int, default=None, help="pieces for RAG; default fills the budget")
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--max_gen_len", type=int, default=32)
    p.add_argument("--lead_tokens", type=int, default=100)
    p.add_argument("--n_distractors", type=int, default=0)
    p.add_argument(
        "--distances", type=int, nargs="+", default=[100, 800, 1500, 2500, 4000]
    )
    p.add_argument("--n_per_distance", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    main(p.parse_args())
