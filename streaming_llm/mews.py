"""Mews: StreamingLLM plus retrieval from evicted text.

Cache layout while answering a question:

    [ sink tokens ][ retrieved tokens (<= retrieval_size) ][ recent window ]

Between questions the retrieved region is empty. Tokens pushed out of the
recent window are collected in a buffer; every `mem_chunk` tokens the buffer is
decoded back to text, embedded, and saved in an in-memory store (text + vector
+ where it came from). At question time the question is embedded, the top-k
most similar saved pieces are looked up, run through the model with only the
sink tokens visible, and their cache entries are inserted right after the
sinks. Han Lab's position-shift attention numbers positions by place in the
cache, so the inserted text gets positions start_size .. start_size + r - 1.
After the answer, `clear_retrieved()` removes the region again.

With use_memory=False the class behaves exactly like plain StreamingLLM.
"""
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

RETRIEVED_PREFIX = " (Earlier notes retrieved from memory: "
RETRIEVED_SUFFIX = ")\n"


class Embedder:
    """Sentence embeddings with all-MiniLM-L6-v2 (mean pooling, unit length)."""

    def __init__(self, name="sentence-transformers/all-MiniLM-L6-v2", device="cuda"):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, texts):
        batch = self.tok(
            texts, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ).to(self.device)
        out = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        vec = (out * mask).sum(1) / mask.sum(1)
        return F.normalize(vec, dim=-1)


class MemoryStore:
    """Plain list of saved pieces: text, embedding, and absolute token span."""

    def __init__(self, embedder):
        self.embedder = embedder
        self.texts, self.spans, self.vecs = [], [], []

    def add(self, text, span):
        self.texts.append(text)
        self.spans.append(span)
        self.vecs.append(self.embedder([text])[0])

    def search(self, query, k):
        if not self.texts:
            return []
        q = self.embedder([query])[0]
        sims = torch.stack(self.vecs) @ q
        top = sims.topk(min(k, len(self.texts))).indices.tolist()
        return [(i, sims[i].item()) for i in top]


class StreamSession:
    def __init__(
        self,
        model,
        tokenizer,
        kv_cache,
        use_memory=False,
        embedder=None,
        retrieval_size=512,
        top_k=2,
        mem_chunk=256,
        save_turns=True,
        insert_at="front",
    ):
        self.model, self.tok, self.kv = model, tokenizer, kv_cache
        self.use_memory = use_memory
        self.store = MemoryStore(embedder) if use_memory else None
        self.retrieval_size, self.top_k, self.mem_chunk = retrieval_size, top_k, mem_chunk
        # save_turns=False: questions and answers (fed by ask) are never saved
        # to memory; only text fed by stream() is
        self.save_turns = save_turns
        # insert_at="front": looked-up text is read with only the sinks visible
        # and spliced in right after them (original Mews). "end": it is read
        # with the whole cache visible and appended right before the question.
        assert insert_at in ("front", "end")
        self.insert_at = insert_at
        self.ret_start = None
        self.insert_chunk = 2048  # "end": looked-up text is read in pieces this long
        self.is_turn = []  # per absolute position: fed by ask()
        self.past = None
        self.pos = []  # absolute stream position of each cache entry (-1 = retrieved)
        self.ids = []  # every token id streamed so far, by absolute position
        self.buffer = []  # absolute positions evicted but not yet saved
        self.n_retrieved = 0

    # ---- streaming -------------------------------------------------------
    def _cache_len(self):
        return 0 if self.past is None else self.past[0][0].size(self.kv.k_seq_dim)

    def make_room(self, n):
        """StreamingLLM eviction of the recent window; evicted positions go to
        the memory buffer. Must not be called while a retrieved region is in."""
        assert self.n_retrieved == 0
        if self.past is None:
            return
        before = self._cache_len()
        self.past = self.kv.evict_for_space(self.past, n)
        after = self._cache_len()
        if after < before:
            s = self.kv.start_size
            keep_from = before - (after - s)
            if self.use_memory:
                self.buffer += [p for p in self.pos[s:keep_from] if self.save_turns or not self.is_turn[p]]
                while len(self.buffer) >= self.mem_chunk:
                    self._save(self.buffer[: self.mem_chunk])
                    self.buffer = self.buffer[self.mem_chunk :]
            self.pos = self.pos[:s] + self.pos[keep_from:]

    def _save(self, positions):
        text = self.tok.decode([self.ids[p] for p in positions], skip_special_tokens=True)
        self.store.add(text, (positions[0], positions[-1] + 1))

    def flush(self):
        if self.use_memory and self.buffer:
            self._save(self.buffer)
            self.buffer = []

    @torch.no_grad()
    def feed(self, ids, turn=False):
        start = len(self.ids)
        out = self.model(
            input_ids=torch.tensor([ids], device=self.model.device),
            past_key_values=self.past,
            use_cache=True,
        )
        self.past = out.past_key_values
        self.ids += ids
        self.is_turn += [turn] * len(ids)
        self.pos += list(range(start, start + len(ids)))
        return out

    def stream(self, ids, chunk=256):
        for i in range(0, len(ids), chunk):
            piece = ids[i : i + chunk]
            self.make_room(len(piece))
            self.feed(piece)

    # ---- retrieval -------------------------------------------------------
    @torch.no_grad()
    def insert_retrieved(self, query):
        """Look up top-k saved pieces for `query` and splice their cache
        entries in right after the sinks. Returns the retrieved texts."""
        self.flush()
        hits = self.store.search(query, self.top_k)
        if not hits:
            return []
        # keep stream order so the inserted text reads chronologically
        hits = sorted(hits, key=lambda h: self.store.spans[h[0]][0])
        texts = [self.store.texts[i] for i, _ in hits]
        enc = lambda t: self.tok(t, add_special_tokens=False).input_ids  # noqa: E731
        head, sep, tail = enc(RETRIEVED_PREFIX), enc(" ..."), enc(RETRIEVED_SUFFIX)
        # give each piece an equal share of the region so none is cut off whole
        share = (
            self.retrieval_size - len(head) - len(tail) - len(sep) * (len(texts) - 1)
        ) // len(texts)
        ids = list(head)
        for j, t in enumerate(texts):
            ids += (sep if j else []) + enc(t)[:share]
        ids += tail

        r = len(ids)
        if self.insert_at == "end":
            # read in pieces of at most 2,048 tokens so long looked-up text
            # fits in GPU memory (<= 2,048 tokens: one pass, as before)
            for i in range(0, r, self.insert_chunk):
                out = self.model(
                    input_ids=torch.tensor([ids[i : i + self.insert_chunk]], device=self.model.device),
                    past_key_values=self.past,
                    use_cache=True,
                )
                self.past = out.past_key_values
            self.ret_start = len(self.pos)
            self.pos = self.pos + [-1] * r
            self.n_retrieved = r
            return texts

        s = self.kv.start_size
        sinks = [[self.kv.k_slice(k, 0, s), self.kv.v_slice(v, 0, s)] for k, v in self.past]
        out = self.model(
            input_ids=torch.tensor([ids], device=self.model.device),
            past_key_values=sinks,
            use_cache=True,
        )
        new = out.past_key_values
        self.past = [
            [
                torch.cat(
                    [k[:, :, :s], nk[:, :, s : s + r], k[:, :, s:]], dim=self.kv.k_seq_dim
                ),
                torch.cat(
                    [v[:, :, :s], nv[:, :, s : s + r], v[:, :, s:]], dim=self.kv.v_seq_dim
                ),
            ]
            for (k, v), (nk, nv) in zip(self.past, new)
        ]
        self.pos = self.pos[:s] + [-1] * r + self.pos[s:]
        self.ret_start = s
        self.n_retrieved = r
        return texts

    def clear_retrieved(self):
        if self.n_retrieved:
            s, e = self.ret_start, self.ret_start + self.n_retrieved
            self.past = self.kv.evict_range(self.past, s, e)
            self.pos = self.pos[:s] + self.pos[e:]
            self.n_retrieved = 0

    # ---- asking ----------------------------------------------------------
    @torch.no_grad()
    def ask(self, question_ids, query_text, max_gen_len=32):
        """Answer a question at the end of the stream. Returns
        (answer, info) where info records what was in the cache."""
        self.make_room(len(question_ids) + max_gen_len)
        recent_positions = set(p for p in self.pos if p >= 0)
        texts = self.insert_retrieved(query_text) if self.use_memory else []
        out = self.feed(question_ids, turn=True)
        gen = []
        tok = out.logits[:, -1, :].argmax(dim=-1).item()
        self.t_first = time.time()  # .item() above waits for the GPU
        for _ in range(max_gen_len):
            if tok == self.tok.eos_token_id:
                break
            gen.append(tok)
            out = self.feed([tok], turn=True)
            tok = out.logits[:, -1, :].argmax(dim=-1).item()
        info = dict(
            recent_positions=recent_positions,
            retrieved=texts,
            n_retrieved=self.n_retrieved,
            cache_len=self._cache_len(),
            n_saved=len(self.store.texts) if self.use_memory else 0,
        )
        self.clear_retrieved()
        answer = self.tok.decode(gen, skip_special_tokens=True).strip()
        return answer, info
