"""Han Lab's streaming demo, with Vicuna v1.1-style prompts.

Differences from examples/run_streaming_llama.py:
- starts the conversation with Vicuna's standard system line;
- formats each turn as "USER: <q> ASSISTANT:" (no trailing space, which the
  LLaMA tokenizer turns into a stray token that derails the model);
- adds the beginning-of-sequence token only on the first turn.
"""
import warnings

warnings.filterwarnings("ignore")

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from run_streaming_llama import greedy_generate  # noqa: E402
from streaming_llm.utils import load, load_jsonl  # noqa: E402
from streaming_llm.enable_streaming_llm import enable_streaming_llm  # noqa: E402

SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


@torch.no_grad()
def streaming_inference(model, tokenizer, prompts, kv_cache, max_gen_len):
    past_key_values = None
    for idx, prompt in enumerate(prompts):
        text = (SYSTEM + " " if idx == 0 else " ") + "USER: " + prompt + " ASSISTANT:"
        print("\nUSER: " + prompt + "\n\nASSISTANT: ", end="")
        input_ids = tokenizer(
            text, return_tensors="pt", add_special_tokens=(idx == 0)
        ).input_ids.to(model.device)
        if kv_cache is not None:
            past_key_values = kv_cache.evict_for_space(
                past_key_values, input_ids.shape[1] + max_gen_len
            )
        past_key_values = greedy_generate(
            model, tokenizer, input_ids, past_key_values, max_gen_len=max_gen_len
        )


def main(args):
    model, tokenizer = load(args.model_name_or_path)
    path = os.path.join(args.data_root, "mt_bench.jsonl")
    prompts = [t for s in load_jsonl(path) for t in s["turns"]]
    kv_cache = None
    if args.enable_streaming:
        kv_cache = enable_streaming_llm(
            model, start_size=args.start_size, recent_size=args.recent_size
        )
    streaming_inference(model, tokenizer, prompts, kv_cache, args.max_gen_len)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    p.add_argument("--data_root", default="my_data")
    p.add_argument("--enable_streaming", action="store_true")
    p.add_argument("--start_size", type=int, default=4)
    p.add_argument("--recent_size", type=int, default=2000)
    p.add_argument("--max_gen_len", type=int, default=512)
    main(p.parse_args())
