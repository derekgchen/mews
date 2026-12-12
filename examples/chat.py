"""Interactive Vicuna chat using StreamingLLM's bounded KV cache."""
import argparse

import torch
from transformers import TextStreamer

from streaming_llm.enable_streaming_llm import enable_streaming_llm
from streaming_llm.utils import load

SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions. "
    "Respond in English unless the user requests another language. "
)


@torch.inference_mode()
def reply(model, tokenizer, cache, past, message, max_new_tokens):
    prefix = SYSTEM if past is None else ""
    prompt = prefix + "USER: " + message + " ASSISTANT:"
    tokens = tokenizer(prompt, return_tensors="pt", add_special_tokens=past is None)
    input_ids = tokens.input_ids.to(model.device)
    needed = input_ids.shape[1] + max_new_tokens
    if needed > cache.recent_size:
        raise ValueError("Message is too long for this cache. Shorten it or use /reset.")
    past = cache.evict_for_space(past, needed)
    streamer = TextStreamer(tokenizer, skip_prompt=False, skip_special_tokens=True)
    for _ in range(max_new_tokens):
        outputs = model(input_ids=input_ids, past_key_values=past, use_cache=True)
        past = outputs.past_key_values
        input_ids = outputs.logits[:, -1, :].argmax(dim=-1).unsqueeze(1)
        streamer.put(input_ids.cpu())
        if input_ids.item() == tokenizer.eos_token_id:
            break
    # Include the last generated token (including EOS) in the next turn's history.
    past = model(input_ids=input_ids, past_key_values=past, use_cache=True).past_key_values
    streamer.end()
    return past


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name_or_path", default="lmsys/vicuna-13b-v1.3")
    parser.add_argument("--start_size", type=int, default=4)
    parser.add_argument("--recent_size", type=int, default=2000)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()
    if not 0 < args.max_new_tokens < args.recent_size or args.start_size < 1:
        parser.error("Require 0 < max_new_tokens < recent_size and start_size >= 1")
    print("Loading model from disk; this may take a few minutes on the shared filesystem.", flush=True)
    model, tokenizer = load(args.model_name_or_path)
    cache = enable_streaming_llm(model, args.start_size, args.recent_size)
    past = None
    print("Ready. Type /exit to quit or /reset to clear the conversation.")
    while True:
        try:
            message = input("\nYou: ").strip()
            if message.lower() in ("/exit", "/quit"):
                break
            if message.lower() == "/reset":
                past = None
                print("Conversation cleared.")
                continue
            if not message:
                continue
            print("Assistant: ", end="", flush=True)
            try:
                past = reply(model, tokenizer, cache, past, message, args.max_new_tokens)
            except ValueError as error:
                print(error)
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break


if __name__ == "__main__":
    main()
