# Mews

Mews adds retrieval to [StreamingLLM](https://github.com/mit-han-lab/streaming-llm). As text leaves the model's key-value (KV) cache, Mews indexes it in an external memory. At question time it retrieves relevant text and temporarily inserts it before the question. This gives the model access to older context within a fixed active KV-cache budget.

[Project poster](poster/poster.pdf) · [Reported results](RESULTS.md) · [Per-example outputs](results/)

## Reproduce the experiment results

### Setup

The reported runs used Linux, Python 3.8, PyTorch 2.1.2 with CUDA 12.1, and NVIDIA RTX A6000 GPUs (48 GB). The reproduction script runs sequentially on one visible GPU. Allow roughly 16 GPU-hours based on the recorded runs, plus setup and downloads. Timing depends on the GPU and its load. The first run needs internet access for the model weights, tokenizer, embedding model, and Qasper data. Allow at least 20 GB of free disk space for the environment and downloads.

```bash
git clone https://github.com/derekgchen/mews-submission.git
cd mews-submission
python3.8 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install -e .
```

### Run

```bash
CUDA_VISIBLE_DEVICES=0 ./reproduce.sh
```

The script builds the 196-example joined-paper Qasper benchmark from the public Qasper v0.3 test archive, runs all four workloads, and writes per-example JSONL files and `summary.txt` to a new `reproduction.full.*` directory. The summary checks that all expected examples are present and reports aggregate scores, paired comparisons, and latency ratios.

Use `CUDA_VISIBLE_DEVICES=0 ./reproduce.sh --smoke` for a GPU check with a small subset of every workload. Set `PYTHON` to an alternate interpreter if needed.

### Check the reported numbers without a GPU

```bash
./reproduce.sh --summarize
```

This command uses the checked-in predictions and only needs Python 3.8 or later. It reports the same metrics as a full rerun.

## What the suite measures

- **Controlled recall** uses 200 seeded examples at distances of 1K to 40K tokens with six distractors.
- **Multi-turn memory** uses ten seeded conversations with five questions each about early and late facts.
- **Joined-paper Qasper** uses 196 held-out test questions from papers with at least 7,800 tokens. Each target paper is combined with distractor papers to make a semi-synthetic context of at least 28K tokens.
- **Persistent dialogue** pairs Mews with RAG on 27 conversations and with StreamingLLM on 11 conversations. Each pair answers the same 30 questions on the same GPU.

The suite uses greedy decoding with [Vicuna-7B-v1.5-16K](https://huggingface.co/lmsys/vicuna-7b-v1.5-16k) and a 16,004-token active budget. Mews reserves up to 4,096 tokens for retrieval, keeps four sink tokens, and uses [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to embed 256-token text chunks. StreamingLLM retains sink and recent tokens. The RAG baseline rebuilds its prompt from retrieved and recent text for each question.

The live Weather and Gmail-to-Calendar demonstrations shown on the poster used external API credentials and are not included in this reproducible benchmark repository.

## Code and credits

- [Mews implementation](streaming_llm/mews.py) contains the external memory and streaming session.
- [Experiment drivers](examples/) implement the workloads, Qasper preparation, and result analysis.
- [MIT License](LICENSE) covers the repository code, which builds on [StreamingLLM by Xiao et al.](https://arxiv.org/abs/2309.17453). The paper QA benchmark is derived from [Qasper by Dasigi et al.](https://aclanthology.org/2021.naacl-main.365/), distributed under CC BY 4.0. The downloaded models have their own terms.
