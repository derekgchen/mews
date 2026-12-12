# Mews evaluation results

| Workload and metric | Mews | StreamingLLM | RAG |
| --- | ---: | ---: | ---: |
| Controlled recall, exact match | 167/200 | 79/200 | 121/200 |
| Multi-turn memory, correct | 12/50 | 0/50 | 10/50 |
| Joined-paper Qasper, mean F1 × 100 | 21.8 | 10.1 | 23.6 |
| Persistent dialogue, correct in the StreamingLLM pairing | 111/330 | 1/330 | |
| Persistent dialogue, correct in the RAG pairing | 267/810 | | 154/810 |

Mews improved exact recall by 44 percentage points over StreamingLLM and 23 points over RAG. The multi-turn diagnostic used ten conversations, and overall accuracy was low. On joined-paper Qasper, Mews improved on StreamingLLM by 11.7 F1 points (95% interval +7.6 to +16.4). The Mews–RAG difference was −1.8 F1 points (95% interval −6.0 to +2.2).

On persistent dialogue, the median paired whole-turn latency ratio was 1.75× for RAG over Mews and 0.70× for StreamingLLM over Mews. Mews improved accuracy over RAG by 14.0 percentage points (95% interval +4.2 to +23.2, p = 0.010). For joined-paper Qasper, Mews took about 3.9× as long as RAG per question. The two workloads measure the cost of reusing a stream and of processing a fresh document for each question, respectively.

## Reproduce the tables

Run `./reproduce.sh --summarize` to regenerate the scores, recall breakdown by distance, paired confidence intervals, and latency ratios from the [per-example outputs](results/). The [README](README.md) has instructions for regenerating predictions. The [project poster](poster/poster.pdf) presents the method and results.
