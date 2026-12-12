#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

usage() {
    echo "Usage: ./reproduce.sh [--smoke | --summarize | --help]"
    echo "Run the full suite, run a small GPU smoke test, or summarize the checked-in results."
}

python_bin=${PYTHON:-python3}
mode=${1:---full}
if (( $# > 1 )); then usage >&2; exit 2; fi
case "$mode" in
    --help) usage; exit 0 ;;
    --summarize) exec "$python_bin" examples/summarize_results.py results ;;
    --full|--smoke) ;;
    *) usage >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
if ! "$python_bin" -c 'import torch, transformers, accelerate, sentencepiece, streaming_llm; assert torch.cuda.is_available(), "CUDA device unavailable"'; then
    echo "See README.md for the Python environment and CUDA requirements." >&2
    exit 1
fi

output=$(mktemp -d "$PWD/reproduction.${mode#--}.XXXXXX")
echo "Writing results to $output"
data=data/qasper_orig
joined=$data/qasper_test_long_joined28k.jsonl
prepared=$joined
if [[ ! -f "$joined" ]]; then
    work_data="$output/qasper"
    mkdir -p -- "$work_data"
    archive=qasper-test-and-evaluator-v0.3.tgz
    if [[ -f "$data/$archive" ]]; then
        cp -- "$data/$archive" "$work_data/$archive"
    fi
    "$python_bin" examples/prepare_qasper.py --directory "$work_data"
    prepared="$work_data/joined.jsonl"
    "$python_bin" examples/build_qasper_joined.py --questions "$work_data/qasper_test_long.jsonl" \
        --pool "$work_data/qasper_test_all.jsonl" --out "$prepared"
fi
"$python_bin" - "$prepared" <<'PY'
import hashlib
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = "233afd9c3d0797286b64508b1bb867095435bc7dc58dd3f5b635508cee2bca67"
if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    raise SystemExit(f"{path} differs from the benchmark input used for the reported results.")
PY
if [[ "$prepared" != "$joined" ]]; then
    mkdir -p -- "$data"
    mv -- "$prepared" "$joined"
    rm -- "$work_data/$archive" "$work_data/qasper_test_all.jsonl" "$work_data/qasper_test_long.jsonl"
    rmdir -- "$work_data"
fi

common=(--model_name_or_path lmsys/vicuna-7b-v1.5-16k --start_size 4
        --recent_size 16000 --mem_chunk 256 --chunk 256 --prefill_chunk 512)
retrieval=(--retrieval_size 4096 --top_k 16 --insert_at end)
distances=(1000 4000 8000 12000 14000 16000 20000 24000 30000 40000)
recall_per_distance=20
conversations=10
plain_pairs=11
rag_pairs=27
turns=30
qasper_limit=()
if [[ "$mode" == --smoke ]]; then
    distances=(20000)
    recall_per_distance=1
    conversations=1
    plain_pairs=1
    rag_pairs=1
    turns=1
    qasper_limit=(--limit 1)
fi

for method in mews streaming rag; do
    "$python_bin" examples/eval_recall.py "${common[@]}" "${retrieval[@]}" \
        --method "$method" --max_gen_len 32 --seed 1 --n_distractors 6 --lead_tokens 300 \
        --n_per_distance "$recall_per_distance" --distances "${distances[@]}" \
        --out "$output/recall_final16k_${method}_full200.jsonl"
    "$python_bin" examples/eval_multiturn.py "${common[@]}" "${retrieval[@]}" \
        --method "$method" --n "$conversations" --seed 0 --no_save_turns --max_gen_len 64 \
        --n_tokens 30000 --early_tokens 18000 --late_tokens 1600 --n_early 6 \
        --out "$output/final16k_multiturn_${method}_seed0_n10.jsonl"
    "$python_bin" examples/eval_qasper.py "${common[@]}" "${retrieval[@]}" \
        --method "$method" --data "$joined" --max_gen_len 128 "${qasper_limit[@]}" \
        --out "$output/final16k_qasper_${method}_joined196.jsonl"
done

paired=(--seed 1 --n_start 48 --start_tokens 24000 --turns "$turns")
for ((conv=0; conv<plain_pairs; conv++)); do
    "$python_bin" examples/eval_cost_paired.py "${common[@]}" "${paired[@]}" \
        --n "$plain_pairs" --conv "$conv" --systems streaming mews_best_r4096 \
        --out "$output/v16k_costpair_plain_conv$conv.jsonl"
done
for ((conv=0; conv<rag_pairs; conv++)); do
    "$python_bin" examples/eval_cost_paired.py "${common[@]}" "${paired[@]}" \
        --n "$rag_pairs" --conv "$conv" --systems mews_best_r4096 rag \
        --out "$output/v16k_costpair_r4096_conv$conv.jsonl"
done

summary_options=()
if [[ "$mode" == --smoke ]]; then summary_options=(--smoke); fi
"$python_bin" examples/summarize_results.py "$output" "${summary_options[@]}" | tee "$output/summary.txt"
