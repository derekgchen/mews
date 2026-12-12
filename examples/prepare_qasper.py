"""Prepare the Qasper v0.3 test split used by the Mews evaluation."""

import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.request import urlopen

from transformers import AutoTokenizer


ARCHIVE = "qasper-test-and-evaluator-v0.3.tgz"
URL = f"https://qasper-dataset.s3.us-west-2.amazonaws.com/{ARCHIVE}"
SHA256 = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"


def answer_text(answer):
    if answer["unanswerable"]:
        return "unanswerable"
    if answer["yes_no"] is not None:
        return "Yes" if answer["yes_no"] else "No"
    if answer["extractive_spans"]:
        return ", ".join(answer["extractive_spans"])
    return answer["free_form_answer"]


def prepare(directory, model):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / ARCHIVE
    if archive.exists():
        data = archive.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError(f"Unexpected Qasper archive checksum. Check {archive}.")
    if not archive.exists():
        archive.write_bytes(data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as bundle:
        with bundle.extractfile("qasper-test-v0.3.json") as source:
            papers = json.load(source)

    tokenizer = AutoTokenizer.from_pretrained(model)
    with (directory / "qasper_test_all.jsonl").open("w", encoding="utf-8") as pool, (
        directory / "qasper_test_long.jsonl"
    ).open("w", encoding="utf-8") as questions:
        for paper_id, paper in papers.items():
            paragraphs = [paper["title"], paper["abstract"]]
            for section in paper["full_text"]:
                paragraphs.extend([section["section_name"], *section["paragraphs"]])
            context = "\n\n".join(p for p in paragraphs if p and p.strip())
            length = len(tokenizer(context).input_ids)
            for qa in paper["qas"]:
                row = {
                    "input": qa["question"].strip(),
                    "context": context,
                    "answers": [answer_text(a["answer"]) for a in qa["answers"]],
                    "length": length,
                    "dataset": "qasper_test",
                    "language": "en",
                    "all_classes": None,
                    "_id": f"{paper_id}:{qa['question_id']}",
                    "paper": paper_id,
                }
                line = json.dumps(row) + "\n"
                pool.write(line)
                if length >= 7800:
                    questions.write(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--model", default="lmsys/vicuna-7b-v1.5-16k")
    args = parser.parse_args()
    prepare(args.directory, args.model)
