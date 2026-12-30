"""Measure Recall@5 on the questions in questions.jsonl."""

import argparse
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path

from common import open_sessions
from sqlalchemy import select

from app.config import RERANKER_MODEL
from app.db import Document, DocumentChunk
from app.rag.rerank import CrossEncoderReranker
from app.rag.scoring import Label, matches, recall
from app.rag.search import search
from app.services.embedding import BgeEmbedder

HERE = Path(__file__).resolve().parent
TARGET = 0.80
QUESTIONS_NEEDED = 30


def main() -> None:
    """Check the labels, run every question and save the diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reranker", default=RERANKER_MODEL, help="model name")
    parser.add_argument("--no-rerank", action="store_true", help="fusion only")
    parser.add_argument(
        "--questions", type=Path, default=HERE / "questions.jsonl", help="JSONL file"
    )
    args = parser.parse_args()
    path = args.questions
    if not path.exists():
        raise SystemExit(f"{path} not found. See questions.example.jsonl.")
    questions = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not questions:
        raise SystemExit(f"{path.name} is empty.")

    sessions = open_sessions()
    with sessions() as session:
        chunks = session.execute(
            select(DocumentChunk.content, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.status == "indexed")
        ).all()

    # A label that no chunk contains would look like a search failure.
    missing = [
        f"line {number}: passage not found in {item['file']}"
        for number, question in enumerate(questions, start=1)
        for item in question["relevant"]
        if not any(matches(Label(**item), *chunk) for chunk in chunks)
    ]
    if missing:
        raise SystemExit("Fix these labels first:\n" + "\n".join(missing))

    embedder = BgeEmbedder()
    embedder.embed_query("warm up")
    reranker = None if args.no_rerank else CrossEncoderReranker(args.reranker)
    if reranker:
        reranker.score("warm up", ["warm up"])
    report = []
    for question in questions:
        labels = [Label(**item) for item in question["relevant"]]
        started = time.perf_counter()
        results = search(
            sessions, embedder, question["question"], reranker=reranker
        )
        latency_ms = (time.perf_counter() - started) * 1000
        report.append(
            {
                "question": question["question"],
                "recall": recall(labels, results),
                "latency_ms": latency_ms,
                "results": [
                    {
                        "position": position,
                        "chunk_ids": [s.chunk_id for s in result.sources],
                        **{
                            key: value
                            for key, value in asdict(result).items()
                            if key not in {"content", "sources"}
                        },
                    }
                    for position, result in enumerate(results, start=1)
                ],
            }
        )

    score = statistics.mean(item["recall"] for item in report)
    # Other question sets get their own file, so the main result is kept.
    suffix = "" if path.stem == "questions" else f"-{path.stem}"
    output = HERE / "results" / f"retrieval{suffix}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(
        json.dumps(
            {
                "recall_at_5": score,
                "reranker": None if args.no_rerank else args.reranker,
                "questions": report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    for number, item in enumerate(report, start=1):
        if item["recall"] < 1:
            print(f"Missed (line {number}): recall {item['recall']:.2f}")
    median = statistics.median(item["latency_ms"] for item in report)
    print(f"Reranker: {'none' if args.no_rerank else args.reranker}")
    print(f"Questions: {len(report)}  Median latency: {median:.0f} ms")
    print(f"Recall@5: {score:.1%} (target {TARGET:.0%})")
    if path.stem == "questions" and len(report) < QUESTIONS_NEEDED:
        print(f"Not final: {QUESTIONS_NEEDED} questions are needed.")


if __name__ == "__main__":
    main()
