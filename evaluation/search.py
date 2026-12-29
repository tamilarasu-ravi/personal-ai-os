"""Try a search from the terminal."""

import argparse

from common import open_sessions

from app.rag.rerank import CrossEncoderReranker
from app.rag.search import search
from app.services.embedding import BgeEmbedder


def main() -> None:
    """Print the best passages for a question."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    question: str = parser.parse_args().question

    results = search(
        open_sessions(), BgeEmbedder(), question, reranker=CrossEncoderReranker()
    )
    if not results:
        print("No results.")
    for position, result in enumerate(results, start=1):
        files = ", ".join(
            f"{s.filename} (page {s.page_number})" if s.page_number else s.filename
            for s in result.sources
        )
        similarity = result.vector_similarity
        print(
            f"\n{position}. {files}\n"
            f"   rrf={result.rrf_score:.4f} "
            f"similarity={'-' if similarity is None else f'{similarity:.3f}'} "
            f"text_rank={result.text_rank or '-'} "
            f"rerank={result.rerank_score:.3f}\n"
            f"   {' '.join(result.content.split())[:200]}"
        )


if __name__ == "__main__":
    main()
