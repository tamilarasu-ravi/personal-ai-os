"""Benchmark load time, latency, speed and memory of a local MLX model."""

import argparse
import json
import time
from pathlib import Path

from mlx_lm import load, stream_generate

# Roughly the size of five retrieved chunks.
CONTEXT = "The office opens at nine and closes at six on weekdays. " * 150
QUESTION = "When does the office close? Answer in one sentence."
RUNS = 3


def main() -> None:
    """Run one warm-up and three timed generations, then save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Hugging Face repository ID")
    model_id: str = parser.parse_args().model

    started = time.perf_counter()
    model, tokenizer = load(model_id)
    load_seconds = time.perf_counter() - started

    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{CONTEXT}\n\n{QUESTION}"}],
        add_generation_prompt=True,
        enable_thinking=False,
    )

    runs = []
    for index in range(RUNS + 1):
        started = time.perf_counter()
        first_token_seconds = None
        text = ""
        for response in stream_generate(model, tokenizer, prompt, max_tokens=256):
            if first_token_seconds is None:
                first_token_seconds = time.perf_counter() - started
            text += response.text
        if index == 0:  # warm-up run is not recorded
            continue
        runs.append(
            {
                "first_token_seconds": first_token_seconds,
                "total_seconds": time.perf_counter() - started,
                "prompt_tokens": response.prompt_tokens,
                "tokens_per_second": response.generation_tps,
                "peak_memory_gb": response.peak_memory,
                "answer": text,
            }
        )

    result = {"model": model_id, "load_seconds": load_seconds, "runs": runs}
    output = Path(__file__).parent / "results" / f"{model_id.split('/')[-1]}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
