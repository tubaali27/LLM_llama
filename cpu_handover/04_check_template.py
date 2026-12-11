"""
Step 4 - confirm llama-server formats the prompt EXACTLY like fine-tuning did.

Start the server first (in another terminal), with --jinja:
    llama.cpp/build/bin/llama-server -m work/gguf/hcm-llama31-8b-f16.gguf --jinja --chat-template-file data/chat_template.jinja -np 1 --host 127.0.0.1 --port 8080 -c 4096 -t <cores>

Then:
    python 04_check_template.py --merged work/merged

For every one of the 86 test inputs it compares tokenizer.apply_chat_template (what fine-tuning used) with the
server's /apply-template. Llama 3.1's template adds a date header ("Cutting Knowledge Date: December 2023 /
Today Date: 26 Jul 2024") to the system message, so any template mismatch changes what the model sees.
"""
import argparse
import json
import sys
from pathlib import Path

import requests
from transformers import AutoTokenizer

from kit_common import load_inputs

BOS = "<|begin_of_text|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="work/merged")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(args.merged)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    inputs, _ = load_inputs()

    identical, shown = 0, 0
    for x in inputs:
        training = tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True)
        server = requests.post(f"{args.url}/apply-template", json={"messages": x["messages"]}, headers=headers,
                               timeout=60).json()["prompt"]
        # the server may leave out the leading BOS text (it adds the BOS token itself) - that is not a difference
        same = training == server or training.removeprefix(BOS) == server.removeprefix(BOS)
        identical += same
        if not same and shown < 3:
            shown += 1
            a, b = training.removeprefix(BOS), server.removeprefix(BOS)
            i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
            print(f"First difference ({x['id']}) at character {i}:")
            print("  training:", repr(a[max(0, i - 80):i + 80]))
            print("  server:  ", repr(b[max(0, i - 80):i + 80]))
    print(f"\n{identical} / {len(inputs)} prompts IDENTICAL")
    Path("work/results").mkdir(parents=True, exist_ok=True)
    Path("work/results/template_check.json").write_text(json.dumps(
        {"identical": identical, "total": len(inputs), "passed": identical == len(inputs)}, indent=2), encoding="utf-8")
    if identical != len(inputs):
        print("DIFFERENT - fix before continuing (is the server running with --jinja?)")
        sys.exit(1)
    print("IDENTICAL - the server sees exactly what the model saw during fine-tuning.")


if __name__ == "__main__":
    main()
