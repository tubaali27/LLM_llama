"""
Step 3 (recommended) - check the MERGED model before any conversion.

Runs the merged 16-bit model with transformers on the CPU and compares its answers with the final model's
Colab answers. If this already differs a lot, the problem is in the merge, not in the GGUF conversion.

    python 03_merged_check.py --merged work/merged              (the 11 samples; CPU: roughly 1-3 min each)
    python 03_merged_check.py --merged work/merged --limit 30

Note: Colab ran the adapter on a 4-bit base; the merged model is 16-bit, so a few answers may differ even when the
merge is perfect. What matters is that the answers are valid and mostly the same.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kit_common import CONTRACT, compare, load_inputs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default="work/merged")
    ap.add_argument("--limit", type=int, default=11)
    ap.add_argument("--out", default="work/results/merged")
    args = ap.parse_args()
    inputs, refs = load_inputs(args.limit)

    tok = AutoTokenizer.from_pretrained(args.merged)
    # bfloat16 is better supported than float16 for CPU inference
    model = AutoModelForCausalLM.from_pretrained(args.merged, torch_dtype=torch.bfloat16, device_map="cpu")
    model.eval()
    outputs, seconds = {}, []
    for k, x in enumerate(inputs, 1):
        prompt = tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False)
        t0 = time.time()
        with torch.no_grad():
            out = model.generate(**enc, do_sample=False, num_beams=1, max_new_tokens=CONTRACT["decoding"]["max_tokens"],
                                 pad_token_id=tok.eos_token_id)
        seconds.append(time.time() - t0)
        outputs[x["id"]] = tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"{k:>3}/{len(inputs)} {x['id']} {seconds[-1]:.0f}s  {outputs[x['id']]}")

    rows, summary = compare(outputs, refs, inputs)
    summary.update({"version": "merged (transformers, bf16, CPU)", "avg_seconds": round(sum(seconds) / len(seconds), 1),
                    "max_seconds": round(max(seconds), 1)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "predictions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
