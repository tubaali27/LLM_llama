"""
Step 1 - merge the fine-tuned LoRA adapter into the full Llama-3.1-8B-Instruct model (16-bit, on CPU).

    python 01_merge.py --adapter ./final_adapter --out ./work/merged

Needs: >= 32 GB RAM, ~20 GB free disk, a Hugging Face token with access to meta-llama/Llama-3.1-8B-Instruct
(huggingface-cli login). Takes roughly 10-30 minutes on a CPU server, most of it downloading the base model.

The base is loaded in float16, NOT 4-bit, even though the adapter was fine-tuned with QLoRA on a 4-bit base:
merging into a 4-bit model would bake quantisation error into the weights.
"""
import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

EXPECTED_BASE = "meta-llama/Llama-3.1-8B-Instruct"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="folder with adapter_config.json + adapter_model.safetensors")
    ap.add_argument("--out", default="work/merged")
    ap.add_argument("--check-only", action="store_true", help="only check the adapter, do not merge")
    args = ap.parse_args()
    adapter, out = Path(args.adapter), Path(args.out)

    # ---- check the adapter before spending 30 minutes on it
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    base_name = cfg.get("base_model_name_or_path")
    print("adapter_config.json base model:", base_name)
    if base_name != EXPECTED_BASE:
        raise SystemExit(f"Expected {EXPECTED_BASE}. Stop and check which adapter this is.")
    weights = adapter / "adapter_model.safetensors"
    size_gb = weights.stat().st_size / 1e9
    print(f"adapter weights: {size_gb:.3f} GB")
    if size_gb < 0.15:
        raise SystemExit("Adapter file is too small - it is probably truncated. The final adapter is 0.168 GB.")
    print(f"LoRA r={cfg.get('r')} alpha={cfg.get('lora_alpha')} modules={cfg.get('target_modules')}")
    if args.check_only:
        print("Adapter check passed.")
        return

    start = time.time()
    print("Loading the base model in float16 on CPU ...")
    base = AutoModelForCausalLM.from_pretrained(EXPECTED_BASE, torch_dtype=torch.float16,
                                                device_map="cpu", low_cpu_mem_usage=True)
    print("Attaching the adapter and merging ...")
    model = PeftModel.from_pretrained(base, str(adapter))
    model = model.merge_and_unload()
    out.mkdir(parents=True, exist_ok=True)
    print("Saving the merged model to", out)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="5GB")
    AutoTokenizer.from_pretrained(EXPECTED_BASE).save_pretrained(out)   # keeps Llama 3.1's chat template

    info = {"base_model": EXPECTED_BASE, "adapter_path": str(adapter.resolve()),
            "adapter_sha256": sha256(weights), "merged_dtype": "float16",
            "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "minutes": round((time.time() - start) / 60, 1),
            "packages": {p: version(p) for p in ("torch", "transformers", "peft", "accelerate", "safetensors")}}
    (out / "merge_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    total = sum(p.stat().st_size for p in out.glob("*.safetensors")) / 1e9
    print(f"Done in {info['minutes']} min. Merged model: {total:.1f} GB in {out}")


if __name__ == "__main__":
    main()
