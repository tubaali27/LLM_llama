"""
Step 5 - score one GGUF version running in llama-server, the way production will call it.

Start the server with the version to test (one at a time), then run this with the matching label:
    llama.cpp/build/bin/llama-server -m work/gguf/hcm-llama31-8b-Q5_K_M.gguf --jinja --host 127.0.0.1 --port 8080 -c 4096 -t <cores>
    python 05_score_server.py --label Q5_K_M --gguf work/gguf/hcm-llama31-8b-Q5_K_M.gguf --pid $(pgrep -f llama-server)

Sends the 86 test inputs (temperature 0, max_tokens 160 - the notebook's decoding), measures latency and the
server's peak RAM, and compares every answer with the final model's Colab answer using the notebook's checks.
Writes work/results/<label>/server_predictions.json and summary.json. Run it for f16, Q8_0, Q5_K_M and Q4_K_M.
"""
import argparse
import json
import os
import platform
import time
from pathlib import Path

import requests

from kit_common import CONTRACT, compare, load_inputs


def peak_ram_gb(pid):
    """Peak resident memory of the server process (Linux: VmHWM)."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return round(int(line.split()[1]) / 1e6, 2)
    except Exception:
        return None
    return None


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="f16, Q8_0, Q5_K_M or Q4_K_M")
    ap.add_argument("--gguf", help="path of the .gguf being served (for its size)")
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--pid", type=int, help="llama-server process id, to measure peak RAM")
    ap.add_argument("--limit", type=int, help="only the first N inputs (quick trial)")
    args = ap.parse_args()
    inputs, refs = load_inputs(args.limit)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}

    outputs, latencies = {}, []
    for k, x in enumerate(inputs, 1):
        t0 = time.time()
        r = requests.post(f"{args.url}/v1/chat/completions", headers=headers, timeout=600, json={
            "messages": x["messages"], "temperature": CONTRACT["decoding"]["temperature"],
            "max_tokens": CONTRACT["decoding"]["max_tokens"]}).json()
        latencies.append(time.time() - t0)
        outputs[x["id"]] = r["choices"][0]["message"]["content"]
        print(f"{k:>3}/{len(inputs)} {x['id']:<10} {latencies[-1]:6.1f}s  {outputs[x['id']][:110]}")

    rows, summary = compare(outputs, refs, inputs)
    summary.update({
        "version": args.label,
        "size_gb": round(os.path.getsize(args.gguf) / 1e9, 2) if args.gguf else None,
        "avg_seconds": round(sum(latencies) / len(latencies), 1), "max_seconds": round(max(latencies), 1),
        "peak_ram_gb": peak_ram_gb(args.pid) if args.pid else None,
        "cpu": cpu_name(), "cores": os.cpu_count(),
    })
    out = Path("work/results") / args.label
    out.mkdir(parents=True, exist_ok=True)
    (out / "server_predictions.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
