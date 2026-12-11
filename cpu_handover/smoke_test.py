"""
Check the installed service the way HCM will call it.

    sudo .venv/bin/python smoke_test.py                              # service on 127.0.0.1:8080
    sudo .venv/bin/python smoke_test.py --url http://10.0.0.2:8080

sudo is only needed to read the API key file (/etc/hcm-llm/api_keys). Checks:
  1. /health answers
  2. a request WITHOUT the key and one with a WRONG key are refused (401)
  3. a real request with the key returns a valid, usable answer, and how long it took
"""
import argparse
import json
import time

import requests

from kit_common import CONTRACT, load_inputs, parse, usable


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--key-file", default="/etc/hcm-llm/api_keys")
    args = ap.parse_args()
    key = open(args.key_file, encoding="utf-8").read().split()[0]
    inputs, refs = load_inputs()
    example = next(x for x in inputs if x["session_id"] is None)   # typed-in sample, no personal data
    body = {"model": CONTRACT["model_version"], "messages": example["messages"],
            "temperature": CONTRACT["decoding"]["temperature"], "max_tokens": CONTRACT["decoding"]["max_tokens"]}
    url = args.url.rstrip("/")
    results = []

    r = requests.get(f"{url}/health", timeout=10)
    results.append(("health answers", r.status_code == 200, f"HTTP {r.status_code}"))
    r = requests.post(f"{url}/v1/chat/completions", json=body, timeout=30)
    results.append(("no key -> refused", r.status_code == 401, f"HTTP {r.status_code}"))
    r = requests.post(f"{url}/v1/chat/completions", json=body, headers={"Authorization": "Bearer wrong-key"}, timeout=30)
    results.append(("wrong key -> refused", r.status_code == 401, f"HTTP {r.status_code}"))

    t0 = time.time()
    r = requests.post(f"{url}/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=600)
    seconds = time.time() - t0
    text = r.json()["choices"][0]["message"]["content"] if r.status_code == 200 else r.text[:200]
    answer, strict = parse(text)
    results.append(("real request answered", r.status_code == 200, f"HTTP {r.status_code}, {seconds:.1f} s"))
    results.append(("answer is valid JSON", strict, text.strip()[:120]))
    results.append(("answer is usable (fields, ranges, flags)", usable(answer), ""))
    results.append(("same as the training notebook's answer", answer == parse(refs[example["id"]])[0],
                    f"notebook: {refs[example['id']].strip()}"))

    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<42} {detail}")
    critical = results[:6]
    print("\nService is ready for HCM." if all(ok for _, ok, _ in critical) else "\nSomething failed - see above.")


if __name__ == "__main__":
    main()
