"""
Step 6 - build the results table, pick the version to ship, and assemble the handover folder.

    python 06_make_handover.py

Reads work/results/*/summary.json (from steps 3 and 5), fills in the table from the handover instructions,
applies the acceptance rule, and creates work/hcm-llama31-8b-handover/ with the chosen .gguf, SHA256SUMS.txt,
server_predictions.json and HANDOVER.md.

Acceptance rule (from the instructions): ship the SMALLEST version that
  * gives valid, usable JSON on 100% of the 86 test inputs, and
  * scores within noise of full precision: at most 2 fewer answers identical to the Colab answers than the
    f16 GGUF (the f16 file is the model before any quantisation).
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

from kit_common import CONTRACT, DATA, load_inputs

ORDER = ["merged", "f16", "Q8_0", "Q5_K_M", "Q4_K_M"]
WORK = Path("work")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt(v, suffix=""):
    return "—" if v is None else f"{v}{suffix}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-copy", action="store_true", help="do not copy the .gguf into the handover folder")
    args = ap.parse_args()
    summaries = {}
    for label in ORDER:
        p = WORK / "results" / label / "summary.json"
        if p.exists():
            summaries[label] = json.loads(p.read_text(encoding="utf-8"))
    if not any(k in summaries for k in ORDER[1:]):
        raise SystemExit("No GGUF results found - run 05_score_server.py first.")
    inputs, _ = load_inputs()
    n = len(inputs)

    rows = ["| Version | Size | Same answer as notebook | Field agreement with notebook | Valid JSON | Avg / max latency per call | Peak RAM |",
            "|---|---|---:|---:|---:|---|---|",
            f"| Notebook (adapter, reference) | — | {n} / {n} (100%) | 100% | 100% | — | — |"]
    for label in ORDER:
        s = summaries.get(label)
        if not s:
            continue
        name = "Merged, before conversion" if label == "merged" else f"GGUF {label}"
        size = "~16 GB" if label == "merged" else fmt(s.get("size_gb"), " GB")
        lat = f"{s['avg_seconds']} / {s['max_seconds']} s" + (" (transformers, not the server)" if label == "merged" else "")
        rows.append(f"| {name} | {size} | {s['identical']} / {s['n']} ({s['identical_pct']}%) | {s['agreement_pct']}% | "
                    f"{s['valid_json_pct']}% | {lat} | {fmt(s.get('peak_ram_gb'), ' GB')} |")
    table = "\n".join(rows)

    # ---- acceptance rule
    f16 = summaries.get("f16")
    bar = (f16["identical"] - 2) if f16 else (n - 2)
    warnings = []
    if f16 and f16["identical_pct"] < 80:
        warnings.append(f"The f16 GGUF matches the notebook on only {f16['identical_pct']}% - check the template "
                        "(step 4) and the merged model (step 3) before trusting any quantised version.")
    passing = [l for l in reversed(ORDER[1:]) if l in summaries and summaries[l]["valid_json_pct"] == 100
               and summaries[l]["usable_pct"] == 100 and summaries[l]["identical"] >= bar]
    chosen = passing[0] if passing else None
    print(table, "\n")
    for w in warnings:
        print("WARNING:", w)
    if not chosen:
        raise SystemExit("No version passes the acceptance rule. Check step 4 (template) first, then Q8_0, then step 3.")
    s = summaries[chosen]
    print(f"Chosen: {chosen} (smallest passing version; needs >= {bar} identical answers, has {s['identical']})")

    # ---- handover folder
    gguf = WORK / "gguf" / f"hcm-llama31-8b-{chosen}.gguf"
    out = WORK / "hcm-llama31-8b-handover"
    out.mkdir(parents=True, exist_ok=True)
    digest = sha256(gguf)
    (out / "SHA256SUMS.txt").write_text(f"{digest}  {gguf.name}\n", encoding="utf-8")
    if not args.no_copy:
        shutil.copy2(gguf, out / gguf.name)
    shutil.copy2(WORK / "results" / chosen / "server_predictions.json", out / "server_predictions.json")

    run = json.loads((DATA / "final_run_info.json").read_text(encoding="utf-8"))
    hp = run["hyperparameters"]
    commit_file = WORK / "gguf" / "llama_cpp_commit.txt"
    commit = commit_file.read_text().strip() if commit_file.exists() else "unknown"
    example_in = next(x for x in inputs if x["session_id"] is None)["messages"][1]["content"]   # typed-in, no personal data
    example_out = json.loads((WORK / "results" / chosen / "server_predictions.json").read_text(encoding="utf-8"))
    example_out = next(r["output"] for r in example_out if r["session_id"] is None)
    tc_file = WORK / "results" / "template_check.json"
    tc = json.loads(tc_file.read_text(encoding="utf-8")) if tc_file.exists() else None
    template_note = (f"verified identical to fine-tuning on all {tc['total']} test prompts" if tc and tc["passed"] else
                     "**NOT verified yet: run 04_check_template.py and rebuild this file**")
    if not (tc and tc["passed"]):
        print("WARNING: the template check (step 4) has not passed - HANDOVER.md says so.")
    ram = s.get("peak_ram_gb")
    rec = "16" if ram and ram < 12 else "32"

    md = f"""# {CONTRACT['model_version']} handover

## Model
- Base: meta-llama/Llama-3.1-8B-Instruct
- Adapter trained on: zemotify export `ocr_dataset_zemotify148d91d5_2026-09-17.csv` (exp-003 FINAL), {run['dataset_rows']['train']} sessions (27 employees), {hp['num_train_epochs']} epochs, QLoRA (4-bit NF4 base, LoRA r {hp['lora_r']} / alpha {hp['lora_alpha']} / dropout {hp['lora_dropout']}, all 7 projection modules), learning rate {hp['learning_rate']}, fine-tuned {run['date_utc'][:10]} on a {run['gpu']}
- Merged into the base in float16, converted with llama.cpp commit `{commit}`
- Shipped file: `{gguf.name}`  (sha256: `{digest}`)
- Version name to use in HCM: `{CONTRACT['model_version']}`

## Which HCM feature(s) this is for
- `ocr_summary`: for one monitored work session it returns `continuity_score` (0-100), `day_progress_ratio` (0-100),
  up to 3 `flags` from a closed list, and a `confidence` (low / medium / high).
- **Status: the `ocr_summary` feature was retired on 23 September 2026** (code now produces every number). Confirm with the
  product owner which feature this model is meant to serve before integrating it.
- NOT trained for: anything else, including the daily activity digest and the performance profile. Keep those on their
  current provider.

## Prompt contract (backend must send exactly this)
- System message (verbatim):

```
{CONTRACT['system_prompt']}
```

- User message: one JSON object with these {len(CONTRACT['features_in_order'])} keys **in this order**, then `ocr_text_excerpt`:
  `{'`, `'.join(CONTRACT['features_in_order'])}`.
  Numbers as in the session export (whole numbers written without decimals); missing values as `null`.
  `ocr_text_excerpt` = the session's OCR text, first {CONTRACT['ocr_text_max_chars']} characters, with emails, phone numbers,
  links and @mentions replaced by labels (personal names are **not** removed).
  Example (typed-in session, no personal data):

```json
{example_in}
```

- Expected output: one JSON object, for example (this model's answer to the input above):

```json
{example_out.strip()}
```

- Sampling: temperature = {CONTRACT['decoding']['temperature']}, max_tokens = {CONTRACT['decoding']['max_tokens']}
- Server must run with `--jinja --chat-template-file chat_template.jinja` (Llama 3.1 template with the date fixed to
  "26 Jul 2024" as in training; without the file llama-server inserts today's date; {template_note})
- Validate every answer: valid JSON, all four fields, numbers 0-100, flags only from:
  {', '.join(CONTRACT['flag_set'])}. Otherwise show the non-AI value.

## Results
Test inputs: {n} ({sum(x['kind'] == 'sample' for x in inputs)} samples + {sum(x['kind'] == 'realworld' for x in inputs)} real-world
sessions never used in training). Reference = the fine-tuned model's own answers in the training notebook. "Field agreement"
= continuity and day progress within 10, confidence equal, flags F1, averaged.

{table}

Chosen: **{chosen}**: the smallest version with 100% valid output and at most 2 fewer identical answers than full precision.

Accuracy of the model itself (not affected by conversion): estimated by 3-fold cross-validation over employees before the
final fine-tune: **66% overall**, against 57% for a fixed answer and 62% for a simple non-AI model on the same numbers.
The final model was fine-tuned on every labelled session, so it has no separate test set.

## Server requirements measured
- RAM: {fmt(ram, ' GB')} peak for the model (+ ~1 GB context) -> recommend a {rec} GB server
- Latency: avg {s['avg_seconds']} s, max {s['max_seconds']} s per call on {s.get('cpu')} ({s.get('cores')} cores)
- Suitable for: background (Celery) features only. HCM's user-facing AI calls have a 12 s limit.

## Known limitations
- Answers from a small menu: about 6 values per numeric field (continuity mostly 100, 85, 80, 60, 40, 0); it sorts
  sessions into types rather than computing an exact score.
- Often adds `high_idle` when idle time is well below 50% (copied from the training labels, which do the same).
- Weak on short sessions (under 30 minutes) and on mostly idle sessions (over 50% idle).
- The flags `low_app_relevance`, `no_apps_detected` and `low_screen_diversity` have no reliable input signal (this
  tenant's app catalogue was empty in the training data): treat them as guesses.
- Trained on one tenant (zemotify, 27 employees, 28 Aug - 17 Sep 2026); other tenants were never seen.
- Labels came from the retired feature's own outputs, 56% of which contradict their session's numbers.
"""
    (out / "HANDOVER.md").write_text(md, encoding="utf-8")
    print(f"Handover folder ready: {out.resolve()}")
    print("Store it in a PRIVATE location only (company drive, private bucket or private HF repo).")


if __name__ == "__main__":
    main()
