"""Shared helpers for the handover scripts: the test inputs, the reference answers, and the comparison."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
CONTRACT = json.loads((DATA / "contract.json").read_text(encoding="utf-8"))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_inputs(limit=None):
    inputs = read_jsonl(DATA / "inputs.jsonl")
    refs = {r["id"]: r["colab_output"] for r in read_jsonl(DATA / "reference_answers.jsonl")}
    if limit:
        inputs = inputs[:limit]
    return inputs, refs


def parse(text):
    """(answer dict or None, strictly valid JSON?)"""
    text = (text or "").strip()
    try:
        return json.loads(text), True
    except Exception:
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                return json.loads(text[start:end + 1]), False
            except Exception:
                pass
    return None, False


def usable(answer):
    if not isinstance(answer, dict):
        return False
    for f in ("continuity_score", "day_progress_ratio"):
        v = answer.get(f)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 100:
            return False
    flags = answer.get("flags")
    return (answer.get("confidence") in ("low", "medium", "high") and isinstance(flags, list)
            and len(flags) <= 3 and all(f in CONTRACT["flag_set"] for f in flags))


def flag_f1(p, a):
    p, a = set(p or []), set(a or [])
    if not p and not a:
        return 1.0
    hit = len(p & a)
    return 0.0 if not hit else 2 * hit / (len(p) + len(a))


def compare(outputs, refs, inputs):
    """How close a set of outputs is to the final model's Colab answers."""
    n = len(inputs)
    rows, identical, valid, ok = [], 0, 0, 0
    cont = day = conf = f1 = 0.0
    for x in inputs:
        out = outputs[x["id"]]
        a, strict = parse(out)
        r, _ = parse(refs[x["id"]])
        same = a is not None and a == r
        identical += same
        valid += strict
        ok += usable(a)
        if usable(a) and r:
            cont += abs(a["continuity_score"] - r["continuity_score"]) <= 10
            day += abs(a["day_progress_ratio"] - r["day_progress_ratio"]) <= 10
            conf += a["confidence"] == r["confidence"]
            f1 += flag_f1(a["flags"], r["flags"])
        rows.append({"id": x["id"], "session_id": x["session_id"], "output": out, "colab_output": refs[x["id"]],
                     "identical": same})
    agreement = 100 * (cont + day + conf + f1) / (4 * n)
    return rows, {"n": n, "identical": identical, "identical_pct": round(100 * identical / n, 1),
                  "valid_json_pct": round(100 * valid / n, 1), "usable_pct": round(100 * ok / n, 1),
                  "agreement_pct": round(agreement, 1)}
