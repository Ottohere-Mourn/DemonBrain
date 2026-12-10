#!/usr/bin/env python3
"""Evaluate v1.7.1 predictions against the repository's official truth sidecar.

G is stage-1-only offline by default. A multimodal judge is opt-in with
``--g-judge-model`` and a user-supplied compatible profile.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_jsonl(path: str | Path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def truth_map(path: str | Path) -> dict[str, dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        return {x["item_id"]: x for x in map(json.loads, f)}


def strip_reasoning(text: Any) -> str:
    """Remove chain-of-thought wrappers, invisible Cf chars, and fences."""
    value = "".join(ch for ch in str(text or "") if unicodedata.category(ch) != "Cf")
    value = re.sub(r"<think>.*?</think>", "", value, flags=re.I | re.S).strip()
    fence = chr(96) * 3
    if value.startswith(fence):
        lines = value.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == fence:
            value = "\n".join(lines[1:-1]).strip()
    return value


def _content_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, dict):
                # Text segments only; image payloads are inputs, not answers.
                for key in ("text", "content"):
                    if isinstance(item.get(key), str):
                        parts.append(item[key])
                        break
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def extract_prediction_text(row: dict) -> str:
    """Accept this runner, common router schemas, and OpenAI chat responses."""
    for key in ("visible_answer", "raw_response", "content", "response", "prediction", "output", "answer"):
        if row.get(key) is not None:
            value = row[key]
            if isinstance(value, dict):
                value = value.get("content", value.get("text", value))
            text = _content_text(value)
            if text:
                return strip_reasoning(text)
    choices = row.get("choices")
    if isinstance(choices, list) and choices:
        message = choices[0].get("message", {}) if isinstance(choices[0], dict) else {}
        text = _content_text(message.get("content", ""))
        if text:
            return strip_reasoning(text)
    return ""


def resolve_truth(directory: str | Path = ROOT / "private_truth", explicit: str | Path | None = None) -> Path:
    if explicit:
        path = Path(explicit)
    else:
        d = Path(directory)
        candidates = (
            d / "v1.7.1" / "main_truth_v1_7_1.jsonl.gz",
            d / "main_truth_v1_7_1.jsonl.gz",
            d / "truth.jsonl",
            d / "truth.jsonl.gz",
        )
        path = next((p for p in candidates if p.is_file()), None)
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(f"Official truth not found. Expected {Path(directory) / 'v1.7.1' / 'main_truth_v1_7_1.jsonl.gz'} or pass --truth/--truth-dir.")
    return Path(path)


def extract_inputs(row: dict) -> list[dict]:
    from eval.geometry_core.protocol import validate

    out = []
    for message in row.get("request", {}).get("messages", []):
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        parts = content if isinstance(content, list) else [{"text": content}]
        for part in parts:
            text = part.get("text", "") if isinstance(part, dict) else ""
            marks = list(re.finditer(r"(?:^|\n)Input(?: state)?\s+(\d+)\s+\((M1|V1|A1)\):\s*\n", text))
            for i, match in enumerate(marks):
                end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
                obj = json.loads(text[match.end():end].strip())
                out.append({"primitive": match.group(2), "data": validate(obj, match.group(2), role="input", composite=True)})
    return out


def static_reference(target: dict, base: dict, mode: str):
    from eval.geometry_core.pillar_e import unit_counter
    from eval.geometry_core.surface import count, region_mask, subset

    if mode == "M1":
        value = subset(target, mode, region_mask(target, base, mode))
        return value if count(value, mode) else None
    common = unit_counter(base, mode) & unit_counter(target, mode)
    if not common:
        return None
    rows = list(common.elements())
    return {"rows": [list(x) for x in rows]} if mode == "A1" else {"resolution": target["resolution"], "occupied": [list(x) for x in rows]}


def load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for --profiles; install requirements.txt") from exc
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def call_g_judge(model_alias: str, profiles_path: Path | None, rubric: str, image_path: Path, item_id: str) -> dict:
    """Optional OpenAI-compatible image judge; never called unless requested."""
    import requests

    profile = {}
    if profiles_path:
        profile = load_yaml(profiles_path).get("models", {}).get(model_alias, {})
    base = os.getenv(profile.get("base_url_env", ""), "") if profile.get("base_url_env") else ""
    base = base or os.getenv("OPENAI_BASE_URL", "") or profile.get("base_url", "")
    key = os.getenv(profile.get("api_key_env", ""), "") if profile.get("api_key_env") else ""
    key = key or os.getenv("OPENAI_API_KEY", "")
    model = (os.getenv(profile.get("model_id_env", ""), "") if profile.get("model_id_env") else "") or profile.get("model_id") or model_alias
    if not base or not key:
        raise RuntimeError("G judge requested but credentials are absent; configure --profiles or OPENAI_BASE_URL/OPENAI_API_KEY")
    protocol_path = ROOT / "private_truth" / "v1.7.1" / "g_judge_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    body = {
        "model": model, "temperature": 0, "max_tokens": 512,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": protocol.get("judge_system_prompt", "Score the five rubric criteria and return JSON only.")},
            {"role": "user", "content": [
                {"type": "text", "text": rubric},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image_data}},
            ]},
        ],
    }
    response = requests.post(base.rstrip("/") + "/chat/completions", headers={"Authorization": "Bearer " + key}, json=body, timeout=(30, 300))
    response.raise_for_status()
    data = response.json()
    parsed = json.loads(data["choices"][0]["message"]["content"])
    scores = [int(parsed[f"c{i}"]) for i in range(1, 6)]
    if any(score not in (0, 1, 2) for score in scores):
        raise ValueError("G judge scores must each be integers from 0 to 2")
    total = sum(scores)
    if "total" in parsed and int(parsed["total"]) != total:
        raise ValueError("G judge total disagrees with c1..c5")
    return {"item_id": item_id, "judge_model": model, "criterion_scores": scores, "rubric_total_0_10": total,
            "score": total * 10.0, "judge_reason": parsed.get("brief_reason", ""), "usage": data.get("usage"), "api_calls": 1}


def score_one(row: dict, manifest: dict, truth: dict, answer: str, result_dir: Path,
              rubric_map: dict[str, dict] | None = None, g_judge_model: str | None = None,
              profiles: Path | None = None) -> dict:
    t = truth[row["item_id"]]
    entry = manifest.get(row["item_id"], {})
    sub = entry.get("subclass", t.get("subclass", "?"))
    pillar = entry.get("pillar", t.get("pillar", sub[:1]))
    mode = t.get("mode", entry.get("mode", entry.get("primitive", "?")))
    raw = strip_reasoning(answer)
    if pillar == "U":
        from eval.scorers.pillar_u import score
        return {"item_id": row["item_id"], "pillar": pillar, "subclass": sub, "mode": mode, **score(raw, t.get("answer", ""))}
    if pillar == "G":
        from eval.scorers.pillar_g import adapt_generation_output
        from eval.scorers.g_renderer import preflight, render_four_view
        result_dir.mkdir(parents=True, exist_ok=True)
        image_path = result_dir / "g_four_view.png"
        try:
            obj = adapt_generation_output(raw, mode)
            pf = preflight(obj, mode)
            render_four_view(obj, mode, image_path)
            result = {"item_id": row["item_id"], "pillar": "G", "subclass": sub, "mode": mode,
                      "parse_valid": True, "stage1_valid": True, "stage1": pf.__dict__,
                      "rendered_four_view": str(image_path), "score": None, "note": "Stage-1 only; no visual Judge was requested."}
            if g_judge_model:
                rubric = (rubric_map or {}).get(row["item_id"], {}).get("rubric")
                if not rubric:
                    raise ValueError("missing per-item G rubric")
                result.update(call_g_judge(g_judge_model, profiles, rubric, image_path, row["item_id"]))
            return result
        except Exception as exc:
            return {"item_id": row["item_id"], "pillar": "G", "subclass": sub, "mode": mode,
                    "parse_valid": False, "stage1_valid": False, "score": 0.0,
                    "parse_error": type(exc).__name__ + ": " + str(exc)}
    try:
        from eval.geometry_core.protocol import parse, validate
        obj = parse(raw, mode, role="output") if isinstance(raw, str) else validate(raw, mode, role="output")
        inputs = extract_inputs(row)
        qtext = "\n".join(str(part.get("text", "")) for message in row.get("request", {}).get("messages", []) if message.get("role") == "user"
                           for part in (message.get("content") if isinstance(message.get("content"), list) else [{"text": message.get("content", "")}])
                           if isinstance(part, dict) and part.get("type", "text") == "text")
        target = t.get("target")
        if not isinstance(target, dict):
            raise ValueError("official target geometry missing for deterministic pillar")
        vm = re.search(r"resolution\s*=\s*(16|20|24|28|32)", qtext, re.I)
        vres = int(vm.group(1)) if vm else int(target.get("resolution", 24) if mode == "V1" else 24)
        q = {"item_id": row["item_id"], "category_code": sub, "task_type": "edit_3d", "output_primitive": mode,
             "voxel_resolution": vres, "input_blocks": inputs, "image_inputs": []}
        bundle = {"question": q, "ground_truth": {"target": target}}
        if pillar == "E":
            from eval.scorers.pillar_e import score
            metrics = score(bundle, obj, result_dir)
            value = float(metrics.get("score", 0.0))
        else:
            from eval.scorers.pillar_t import score
            base = inputs[0]["data"] if inputs else None
            q["static_ref"] = static_reference(target, base, mode) if base is not None and inputs[0]["primitive"] == mode else None
            result = score(bundle, obj, result_dir)
            metrics = result["metrics"]
            value = float(result["score"])
        return {"item_id": row["item_id"], "pillar": pillar, "subclass": sub, "mode": mode,
                "parse_valid": True, "score": value, "hard_pass": value >= 90.0, "metrics": metrics}
    except Exception as exc:
        return {"item_id": row["item_id"], "pillar": pillar, "subclass": sub, "mode": mode,
                "score": 0.0, "parse_valid": False, "hard_pass": False,
                "parse_error": type(exc).__name__ + ": " + str(exc)}


def _mean(values: list[float]):
    return round(statistics.mean(values), 4) if values else None


def _group_summary(rows: list[dict], denominators: dict[tuple, int], full_scale: bool) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[(row.get("pillar", "?"), row.get("subclass", "?"), row.get("mode", "?"))].append(row)
    result = {}
    for key in sorted(set(denominators) | set(groups)):
        values = groups.get(key, [])
        numeric = [float(x["score"]) for x in values if isinstance(x.get("score"), (int, float))]
        scored_sum = sum(numeric)
        score_den = denominators.get(key, len(values)) if full_scale else len(numeric)
        result["/".join(key)] = {
            "benchmark_n": denominators.get(key, 0), "submitted_n": len(values),
            "valid_parse_n": sum(bool(x.get("parse_valid")) for x in values),
            "valid_parse_rate": round(sum(bool(x.get("parse_valid")) for x in values) / len(values), 4) if values else None,
            "task_score_0_100": _mean(numeric), "task_scored_n": len(numeric),
            "full_scale_score_0_100": round(scored_sum / score_den, 4) if full_scale and score_den else None,
            "g_stage1_valid_n": sum(bool(x.get("stage1_valid")) for x in values) if key[0] == "G" else None,
        }
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, default=ROOT / "benchmark/v1.7.1/prompts.jsonl")
    ap.add_argument("--manifest", type=Path, default=ROOT / "benchmark/v1.7.1/manifest_demonbrain_1265.jsonl")
    ap.add_argument("--truth-dir", type=Path, default=ROOT / "private_truth")
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--out", type=Path, default=Path("runs/eval/report.json"))
    ap.add_argument("--subset-only", action="store_true", help="Do not print full-benchmark denominator scores.")
    ap.add_argument("--skip-g-judge", action="store_true", help="Only run G parsing, Stage-1 checks, and offline rendering (default).")
    ap.add_argument("--g-judge-model", help="Opt in to an OpenAI-compatible multimodal Judge for G (not used by default).")
    ap.add_argument("--profiles", type=Path, help="Local model profile YAML used only when --g-judge-model is supplied.")
    a = ap.parse_args()
    try:
        truth = truth_map(resolve_truth(a.truth_dir, a.truth))
    except FileNotFoundError as exc:
        ap.error(str(exc))
    prompts = {x["item_id"]: x for x in read_jsonl(a.prompts)}
    manifest = {x["item_id"]: x for x in read_jsonl(a.manifest)}
    rubric_path = a.truth_dir / "v1.7.1" / "g216_rubrics.jsonl"
    rubrics = {x["item_id"]: x for x in read_jsonl(rubric_path)} if rubric_path.is_file() else {}
    predictions: dict[str, dict] = {}
    duplicate_ids = []
    for row in read_jsonl(a.predictions):
        iid = row.get("item_id")
        if not iid:
            continue
        if iid in predictions:
            duplicate_ids.append(iid)
        predictions[iid] = row
    if duplicate_ids:
        ap.error(f"Duplicate prediction item_id values (examples: {duplicate_ids[:5]})")
    unknown = sorted(set(predictions) - set(prompts))
    unknown_truth = sorted(set(predictions) & set(prompts) - set(truth))
    selected = [iid for iid in prompts if iid in predictions and iid in truth]
    tmp = Path(tempfile.mkdtemp(prefix="demonbrain-eval-"))
    rows = []
    for iid in selected:
        pred = predictions[iid]
        rows.append(score_one(prompts[iid], manifest, truth, extract_prediction_text(pred), tmp / iid,
                              rubrics, a.g_judge_model if not a.skip_g_judge else None, a.profiles))
    denominator_groups = defaultdict(int)
    for iid, info in manifest.items():
        if iid not in truth:
            continue
        t = truth[iid]
        mode = t.get("mode", info.get("mode", info.get("primitive", "?")))
        sub = info.get("subclass", t.get("subclass", "?"))
        pillar = info.get("pillar", t.get("pillar", sub[:1]))
        denominator_groups[(pillar, sub, mode)] += 1
    numeric = [float(r["score"]) for r in rows if isinstance(r.get("score"), (int, float))]
    submitted_n = len(rows)
    total_count = len(prompts)
    valid_count = sum(bool(r.get("parse_valid")) for r in rows)
    summary = {
        "benchmark_n": total_count, "submitted_n": submitted_n,
        "coverage": round(submitted_n / total_count, 4) if total_count else None,
        "unknown_prediction_ids": len(unknown), "predictions_missing_truth": len(unknown_truth),
        "valid_parse_n": valid_count,
        "valid_parse_rate": round(valid_count / submitted_n, 4) if submitted_n else None,
        "task_score_0_100": _mean(numeric), "task_scored_n": len(numeric),
        "evaluated_subset_score_0_100": _mean(numeric),
        "full_1265_score_0_100": (round(sum(numeric) / total_count, 4)
                                  if total_count and not a.subset_only else None),
        "unsubmitted_count": max(0, total_count - submitted_n),
        "g_stage1_valid_n": sum(bool(r.get("stage1_valid")) for r in rows if r.get("pillar") == "G"),
        "g_judge_requested": bool(a.g_judge_model and not a.skip_g_judge),
        "g_rubrics_loaded": len(rubrics),
        "api_calls": sum(int(r.get("api_calls", 0)) for r in rows),
        "subset_only": a.subset_only,
        "groups": _group_summary(rows, denominator_groups, False),
    }
    if not a.subset_only:
        summary["full_scale_groups"] = _group_summary(rows, denominator_groups, True)
    if a.skip_g_judge or not a.g_judge_model:
        summary["scoring_note"] = "G Task Score is unavailable unless a G Judge is explicitly requested; G rows still report Stage-1 legality and offline four-view rendering. Full-1265 score treats unsubmitted and unscored G entries as zero."
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
