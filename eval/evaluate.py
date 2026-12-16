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


def load_local_env_file():
    """Load ignored local .env values without echoing them; existing process vars win."""
    path = ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _extract_judge_object(choice: dict) -> dict:
    """Accept a complete JSON score object despite harmless wrappers; never repair missing fields."""
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    if not isinstance(content, str):
        content = ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.I | re.S).strip()
    if not content:
        raise ValueError(
            "Judge returned empty final content; "
            f"finish_reason={choice.get('finish_reason')!r}; message_fields={sorted(message.keys())}"
        )
    # First accept a plain JSON object or a whole fenced JSON object.
    candidates = [content]
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, flags=re.I | re.S)
    if fenced:
        candidates.insert(0, fenced.group(1).strip())
    for candidate in candidates:
        try:
            value = json.loads(candidate)
            if isinstance(value, dict):
                return value
        except (json.JSONDecodeError, TypeError):
            pass
    # Allow short explanatory text around one complete JSON object, with quote-aware brace matching.
    start = content.find("{")
    if start >= 0:
        depth = 0
        quoted = False
        escaped = False
        for i in range(start, len(content)):
            ch = content[i]
            if quoted:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    quoted = False
            else:
                if ch == '"':
                    quoted = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        value = json.loads(content[start:i + 1])
                        if isinstance(value, dict):
                            return value
                        break
    raise ValueError(
        "Judge final content has no complete JSON object; "
        f"finish_reason={choice.get('finish_reason')!r}; content_chars={len(content)}"
    )


def call_g_judge(model_alias: str, profiles_path: Path | None, rubric: str, image_path: Path, item_id: str,
                 protocol_path: Path | None = None, cache_path: Path | None = None) -> dict:
    """Optional OpenAI-compatible image judge with durable per-item response caching."""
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
    protocol = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path and protocol_path.is_file() else {}
    image_bytes = image_path.read_bytes()
    cache_key = hashlib.sha256(model.encode() + b"\0" + rubric.encode() + b"\0" + image_bytes +
                               json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    if cache_path and cache_path.is_file():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("cache_key") == cache_key:
                cached["api_calls"] = 0
                cached["judge_cache_hit"] = True
                return cached
        except (OSError, ValueError):
            pass
    image_data = base64.b64encode(image_bytes).decode("ascii")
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
    base_path = base.rstrip("/")
    endpoint = base_path + ("/chat/completions" if base_path.endswith("/v1") else "/v1/chat/completions")
    response = requests.post(endpoint, headers={"Authorization": "Bearer " + key}, json=body, timeout=(30, 300))
    response.raise_for_status()
    try:
        data = response.json()
    except ValueError as exc:
        preview = response.content[:120].decode("utf-8", errors="replace").replace("\n", " ").replace("\r", " ")
        preview = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+=*", r"\1[REDACTED]", preview)
        preview = re.sub(r"(?i)sk-[A-Za-z0-9_-]{8,}", "sk-[REDACTED]", preview)
        raise RuntimeError(
            "G judge returned non-JSON success response; "
            f"http_status={response.status_code}; content_type={response.headers.get('Content-Type', '')!r}; "
            f"body_bytes={len(response.content)}; prefix={preview!r}"
        ) from exc
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Judge response has no choices")
    parsed = _extract_judge_object(choices[0])
    scores = [parsed.get(f"c{i}") for i in range(1, 6)]
    if any(type(score) is not int or score not in (0, 1, 2) for score in scores):
        raise ValueError("G judge scores must each be integer 0, 1, or 2")
    total = sum(scores)
    if "total" in parsed and int(parsed["total"]) != total:
        raise ValueError("G judge total disagrees with c1..c5")
    result = {"item_id": item_id, "judge_model": model, "criterion_scores": scores, "rubric_total_0_10": total,
              "score": total * 10.0, "judge_reason": parsed.get("brief_reason", ""), "usage": data.get("usage"),
              "api_calls": 1, "judge_cache_hit": False, "cache_key": cache_key}
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp = cache_path.with_suffix(cache_path.suffix + ".tmp")
        temp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(cache_path)
    return result


def score_one(row: dict, manifest: dict, truth: dict, answer: str, result_dir: Path,
              rubric_map: dict[str, dict] | None = None, g_judge_model: str | None = None,
              profiles: Path | None = None, judge_protocol: Path | None = None,
              judge_cache_root: Path | None = None) -> dict:
    t = truth[row["item_id"]]
    entry = manifest.get(row["item_id"], {})
    sub = entry.get("subclass", t.get("subclass", "?"))
    pillar = entry.get("pillar", t.get("pillar", sub[:1]))
    mode = t.get("mode", entry.get("mode", entry.get("primitive", "?")))
    raw = strip_reasoning(answer)
    # For geometry tasks, models often put analysis first and the final payload
    # in a Markdown fence. Score the last fenced payload, not preceding prose.
    if pillar in ("E", "T"):
        fences = re.findall(r"```(?:[a-zA-Z0-9_-]+)?\s*([\s\S]*?)```", raw)
        if fences:
            raw = strip_reasoning(fences[-1]).strip()
        elif raw.lstrip().startswith("```"):
            raw = strip_reasoning(re.sub(r"^```(?:[a-zA-Z0-9_-]+)?\s*", "", raw)).strip()
    if pillar == "U":
        from eval.scorers.pillar_u import score
        user_text = "\n".join(
            str(part.get("text", "")) for message in row.get("request", {}).get("messages", [])
            if message.get("role") == "user"
            for part in (message.get("content") if isinstance(message.get("content"), list)
                         else [{"text": message.get("content", "")}])
            if isinstance(part, dict) and part.get("type", "text") == "text"
        )
        allowed = sorted(set(re.findall(r"(?m)^\s*(?:\*\*)?([A-F]|C(?:0[1-9]|[12][0-9]|3[01]|32))\s*[:.)=-]", user_text, re.I)))
        return {"item_id": row["item_id"], "pillar": pillar, "subclass": sub, "mode": mode,
                **score(raw, t.get("answer", ""), valid_labels=allowed or None)}
    if pillar == "G":
        from eval.scorers.pillar_g import adapt_generation_output
        from eval.scorers.g_renderer import preflight, render_four_view
        result_dir.mkdir(parents=True, exist_ok=True)
        image_path = result_dir / "g_four_view.png"
        try:
            obj = adapt_generation_output(raw, mode)
            pf = preflight(obj, mode)
            render_four_view(obj, mode, image_path)
        except Exception as exc:
            return {"item_id": row["item_id"], "pillar": "G", "subclass": sub, "mode": mode,
                    "parse_valid": False, "stage1_valid": False, "score": 0.0,
                    "parse_error": type(exc).__name__ + ": " + str(exc)}
        result = {"item_id": row["item_id"], "pillar": "G", "subclass": sub, "mode": mode,
                  "parse_valid": True, "stage1_valid": True, "stage1": pf.__dict__,
                  "rendered_four_view": str(image_path), "score": None, "api_calls": 0,
                  "note": "Stage-1 only; no visual Judge was requested."}
        if g_judge_model:
            rubric = (rubric_map or {}).get(row["item_id"], {}).get("rubric")
            if not rubric:
                result["judge_error"] = "missing per-item G rubric"
                return result
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", g_judge_model)
            cache_path = judge_cache_root / safe / (row["item_id"] + ".json") if judge_cache_root else None
            try:
                judged = call_g_judge(g_judge_model, profiles, rubric, image_path, row["item_id"],
                                      protocol_path=judge_protocol, cache_path=cache_path)
                result.update(judged)
            except Exception as exc:
                result["judge_error"] = type(exc).__name__ + ": " + str(exc)
                result["score"] = None
                result["api_calls"] = 1
        return result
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
        truth_path = resolve_truth(a.truth_dir, a.truth)
        truth = truth_map(truth_path)
    except FileNotFoundError as exc:
        ap.error(str(exc))
    prompts = {x["item_id"]: x for x in read_jsonl(a.prompts)}
    manifest = {x["item_id"]: x for x in read_jsonl(a.manifest)}
    truth_version_dir = truth_path.parent
    rubric_path = truth_version_dir / "g216_rubrics.jsonl"
    rubrics = {x["item_id"]: x for x in read_jsonl(rubric_path)} if rubric_path.is_file() else {}
    judge_protocol = truth_version_dir / "g_judge_protocol.json"
    if a.g_judge_model and not a.skip_g_judge:
        load_local_env_file()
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
    tmp_parent = ROOT / "outputs" / ".eval_tmp"
    tmp_parent.mkdir(parents=True, exist_ok=True)
    tmp_obj = tempfile.TemporaryDirectory(prefix="demonbrain-eval-", dir=tmp_parent)
    tmp = Path(tmp_obj.name)
    judge_alias = re.sub(r"[^A-Za-z0-9_-]", "_", a.g_judge_model or "stage1")
    render_root = ROOT / "outputs" / "v18_batch_runs" / "g_judge_render" / judge_alias
    judge_cache_root = ROOT / "outputs" / "v18_batch_runs" / "g_judge_cache"
    rows = []
    for iid in selected:
        pred = predictions[iid]
        info = manifest.get(iid, {})
        subclass = info.get("subclass", truth[iid].get("subclass", "?"))
        pillar = info.get("pillar", truth[iid].get("pillar", subclass[:1]))
        row_dir = (render_root / iid) if pillar == "G" else (tmp / iid)
        rows.append(score_one(prompts[iid], manifest, truth, extract_prediction_text(pred), row_dir,
                              rubrics, a.g_judge_model if not a.skip_g_judge else None, a.profiles,
                              judge_protocol, judge_cache_root))
    tmp_obj.cleanup()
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
        "g_judge_cache_hits": sum(bool(r.get("judge_cache_hit")) for r in rows),
        "g_judge_errors": sum(bool(r.get("judge_error")) for r in rows),
        "g_judge_prompt_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in rows),
        "g_judge_completion_tokens": sum(int((r.get("usage") or {}).get("completion_tokens", 0)) for r in rows),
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
