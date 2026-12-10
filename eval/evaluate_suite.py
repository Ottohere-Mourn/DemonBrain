#!/usr/bin/env python3
"""Evaluate an ablation JSONL using repository-local truth by default."""
import argparse
import json
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval.evaluate import (ROOT, extract_prediction_text, read_jsonl, resolve_truth,
                           score_one, truth_map)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--truth-dir", type=Path, default=ROOT / "private_truth")
    ap.add_argument("--truth", type=Path)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    truth = truth_map(resolve_truth(a.truth_dir, a.truth))
    # The C suite uses a parallel Core geometry set with its own answer and
    # rubric sidecars, while A/B/D reuse the v1.7.1 item IDs.
    c_answers = a.truth_dir / "ablations" / "c_tri_answers.jsonl"
    c2_refs = a.truth_dir / "ablations" / "c2_rubric_refs.jsonl"
    rubric_map = {}
    main_rubrics = a.truth_dir / "v1.7.1" / "g216_rubrics.jsonl"
    if main_rubrics.is_file():
        rubric_map.update({x["item_id"]: x for x in read_jsonl(main_rubrics)})
    if c_answers.is_file():
        c2_subclasses = {}
        if c2_refs.is_file():
            for ref in read_jsonl(c2_refs):
                rubric_map[ref["item_id"]] = ref
                c2_subclasses[ref["item_id"]] = ref.get("source_item_id", "G1")[:2]
        for item in read_jsonl(c_answers):
            if item.get("type") == "open_generation":
                truth[item["item_id"]] = {**item, "pillar": "G", "subclass": c2_subclasses.get(item["item_id"], item.get("subclass", "G1"))}
            else:
                truth[item["item_id"]] = {**item, "pillar": "U", "subclass": "U1"}
    manifest = {x["item_id"]: x for x in read_jsonl(a.manifest)}
    pred = {x["item_id"]: x for x in read_jsonl(a.predictions) if x.get("item_id")}
    tmp = Path(tempfile.mkdtemp(prefix="demonbrain-suite-eval-"))
    rows = []
    missing_truth = []
    for prompt in read_jsonl(a.prompts):
        iid = prompt["item_id"]
        p = pred.get(iid)
        if iid not in truth:
            missing_truth.append(iid)
            rows.append({"item_id": iid, "parse_valid": False, "score": 0.0, "error": "missing_truth"})
        elif p:
            rows.append(score_one(prompt, manifest, truth, extract_prediction_text(p), tmp / iid,
                                  rubric_map, None, None))
        else:
            rows.append({"item_id": iid, "parse_valid": False, "score": 0.0, "error": "missing_prediction"})
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("pillar", "?"), r.get("subclass", "?"), r.get("mode", "?"))].append(r)
    scored = [float(r["score"]) for r in rows if isinstance(r.get("score"), (int, float))]
    summary = {
        "suite": a.suite, "n": len(rows), "valid_parse_n": sum(bool(r.get("parse_valid")) for r in rows),
        "valid_parse_rate": round(sum(bool(r.get("parse_valid")) for r in rows) / len(rows), 4) if rows else None,
        "task_score_0_100": round(statistics.mean(scored), 4) if scored else None,
        "task_scored_n": len(scored), "missing_truth_n": len(missing_truth),
        "groups": {"/".join(k): {"n": len(v), "valid_parse_n": sum(bool(x.get("parse_valid")) for x in v),
                               "task_score_0_100": round(statistics.mean([x["score"] for x in v if isinstance(x.get("score"), (int, float))]), 4)
                               if any(isinstance(x.get("score"), (int, float)) for x in v) else None}
                   for k, v in sorted(groups.items())},
    }
    if missing_truth:
        summary["missing_truth_examples"] = missing_truth[:10]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
