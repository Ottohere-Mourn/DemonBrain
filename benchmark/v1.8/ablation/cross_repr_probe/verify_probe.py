#!/usr/bin/env python3
"""Validate only the text-native, same-scene open-generation probe package."""
from pathlib import Path
import json
import re

OUT = Path(__file__).resolve().parent


def read_jsonl(name):
    return [json.loads(line) for line in (OUT / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def user_text(row):
    parts = []
    for message in row["request"]["messages"]:
        if message.get("role") != "user":
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            parts.extend(part.get("text", "") for part in content if isinstance(part, dict))
    return "\n".join(parts)


def main():
    prompts = read_jsonl("g_same_spec_36.jsonl")
    new_prompts = read_jsonl("prompts_g_new_24.jsonl")
    rubrics = read_jsonl("g_same_spec_truth_rubric_36.jsonl")
    manifest = read_jsonl("g_same_spec_manifest_36.jsonl")
    assert len(prompts) == len(rubrics) == len(manifest) == 36
    assert len(new_prompts) == 24
    assert len({x["item_id"] for x in prompts}) == 36
    assert len({x["source_scene_item_id"] for x in rubrics}) == 12
    assert all(sum(x["mode"] == mode for x in manifest) == 12 for mode in ("M1", "V1", "A1"))
    assert all(sum(x["subclass"] == sub for x in rubrics) == 12 for sub in ("G1", "G2", "G3"))
    assert all(len(x["rubric_dimensions"]) == 10 for x in rubrics)
    for prompt, truth, meta in zip(prompts, rubrics, manifest):
        assert prompt["item_id"] == truth["item_id"] == meta["item_id"]
        assert meta["source_native_item_id"] == meta["source_item_id"]
        text = user_text(prompt)
        assert f"Output protocol ({truth['mode']}):" in text
        assert truth["scene_specification"].strip() in text
        assert meta["reuse_status"].startswith("native-format cell") or meta["reuse_status"] == "cross-representation new condition"
        assert re.search(r"Output protocol \((M1|V1|A1)\):", text)
    manifest_by_id = {x["item_id"]: x for x in manifest}
    assert {x["item_id"] for x in new_prompts} == {
        x["item_id"] for x in manifest
        if x["reuse_status"] == "cross-representation new condition"
    }
    for row in new_prompts:
        meta = manifest_by_id[row["item_id"]]
        assert row["source_native_item_id"] == meta["source_native_item_id"]
        assert row["target_mode"] == meta["mode"]
        assert row["source_native_mode"] == meta["source_native_mode"]
    print(json.dumps({"generation_probe": 36, "scenes": 12, "per_mode": 12,
                      "per_subclass": {x: 12 for x in ("G1", "G2", "G3")},
                      "native_reuse_eligible": 12, "cross_representation_new": 24,
                      "new_prompt_file_rows": len(new_prompts),
                      "external_api_requests": 0, "removed_approximate_u1_probe": True}, indent=2))


if __name__ == "__main__":
    main()
