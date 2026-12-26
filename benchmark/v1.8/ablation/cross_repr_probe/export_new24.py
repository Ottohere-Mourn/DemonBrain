#!/usr/bin/env python3
"""Export the 24 cross-representation conditions from the 36-row probe."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
prompts=[json.loads(x) for x in ROOT.joinpath("g_same_spec_36.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
manifest=[json.loads(x) for x in ROOT.joinpath("g_same_spec_manifest_36.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
assert len(prompts)==len(manifest)==36
meta={m["item_id"]:m for m in manifest}
rows=[]
for row in prompts:
    m=meta[row["item_id"]]
    if m["reuse_status"] != "cross-representation new condition":
        continue
    rows.append({"item_id":row["item_id"],"source_native_item_id":m["source_native_item_id"],"source_native_mode":m["source_native_mode"],"target_mode":m["mode"],"pillar":m["pillar"],"subclass":m["subclass"],"scene_spec_sha256":m["scene_spec_sha256"],"request":row["request"]})
assert len(rows)==24
ROOT.joinpath("prompts_g_new_24.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in rows),encoding="utf-8")
print(f"exported {len(rows)} new conditions to prompts_g_new_24.jsonl")
