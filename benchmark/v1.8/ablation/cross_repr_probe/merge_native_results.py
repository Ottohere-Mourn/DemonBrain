#!/usr/bin/env python3
"""Merge 24 cross-representation results with 12 reusable native results locally."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def load(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
ap=argparse.ArgumentParser()
ap.add_argument("--new",required=True,help="JSONL results keyed by the 24 XR item_id values")
ap.add_argument("--native",required=True,help="JSONL results for the 12 source_native_item_id values")
ap.add_argument("--out",required=True)
args=ap.parse_args()
manifest={r["item_id"]:r for r in load(ROOT/"g_same_spec_manifest_36.jsonl")}
new=load(args.new); native=load(args.native)
new_ids={r.get("item_id") for r in new}; native_ids={r.get("item_id") for r in native}
expected_new={k for k,v in manifest.items() if v["reuse_status"]=="cross-representation new condition"}
expected_native={v["source_native_item_id"] for v in manifest.values() if v["reuse_status"].startswith("native-format cell")}
missing_new=expected_new-new_ids; missing_native=expected_native-native_ids
if missing_new or missing_native: raise SystemExit(f"missing new={sorted(missing_new)} native={sorted(missing_native)}")
out=[]
for r in new: out.append(r)
for r in native: out.append(r)
Path(args.out).write_text("".join(json.dumps(r,ensure_ascii=False,separators=(",",":"))+"\n" for r in out),encoding="utf-8")
print(f"merged {len(out)} rows ({len(new)} new + {len(native)} native)")
