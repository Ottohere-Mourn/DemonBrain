#!/usr/bin/env python3
"""Offline scorer for one ablation input; provide private truth separately."""
import argparse,sys,json,statistics,tempfile
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from eval.evaluate import read_jsonl,truth_map,resolve_truth,score_one
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--prompts",type=Path,required=True);ap.add_argument("--manifest",type=Path,required=True)
    ap.add_argument("--truth-dir",type=Path,required=True);ap.add_argument("--truth",type=Path)
    ap.add_argument("--suite",required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    truth=truth_map(resolve_truth(a.truth_dir,a.truth));manifest={x["item_id"]:x for x in read_jsonl(a.manifest)}
    pred={x["item_id"]:x for x in read_jsonl(a.predictions)};tmp=Path(tempfile.mkdtemp(prefix="db-eval-"));rows=[]
    for prompt in read_jsonl(a.prompts):
        p=pred.get(prompt["item_id"])
        rows.append(score_one(prompt,manifest,truth,str((p or {}).get("visible_answer",(p or {}).get("raw_response",""))),tmp/prompt["item_id"]) if p else
                    {"item_id":prompt["item_id"],"score":0.,"parse_valid":False,"error":"missing_prediction"})
    groups=defaultdict(list)
    for r in rows: groups[(r.get("pillar","?"),r.get("subclass","?"),r.get("mode","?"))].append(r)
    scores=[r["score"] for r in rows if isinstance(r.get("score"),(int,float))]
    summary={"suite":a.suite,"n":len(rows),"parse_valid":sum(bool(r.get("parse_valid")) for r in rows),
      "mean_score":round(statistics.mean(scores),3) if scores else None,
      "groups":{f"{p}/{s}/{m}":{"n":len(v),"mean_score":round(statistics.mean([x["score"] for x in v if isinstance(x.get("score"),(int,float))]),3) if any(isinstance(x.get("score"),(int,float)) for x in v) else None,
      "parse_valid":sum(bool(x.get("parse_valid")) for x in v)} for (p,s,m),v in sorted(groups.items())}}
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps({"summary":summary,"rows":rows},ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__":main()
