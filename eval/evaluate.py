#!/usr/bin/env python3
"""Offline evaluator; private answer files are explicit sidecars."""
from __future__ import annotations
import argparse,gzip,json,re,statistics,tempfile,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
def read_jsonl(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def truth_map(path):
    op=gzip.open if str(path).endswith(".gz") else open
    with op(path,"rt",encoding="utf8") as f: return {x["item_id"]:x for x in map(json.loads,f)}
def strip_reasoning(s):
    s=re.sub(r"<think>.*?</think>","",str(s),flags=re.I|re.S).strip()
    fence=chr(96)*3
    if s.startswith(fence) and s.endswith(fence): s="\n".join(s.splitlines()[1:-1]).strip()
    return s
def resolve_truth(directory,explicit=None):
    if explicit: p=Path(explicit)
    else:
        d=Path(directory)
        p=next((x for x in [d/"main_truth_v1_7_1.jsonl.gz",d/"truth.jsonl",d/"truth.jsonl.gz"] if x.is_file()),None)
    if p is None or not Path(p).is_file():
        raise FileNotFoundError("Private truth is absent. Pass --truth-dir or --truth from the separately controlled private sidecar; truth is not distributed in this public repository.")
    return Path(p)
def extract_inputs(row):
    from eval.geometry_core.protocol import validate
    out=[]
    for m in row["request"]["messages"]:
        if m.get("role")!="user": continue
        c=m.get("content",""); parts=c if isinstance(c,list) else [{"text":c}]
        for part in parts:
            text=part.get("text","")
            marks=list(re.finditer(r"(?:^|\n)Input(?: state)?\s+(\d+)\s+\((M1|V1|A1)\):\s*\n",text))
            for i,mt in enumerate(marks):
                end=marks[i+1].start() if i+1<len(marks) else len(text)
                obj=json.loads(text[mt.end():end].strip())
                out.append({"primitive":mt.group(2),"data":validate(obj,mt.group(2),role="input",composite=True)})
    return out
def static_reference(target,base,mode):
    from eval.geometry_core.pillar_e import unit_counter
    from eval.geometry_core.surface import subset,region_mask,count
    if mode=="M1":
        value=subset(target,mode,region_mask(target,base,mode))
        return value if count(value,mode) else None
    common=unit_counter(base,mode)&unit_counter(target,mode)
    if not common: return None
    rows=list(common.elements())
    return {"rows":[list(x) for x in rows]} if mode=="A1" else {"resolution":target["resolution"],"occupied":[list(x) for x in rows]}
def score_one(row,manifest,truth,answer,result_dir):
    t=truth[row["item_id"]]; sub=manifest.get(row["item_id"],{}).get("subclass",t.get("subclass","?")); pillar=sub[0]
    raw=strip_reasoning(answer); mode=t.get("mode"); target=t.get("target")
    if pillar=="U":
        from eval.scorers.pillar_u import score
        return {"item_id":row["item_id"],"pillar":pillar,"subclass":sub,"mode":mode,**score(raw,t.get("answer",""))}
    if pillar=="G":
        from eval.scorers.pillar_g import adapt_generation_output
        try:
            adapt_generation_output(raw,mode)
            return {"item_id":row["item_id"],"pillar":"G","subclass":sub,"mode":mode,"parse_valid":True,"score":None,
                    "note":"G visual quality scoring requires the private rubric sidecar and judge cache."}
        except Exception as e:
            return {"item_id":row["item_id"],"pillar":"G","subclass":sub,"mode":mode,"parse_valid":False,"score":0.,"parse_error":str(e)}
    try:
        from eval.geometry_core.protocol import parse,validate
        obj=parse(raw,mode,role="output") if isinstance(raw,str) else validate(raw,mode,role="output")
        inputs=extract_inputs(row)
        qtext="\n".join(str(p.get("text","")) for m in row["request"]["messages"] if m.get("role")=="user"
          for p in (m.get("content") if isinstance(m.get("content"),list) else [{"text":m.get("content","")}]) if p.get("type","text")=="text")
        vm=re.search(r"resolution\s*=\s*(16|20|24|28|32)",qtext,re.I)
        vres=int(vm.group(1)) if vm else int(target.get("resolution",24) if mode=="V1" and isinstance(target,dict) else 24)
        q={"item_id":row["item_id"],"category_code":sub,"task_type":"edit_3d","output_primitive":mode,"voxel_resolution":vres,"input_blocks":inputs,"image_inputs":[]}
        bundle={"question":q,"ground_truth":{"target":target}}
        if pillar=="E":
            from eval.scorers.pillar_e import score
            metrics=score(bundle,obj,result_dir); value=float(metrics.get("score",0.))
        else:
            from types import SimpleNamespace
            from eval.scorers.pillar_t import score
            base=inputs[0]["data"] if inputs else None
            q["static_ref"]=static_reference(target,base,mode) if base is not None and inputs[0]["primitive"]==mode else None
            result=score(bundle,obj,result_dir); metrics=result["metrics"]; value=float(result["score"])
        return {"item_id":row["item_id"],"pillar":pillar,"subclass":sub,"mode":mode,"parse_valid":True,
                "score":value,"hard_pass":value>=90,"metrics":metrics}
    except Exception as e:
        return {"item_id":row["item_id"],"pillar":pillar,"subclass":sub,"mode":mode,"score":0.,"parse_valid":False,
                "hard_pass":False,"parse_error":type(e).__name__+": "+str(e)}
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--predictions",type=Path,required=True)
    ap.add_argument("--prompts",type=Path,default=ROOT/"benchmark/v1.7.1/prompts.jsonl")
    ap.add_argument("--truth-dir",type=Path,default=ROOT/"private_truth");ap.add_argument("--truth",type=Path)
    ap.add_argument("--manifest",type=Path,default=ROOT/"benchmark/v1.7.1/manifest_demonbrain_1265.jsonl")
    ap.add_argument("--out",type=Path,default=Path("runs/eval/report.json"));a=ap.parse_args()
    try: truth=truth_map(resolve_truth(a.truth_dir,a.truth))
    except FileNotFoundError as e: ap.error(str(e))
    prompts={x["item_id"]:x for x in read_jsonl(a.prompts)}; manifest={x["item_id"]:x for x in read_jsonl(a.manifest)}
    tmp=Path(tempfile.mkdtemp(prefix="demonbrain-eval-")); rows=[]
    for p in read_jsonl(a.predictions):
        iid=p.get("item_id")
        if iid in prompts and iid in truth: rows.append(score_one(prompts[iid],manifest,truth,p.get("visible_answer",p.get("raw_response","")),tmp/iid))
    groups=defaultdict(list)
    for r in rows: groups[(r.get("pillar","?"),r.get("subclass","?"),r.get("mode","?"))].append(r)
    nums=[r["score"] for r in rows if isinstance(r.get("score"),(int,float))]
    summary={"n":len(rows),"parse_valid":sum(bool(r.get("parse_valid")) for r in rows),
      "mean_score":round(statistics.mean(nums),4) if nums else None,"hard_pass":sum(bool(r.get("hard_pass")) for r in rows),
      "groups":{f"{p}/{s}/{m}":{"n":len(v),"mean_score":round(statistics.mean([x["score"] for x in v if isinstance(x.get("score"),(int,float))]),4) if any(isinstance(x.get("score"),(int,float)) for x in v) else None,
      "parse_valid":sum(bool(x.get("parse_valid")) for x in v)} for (p,s,m),v in sorted(groups.items())}}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps({"summary":summary,"rows":rows},ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=="__main__": main()
