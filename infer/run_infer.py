#!/usr/bin/env python3
"""Async OpenAI-compatible inference with resumable, cross-suite response cache.

Credentials are loaded from a local profile file or environment variables. No
credential material is written to requests, cache keys, logs, or this repo.
"""
from __future__ import annotations
import argparse, asyncio, base64, hashlib, json, os, re, time
from pathlib import Path
from typing import Any
import requests

def canon(x: Any) -> bytes:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
def sha(b: bytes) -> str: return hashlib.sha256(b).hexdigest()

def profiles(path: Path) -> dict:
    # Optional local .env is ignored by Git. Explicit process variables win.
    env_path=Path(__file__).resolve().parents[1]/".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf8").splitlines():
            line=line.strip()
            if not line or line.startswith("#"): continue
            if line.startswith("export "): line=line[7:].strip()
            if "=" not in line: continue
            k,v=line.split("=",1);v=v.strip().strip("\"'")
            os.environ.setdefault(k.strip(),v)
    path=path.expanduser();raw=path.read_text(encoding="utf8")
    if path.suffix.lower() in (".yaml",".yml"):
        try:
            import yaml
        except ImportError as exc: raise RuntimeError("YAML profiles require PyYAML; install requirements.txt") from exc
        d=yaml.safe_load(raw) or {}
    else:d=json.loads(raw)
    return d.get("models",d)
def select_profile(model: str, all_profiles: dict, *, require_key: bool=True) -> tuple[dict,str]:
    aliases={"gpt-6.2-astra":"gpt-6.2-astra", "claude-5.1-fable":"claude-5.1-fable",
             "kimi-3.1-pro":"kimi-3.1-pro", "deepseek-v4-pro":"deepseek-flash"}
    name=aliases.get(model,model); p=dict(all_profiles.get(name,{}))
    if not p: raise KeyError(f"Credential profile not configured: {name}")
    p["api_key"]=p.get("api_key") or os.getenv(p.get("api_key_env", ""))
    p["base_url"]=os.getenv(p.get("base_url_env", "")) or p.get("base_url")
    p["model_id"]=os.getenv(p.get("model_id_env", "")) or p.get("model_id") or name
    if not p.get("base_url"): raise RuntimeError(f"Missing base_url/base_url_env in profile: {name}")
    if require_key and not p.get("api_key"):
        raise RuntimeError(f"Missing API credential in environment variable {p.get('api_key_env','<unset>')} for profile: {name}")
    return p,name

def content_parts(row):
    return row["request"]["messages"]
def materialize_images(body: dict, suite_dir: Path) -> list[str]:
    hashes=[]
    for msg in body.get("messages",[]):
        val=msg.get("content")
        if not isinstance(val,list): continue
        out=[]
        for part in val:
            if part.get("type")=="image_path":
                p=(suite_dir/part["path"]).resolve()
                if not p.is_file(): raise FileNotFoundError(p)
                raw=p.read_bytes(); h=sha(raw)
                if part.get("sha256") and part["sha256"] != h: raise ValueError(f"Image SHA mismatch: {p}")
                hashes.append(h); out.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(raw).decode("ascii")}})
            else:
                if part.get("type")=="image_url":
                    url=part.get("image_url",{}).get("url","")
                    if url.startswith("data:") and "," in url:
                        meta,b64=url.split(",",1)
                        try: hashes.append(sha(base64.b64decode(b64,validate=True)))
                        except Exception: hashes.append(sha(url.encode()))
                    else: hashes.append(sha(url.encode()))
                out.append(part)
        msg["content"]=out
    return hashes

def make_key(model_id: str,row: dict,suite_dir: Path,temperature: float=0.0) -> str:
    req=json.loads(json.dumps(row["request"])); imgs=materialize_images(req,suite_dir)
    text=[]
    for m in req.get("messages",[]):
        c=m.get("content","")
        if isinstance(c,list): text.extend(str(p.get("text","")) for p in c if p.get("type")=="text")
        else: text.append(str(c))
    return sha((model_id+"\0T="+str(float(temperature))+"\0"+"\n".join(text)+"\0"+"\0".join(imgs)).encode())

def estimate_tokens(req: dict) -> int:
    try:
        import tiktoken
        enc=tiktoken.get_encoding("o200k_base")
        n=0
        for m in req.get("messages",[]):
            c=m.get("content","")
            if isinstance(c,list):
                for p in c:
                    if p.get("type")=="text": n+=len(enc.encode(str(p.get("text",""))))
                    elif p.get("type") in ("image_path","image_url"): n+=1200
            else: n+=len(enc.encode(str(c)))
        return n+128
    except Exception:
        return max(1,len(json.dumps(req,ensure_ascii=False))//3)

def wire_request(row: dict,suite_dir: Path,model_id: str,context_limit: int,default_tokens: int=32768,temperature: float=0.0) -> dict:
    body=json.loads(json.dumps(row["request"])); user=" ".join(str(m.get("content","")) for m in body.get("messages",[]) if m.get("role")=="user")
    iid=str(row.get("item_id",""))
    is_choice=bool(re.match(r"U[1-5](?:_|$)",iid) or re.search(r"(?:^|_)U[1-5](?:_|$)",iid) or iid.startswith("C1_")) or bool(re.search(r"Return exactly one uppercase letter|Return only one letter",user,re.I))
    target=16384 if is_choice else default_tokens
    available=context_limit-estimate_tokens(body)-1536
    if available<4096: raise ValueError(f"context budget exhausted (estimated input={context_limit-available-1536})")
    body["max_tokens"]=min(target,available);body["model"]=model_id;body["stream"]=False;body["temperature"]=float(temperature)
    # DeepSeek V4 Pro spent 30K+ completion tokens on compact multiple-choice
    # probes with hidden thinking enabled. Disable hidden thinking only for
    # concise choice tasks; keep low-effort thinking enabled for geometry tasks,
    # where it yielded parseable M1 output. Preserve any returned reasoning data.
    if model_id.lower()=="deepseek-v4-pro":
        if is_choice:
            body.pop("reasoning_effort",None)
            body["thinking"]={"type":"disabled"}
        else:
            body["reasoning_effort"]="low"
            body["thinking"]={"type":"enabled"}
    materialize_images(body,suite_dir)
    return body

def unpack(obj: dict) -> dict:
    ch=(obj.get("choices") or [{}])[0];m=ch.get("message",{});content=m.get("content","")
    if isinstance(content,list): content="".join(str(x.get("text","")) for x in content if isinstance(x,dict))
    raw=str(content or "");think="\n".join(re.findall(r"<think>(.*?)</think>",raw,re.I|re.S))
    visible=re.sub(r"<think>.*?</think>","",raw,flags=re.I|re.S).strip()
    return {"raw_response":raw,"visible_answer":visible,"reasoning_content":str(m.get("reasoning_content") or m.get("reasoning") or ""),"think_block":think,
            "usage":obj.get("usage"),"finish_reason":ch.get("finish_reason"),"provider_response_id":obj.get("id"),"provider_model":obj.get("model"),"raw_response_envelope":obj}

async def request_retry(url: str,key: str,body: dict,max_retries: int=5) -> dict:
    retry={408,409,425,429,500,502,503,504}
    for attempt in range(max_retries+1):
        start=time.time()
        try:
            r=await asyncio.to_thread(requests.post,url.rstrip("/")+"/chat/completions",headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},json=body,timeout=(30,900))
            if r.status_code in retry and attempt<max_retries:
                await asyncio.sleep(min(60,2**attempt));continue
            if r.status_code==400 and "context" in r.text.lower() and body.get("max_tokens",0)>4096 and attempt<max_retries:
                body["max_tokens"]=max(4096,body["max_tokens"]//2);continue
            if r.status_code>=400: raise RuntimeError(f"http_{r.status_code}: {r.text[:2000]}")
            return {**unpack(r.json()),"http_status":r.status_code,"attempts":attempt+1,"wall_seconds":round(time.time()-start,3)}
        except Exception:
            if attempt>=max_retries: raise
            await asyncio.sleep(min(60,2**attempt))
    raise RuntimeError("Retry loop exhausted")

async def run_suites(files: list[Path],model_id: str,run_root: Path,profiles_path: Path,concurrency: int=4,context_limit: int=131072,temperature: float=0.0) -> dict:
    allp=profiles(profiles_path);profile,pname=select_profile(model_id,allp);key=profile["api_key"]
    if not profile["base_url"].rstrip("/").endswith("/v1"):
        profile["base_url"]=profile["base_url"].rstrip("/")+"/v1"
    jobs=[];suite_rows={}
    for f in files:
        rows=[json.loads(s) for s in f.read_text(encoding="utf8").splitlines() if s.strip()];suite=f.parent.name+"/"+f.stem;suite_rows[suite]=(f.parent,rows)
        for i,row in enumerate(rows):
            k=make_key(model_id,row,f.parent,temperature);body=wire_request(row,f.parent,model_id,context_limit,temperature=temperature)
            jobs.append((suite,i,row,f.parent,k,body))
    unique={}
    for j in jobs: unique.setdefault(j[4],j)
    cache=run_root/"global_response_cache"/re.sub(r"[^A-Za-z0-9_-]","_",model_id);cache.mkdir(parents=True,exist_ok=True)
    hb=run_root/"heartbeat"/(re.sub(r"[^A-Za-z0-9_-]","_",model_id)+".json");hb.parent.mkdir(parents=True,exist_ok=True)
    sem=asyncio.Semaphore(concurrency);done=errors=cached=0
    def beat(status,current=None):
        hb.write_text(json.dumps({"status":status,"model_id":model_id,"credential_profile":pname,"suite_rows":len(jobs),"unique_cache_keys":len(unique),"completed_unique":done,"cache_hits":cached,"errors":errors,"current":current,"updated_at":time.time()},indent=2)+"\n",encoding="utf8")
    beat("running");res={}
    async def one(k,j):
        nonlocal done,errors,cached
        f=cache/(k+".json")
        if f.is_file():
            d=json.loads(f.read_text(encoding="utf8"))
            incomplete_reasoning=(d.get("finish_reason") in ("length","max_tokens") and not str(d.get("visible_answer","")).strip())
            if d.get("status")!="ERROR" and not incomplete_reasoning:
                d["cache_hit"]=True;cached+=1;done+=1;beat("running",j[2]["item_id"]);return k,d
        async with sem:
            try:
                d=await request_retry(profile["base_url"],key,j[5]);d.update({"cache_key":k,"model_id":model_id,"created_at":time.time(),"cache_hit":False})
            except Exception as e:
                errors+=1;d={"cache_key":k,"model_id":model_id,"status":"ERROR","error_class":type(e).__name__,"error":str(e)[:2000],"cache_hit":False,"created_at":time.time()}
            tmp=f.with_suffix(".tmp");tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf8");os.replace(tmp,f)
            done+=1;beat("running",j[2]["item_id"]);return k,d
    for k,d in await asyncio.gather(*(one(k,j) for k,j in unique.items())):res[k]=d
    for suite,(sdir,rows) in suite_rows.items():
        dest=run_root/"predictions"/re.sub(r"[^A-Za-z0-9_-]","_",model_id)/suite;dest.mkdir(parents=True,exist_ok=True);tmp=dest/"predictions.tmp";out=dest/"predictions.jsonl"
        with tmp.open("w",encoding="utf8") as w:
            for row in rows:
                k=make_key(model_id,row,sdir,temperature);d=res[k]
                record={"item_id":row["item_id"],"suite":suite,"raw_response":d.get("raw_response",""),
                        "visible_answer":d.get("visible_answer",""),"reasoning_content":d.get("reasoning_content",""),
                        "think_block":d.get("think_block",""),"finish_reason":d.get("finish_reason"),
                        "usage":d.get("usage"),"provider_model":d.get("provider_model"),**d}
                w.write(json.dumps(record,ensure_ascii=False,separators=(",",":"))+"\n")
        os.replace(tmp,out)
    beat("completed")
    # Failed keys are still API calls: they consumed an outbound request even
    # when the provider rejected the payload or all retries ultimately failed.
    return {"model_id":model_id,"suite_rows":len(jobs),"unique_cache_keys":len(unique),"cache_hits":cached,"errors":errors,"api_calls_this_run":len(unique)-cached}

def dry_run(files: list[Path], model: str, profiles_path: Path, context_limit: int, temperature: float) -> dict:
    allp=profiles(profiles_path);profile,pname=select_profile(model,allp,require_key=False)
    model_id=str(profile.get("model_id") or pname);rows=[];ids=set();estimates=[];budgets=[]
    for f in files:
        suite_dir=f.parent.resolve()
        for line_no,line in enumerate(f.read_text(encoding="utf8").splitlines(),1):
            if not line.strip(): continue
            row=json.loads(line);iid=str(row.get("item_id",""))
            if not iid or iid in ids: raise ValueError(f"missing or duplicate item_id {iid!r} at {f}:{line_no}")
            ids.add(iid);req=row.get("request")
            if not isinstance(req,dict) or not isinstance(req.get("messages"),list) or not req["messages"]:
                raise ValueError(f"invalid request/messages at {f}:{line_no}")
            body=wire_request(row,suite_dir,model_id,context_limit,temperature=temperature)
            estimates.append(estimate_tokens(body));budgets.append(int(body["max_tokens"]));rows.append(iid)
    es=sorted(estimates);bs=sorted(budgets)
    return {"mode":"dry-run","profile":pname,"model_id":model_id,"requests":len(rows),"unique_item_ids":len(ids),
            "input_tokens_estimate":{"min":min(es,default=0),"median":es[len(es)//2] if es else 0,"max":max(es,default=0)},
            "max_tokens":{"min":min(bs,default=0),"median":bs[len(bs)//2] if bs else 0,"max":max(bs,default=0)},
            "temperature":temperature,"api_calls":0,"network_used":False}

def main():
    a=argparse.ArgumentParser();a.add_argument("--prompts",nargs="+",required=True,type=Path);a.add_argument("--model",required=True)
    a.add_argument("--run-root",type=Path,default=Path("runs/default"));a.add_argument("--profiles",type=Path,default=Path("configs/models.example.yaml"))
    a.add_argument("--concurrency",type=int,default=3);a.add_argument("--context-limit",type=int,default=131072)
    a.add_argument("--temperature",type=float,default=0.0);a.add_argument("--dry-run",action="store_true");x=a.parse_args()
    if not 0.0<=x.temperature<=2.0: a.error("--temperature must be between 0 and 2")
    result=dry_run(x.prompts,x.model,x.profiles,x.context_limit,x.temperature) if x.dry_run else asyncio.run(
        run_suites(x.prompts,x.model,x.run_root,x.profiles,x.concurrency,x.context_limit,x.temperature))
    print(json.dumps(result,indent=2))
if __name__=="__main__":main()
