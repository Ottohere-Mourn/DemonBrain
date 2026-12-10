"""Local G preflight/renderer and opt-in GPT-4o rubric judge."""
from __future__ import annotations
import json,os,re,time
from pathlib import Path
import requests
import math
import unicodedata
from .g_renderer import preflight,render_four_view,prepare_gpt4o_judge_payload


def adapt_generation_output(raw, mode):
    """Normalize the typed JSON schemas used by C2 into renderer wire objects.

    This is a Stage-1 adapter only: it never calls a model or judge. It accepts
    M1 vertices/faces, V1 palette/run encodings, and typed A1 Gaussian rows.
    """
    if mode not in {"M1", "V1", "A1"}:
        raise ValueError("mode must be M1, V1, or A1")
    text = "".join(ch for ch in str(raw) if unicodedata.category(ch) != "Cf")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in generated output")
    obj = json.loads(text[start:end + 1])
    if isinstance(obj.get(mode), dict):
        obj = obj[mode]
    if mode == "M1":
        vertices = obj.get("vertices")
        faces = obj.get("faces")
        if not isinstance(vertices, list) or not isinstance(faces, list):
            raise ValueError("M1 requires vertices and faces arrays")
        triangles = []
        for f in faces:
            if not isinstance(f, list) or len(f) < 3:
                raise ValueError("M1 face must have at least three indices")
            triangles.extend([[int(f[0]), int(f[k]), int(f[k+1])] for k in range(1, len(f)-1)])
        out = {"vertices": vertices, "faces": triangles}
        colors = obj.get("colors")
        if isinstance(colors, list):
            if len(colors) == len(faces) and len(triangles) != len(faces):
                colors = [colors[i] for i, f in enumerate(faces) for _ in range(len(f)-2)]
            palette = {"iron":[53,61,67],"steel":[82,95,104],"edge":[164,176,180],
                       "oak":[135,75,50],"grain":[166,98,64],"brass":[161,132,78],
                       "leather":[83,35,41],"wrap":[115,52,58],"walnut":[111,78,55],
                       "charcoal_iron":[45,48,52],"red":[200,40,40],"blue":[40,80,220],
                       "gold":[255,200,0],"green":[55,145,91],"wood":[135,89,54],
                       "stone":[128,132,133],"gray":[128,132,133],"grey":[128,132,133]}
            def rgb(c):
                if isinstance(c, str):
                    if re.fullmatch(r"#[0-9a-fA-F]{6}", c):
                        c=[int(c[i:i+2],16) for i in (1,3,5)]
                    else:
                        c=palette.get(c.lower())
                    if c is None: raise ValueError("unmapped M1 color token")
                vals=[float(v) for v in c]
                if len(vals)!=3 or not all(math.isfinite(v) for v in vals): raise ValueError("invalid M1 RGB")
                if max(vals)<=1: vals=[v*255 for v in vals]
                if any(v<0 or v>255 for v in vals): raise ValueError("M1 RGB outside 0..255")
                return [int(round(v)) for v in vals]
            out["colors"] = [rgb(c) for c in colors]
        return out
    if mode == "V1":
        res = obj.get("resolution")
        palette = obj.get("palette", {})
        names={"iron":[53,61,67],"steel":[82,95,104],"edge":[164,176,180],"oak":[135,75,50],"grain":[166,98,64],"brass":[161,132,78],"leather":[83,35,41],"wrap":[115,52,58],"walnut":[111,78,55],"charcoal_iron":[45,48,52],"red":[200,40,40],"blue":[40,80,220],"gold":[255,200,0],"green":[55,145,91],"wood":[135,89,54],"stone":[128,132,133],"gray":[128,132,133],"grey":[128,132,133]}
        def color_value(c):
            if isinstance(c,int) and isinstance(palette,list) and 0<=c<len(palette):
                c=palette[c].get("rgb",palette[c]) if isinstance(palette[c],dict) else palette[c]
            if isinstance(c,str):
                if re.fullmatch(r"#[0-9a-fA-F]{6}",c):
                    c=[int(c[i:i+2],16) for i in (1,3,5)]
                else: c=palette.get(c,palette.get(c.lower(),names.get(c.lower()))) if isinstance(palette,dict) else names.get(c.lower())
            if c is None: raise ValueError("V1 color missing or unmapped")
            vals=[float(x) for x in c]
            if len(vals)!=3: raise ValueError("V1 RGB must have three channels")
            if max(vals)<=1: vals=[x*255 for x in vals]
            if any(x<0 or x>255 for x in vals): raise ValueError("V1 RGB out of range")
            return [int(round(x)) for x in vals]
        cells = []
        vox = obj.get("voxels")
        if isinstance(vox, dict):
            for y, runs in vox.items():
                for run in runs:
                    if len(run) != 5:
                        raise ValueError("V1 run must contain x0,x1,z0,z1,color")
                    x0, x1, z0, z1, key = run
                    color = color_value(key)
                    for x in range(int(x0), int(x1)+1):
                        for z in range(int(z0), int(z1)+1):
                            cells.append([x, int(y), z, *color])
        elif isinstance(vox, list):
            for v in vox:
                if isinstance(v, dict):
                    if "min" in v and "max" in v:
                        lo=list(map(int,v["min"]));hi=list(map(int,v["max"])); color=color_value(v.get("rgb",v.get("color")))
                        for x in range(lo[0],hi[0]+1):
                            for y in range(lo[1],hi[1]+1):
                                for z in range(lo[2],hi[2]+1): cells.append([x,y,z,*color])
                        continue
                    xyz = [v.get("x"), v.get("y"), v.get("z")]
                    c = v.get("rgb", v.get("color"))
                    if isinstance(c, str): c = palette.get(c, palette.get(c.lower(),names.get(c.lower())))
                    if c is None and all(k in v for k in ("r", "g", "b")): c = [v["r"], v["g"], v["b"]]
                    cells.append([*xyz, *color_value(c)])
                elif isinstance(v, list) and len(v) >= 6:
                    cells.append([*v[:3], *color_value(v[3:6])])
                elif isinstance(v, list) and len(v) == 4:
                    cells.append([*v[:3], *color_value(v[3])])
                else:
                    raise ValueError("unsupported V1 voxel row")
        elif isinstance(obj.get("occupied"), list):
            cells = obj["occupied"]
        elif isinstance(obj.get("occupied_voxels"),list):
            for part in obj["occupied_voxels"]:
                for run in part.get("runs",[]):
                    y=int(run["y"]); x0=int(run.get("x0",run.get("x")));x1=int(run.get("x1",x0));z0=int(run.get("z0",run.get("z")));z1=int(run.get("z1",z0));color=color_value(run.get("color",part.get("color")))
                    for x in range(x0,x1+1):
                        for z in range(z0,z1+1): cells.append([x,y,z,*color])
        else:
            raise ValueError("unsupported V1 voxel schema")
        if any(any(int(v[i]) < 0 for i in range(3)) for v in cells):
            cells = [[int(v[0])+int(res)//2, int(v[1])+int(res)//2, int(v[2])+int(res)//2, *v[3:]] for v in cells]
        return {"resolution": res, "occupied": cells}
    rows = obj.get("rows")
    if not isinstance(rows, list):
        raise ValueError("A1 requires rows")
    if rows and isinstance(rows[0], list) and len(rows[0]) == 13 and all(isinstance(x, (int, float)) for x in rows[0]):
        return {"rows": rows}
    normalized = []
    for row in rows:
        if isinstance(row, dict):
            center = row.get("center_xyz", row.get("center")); logs = row.get("log_scales_xyz", row.get("log_scales")); quat = row.get("quaternion_xyzw", row.get("quaternion")); color = row.get("rgb", row.get("color"))
        elif isinstance(row, list) and len(row) == 4:
            center, logs, quat, color = row
        else:
            raise ValueError("A1 typed row must be [center, log_scales, quaternion_xyzw, rgb]")
        if not all(isinstance(v, (list, tuple)) and len(v) == n for v, n in ((center,3),(logs,3),(quat,4),(color,3))):
            raise ValueError("A1 typed row fields have invalid lengths")
        center=[float(x) for x in center]; logs=[float(x) for x in logs]
        # Apply the same uniform scene normalization as the validated C2
        # importer so scale and aspect ratios remain invariant.
        extent=max(abs(center[i])+1.5*math.exp(logs[i]) for i in range(3))
        sf=min(1.0,1.4/max(extent,1e-9))
        center=[x*sf for x in center];logs=[x+math.log(sf) for x in logs]
        cc = [int(round(float(x)*100)) for x in center]
        sc = [int(round(4*(float(x)-math.log(0.001))/math.log(2))) for x in logs]
        # Convert xyzw to canonical wxyz codes.
        qwxyz = [quat[3], quat[0], quat[1], quat[2]]
        qn = math.sqrt(sum(float(x)*float(x) for x in qwxyz))
        if qn < 1e-9: raise ValueError("A1 zero quaternion")
        qc = [int(round(float(x)/qn*100)) for x in qwxyz]
        rgb = [int(round(float(x)*255 if max(map(float, color)) <= 1 else float(x))) for x in color]
        normalized.append(cc + sc + qc + rgb)
    return {"rows": normalized}


def preflight_json_output(raw, mode):
    """Return the normalized object and independent Stage-1 geometry check."""
    obj = adapt_generation_output(raw, mode)
    return obj, preflight(obj, mode)

def _gpt4o_profile():
    key=os.getenv("GPT4O_JUDGE_API_KEY")
    base=os.getenv("GPT4O_JUDGE_BASE_URL")
    if not key or not base: raise RuntimeError("Set GPT4O_JUDGE_API_KEY and GPT4O_JUDGE_BASE_URL for the optional visual judge")
    return key,base.rstrip("/")

def judge(item_id,obj,mode,rubric,cache_dir,dry_run=True):
    pf=preflight(obj,mode)
    out=Path(cache_dir);out.mkdir(parents=True,exist_ok=True);img=out/(item_id+".png");render_four_view(obj,mode,img)
    payload=prepare_gpt4o_judge_payload(item_id,obj,mode,rubric,img)
    if dry_run:return {"status":"DRY_RUN","preflight":pf.__dict__,"image":str(img),"request":payload}
    key,base=_gpt4o_profile();cache=out/(item_id+".judge.json")
    if cache.exists():return json.loads(cache.read_text(encoding="utf8"))
    messages=[{"role":"system","content":"You are a strict visual evaluator. Use only the rendered four views and rubric. Return a JSON object with integer c1..c5 in 0..2, total in 0..10, and brief_reason."},{"role":"user","content":[{"type":"text","text":rubric},{"type":"image_url","image_url":{"url":"data:image/png;base64,"+__import__('base64').b64encode(img.read_bytes()).decode("ascii")}}]}]
    body={"model":os.getenv("GPT4O_JUDGE_MODEL","gpt-4o-2024-11-20"),"temperature":0,"max_tokens":512,"response_format":{"type":"json_object"},"messages":messages}
    r=requests.post(base+"/chat/completions",headers={"Authorization":"Bearer "+key},json=body,timeout=(30,300));r.raise_for_status();data=r.json();raw=data["choices"][0]["message"]["content"];result=json.loads(raw)
    vals=[int(result[f"c{i}"]) for i in range(1,6)];total=sum(vals)
    if any(v not in (0,1,2) for v in vals) or int(result.get("total",total))!=total:raise ValueError("judge returned invalid rubric scores")
    result.update({"item_id":item_id,"judge_model":os.getenv("GPT4O_JUDGE_MODEL","gpt-4o-2024-11-20"),"api_calls":1,"usage":data.get("usage"),"created_at":time.time()});cache.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8");return result
