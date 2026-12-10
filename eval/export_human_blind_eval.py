#!/usr/bin/env python3
"""Export anonymized local four-view candidate renderings for human scoring."""
import argparse,sys,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from eval.geometry_core.protocol import parse
from eval.scorers.g_renderer import render_four_view

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--predictions',type=Path,required=True);ap.add_argument('--rubrics',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);a=ap.parse_args();rows=[json.loads(x) for x in a.predictions.read_text(encoding='utf8').splitlines() if x.strip()];rub={x['item_id']:x for x in (json.loads(s) for s in a.rubrics.read_text(encoding='utf8').splitlines())};a.out.mkdir(parents=True,exist_ok=True);cards=[]
    for x in rows:
        iid=x['item_id'];mode=x.get('mode') or iid.rsplit('_',1)[-1];raw=x.get('visible_answer',x.get('raw_response',''))
        try:obj=parse(raw,mode,role='output');alias='case-'+hashlib.sha256(iid.encode()).hexdigest()[:10];img=alias+'.png';render_four_view(obj,mode,a.out/img);source=x.get('rubric_source') or x.get('source_item_id') or iid;rubric=rub.get(source,{}).get('rubric','')
        except Exception as e:continue
        cards.append({'alias':alias,'img':img,'rubric':rubric})
    html=['<!doctype html><meta charset="utf-8"><title>Blind Geometry Review</title><style>body{font:15px system-ui;background:#111;color:#eee;margin:24px}.c{border:1px solid #444;padding:16px;margin:16px 0;max-width:900px}img{width:640px;max-width:100%}textarea{width:98%;height:70px;background:#222;color:white}</style><h1>Anonymous 3D Candidate Review</h1>']
    for c in cards:html.append(f"<section class='c'><h2>{c['alias']}</h2><img src='{c['img']}'><pre>{c['rubric']}</pre><label>Score (0–10) <input type='number' min='0' max='10'></label><textarea placeholder='Notes'></textarea></section>")
    (a.out/'index.html').write_text('\n'.join(html),encoding='utf8');print(json.dumps({'rendered':len(cards),'index':str(a.out/'index.html')}))
if __name__=='__main__':main()
