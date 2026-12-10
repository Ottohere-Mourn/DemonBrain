"""Portable E1/E3/E4 geometry scoring primitives."""
from collections import Counter
from typing import Any
import numpy as np
from .protocol import validate
from .surface import coverage_f1,directed_coverage,subset,region_mask,count,surface_measure,active_surface_coverage
from .metrics import identity_copy_detected


def _m1_face_rows(obj: dict) -> list[tuple[tuple, tuple]]:
    v = np.asarray(obj["vertices"], float); f = np.asarray(obj["faces"], int); c = np.asarray(obj["colors"], int)
    out = []
    for face, rgb in zip(f, c):
        tri = tuple(sorted(tuple(np.round(x, 8).tolist()) for x in v[face]))
        out.append((tri, tuple(map(int, rgb))))
    return out

def unit_counter(obj: dict, primitive: str) -> Counter:
    if primitive == "M1":
        return Counter(_m1_face_rows(obj))
    if primitive == "V1":
        return Counter(tuple(map(int, row)) for row in obj["occupied"])
    if primitive == "A1":
        return Counter(tuple(map(int, row)) for row in obj["rows"])
    raise ValueError(primitive)

def unit_geometry_key(unit: Any, primitive: str):
    if primitive == "M1": return unit[0]
    if primitive == "V1": return unit[:3]
    if primitive == "A1": return unit[:10]
    raise ValueError(primitive)

def f1_counters(a: Counter, b: Counter) -> float:
    na, nb = sum(a.values()), sum(b.values())
    if na == 0 and nb == 0: return 1.0
    if na == 0 or nb == 0: return 0.0
    common = sum((a & b).values())
    return 2.0 * common / (na + nb)

def preservation_metrics(submission,baseline,target,primitive,*,positive_progress_gate=False):
    from .surface import coverage_f1,directed_coverage,subset,region_mask,count,surface_measure
    from .metrics import identity_copy_detected
    base_loss=1-coverage_f1(baseline,target,primitive)
    pred_loss=1-coverage_f1(submission,target,primitive)
    progress=1. if pred_loss<1e-9 else (float(np.clip(1-pred_loss/base_loss,0,1)) if base_loss>1e-9 else 0.)
    static=subset(target,primitive,region_mask(target,baseline,primitive))
    preserved=directed_coverage(static,submission,primitive)
    active=subset(target,primitive,~region_mask(target,baseline,primitive))
    pred_active=subset(submission,primitive,~region_mask(submission,static,primitive))
    if count(active,primitive):
        from .surface import active_surface_coverage
        active_quality=active_surface_coverage(active,submission,static,primitive)['f1']
    else:
        removed=subset(baseline,primitive,~region_mask(baseline,target,primitive))
        if count(removed,primitive):
            floor=directed_coverage(removed,target,primitive)
            remaining=directed_coverage(removed,submission,primitive)
            residual=max((remaining-floor)/max(1-floor,1e-9),surface_measure(pred_active,primitive)/max(surface_measure(removed,primitive),1e-12))
            active_quality=float(np.clip(1-residual,0,1))
        else:active_quality=1.
    identity=bool(identity_copy_detected(submission,baseline))
    progress_factor=min(1.,progress/.5) if positive_progress_gate else 1.
    preservation_power=2 if positive_progress_gate else 1
    score=100*(.8*active_quality+.2*progress)*preserved**preservation_power*progress_factor
    if identity and base_loss>1e-9:score=0.
    return {'score':float(np.clip(score,0,100)),'edit_progress':progress,
            'non_edit_preservation_rate':preserved,'active_surface_quality':active_quality,'baseline_to_target_loss':base_loss,
            'prediction_to_target_loss':pred_loss,'identity_copy_detected':identity,
            'positive_progress_gate_factor':progress_factor,'static_preservation_power':preservation_power,
            'region_metric':'bidirectional world surface + RGB coverage; no index/row identity'}

def _m1_from_rows(rows: list[tuple[tuple, tuple]]) -> dict:
    vertices: list[tuple[float, float, float]] = []; index: dict[tuple, int] = {}; faces=[]; colors=[]
    for tri, rgb in rows:
        face=[]
        for xyz in tri:
            key=tuple(float(x) for x in xyz)
            if key not in index: index[key]=len(vertices);vertices.append(key)
            face.append(index[key])
        faces.append(face);colors.append(list(rgb))
    return validate({"vertices":vertices,"faces":faces,"colors":colors},"M1",role="output")

def _denoise_metrics(candidate:dict,clean:dict,corrupted:dict,primitive:str)->dict:
    if primitive=='M1':
        from .surface import directed_coverage,region_mask,subset,surface_measure
        from .metrics import identity_copy_detected
        noise=subset(corrupted,primitive,~region_mask(corrupted,clean,primitive))
        extra=subset(candidate,primitive,~region_mask(candidate,clean,primitive))
        precision=directed_coverage(candidate,clean,primitive);recall=directed_coverage(clean,candidate,primitive)
        f1=2*precision*recall/max(precision+recall,1e-30)
        remaining=max(directed_coverage(noise,candidate,primitive),surface_measure(extra,primitive)/max(surface_measure(noise,primitive),1e-12))
        removal=float(np.clip(1-remaining,0,1));identity=bool(identity_copy_detected(candidate,corrupted))
        score=0. if identity else 100*removal**1.6*f1*recall**3
        return {'score':float(np.clip(score,0,100)),'precision':precision,'recall':recall,'f1':f1,
                'main_body_preservation_rate':recall,'residual_noise_surface_ratio':float(remaining),
                'noise_removal_rate':removal,'identity_copy_detected':identity}
    gt=unit_counter(clean,primitive);pred=unit_counter(candidate,primitive)
    tp=sum((gt&pred).values());nclean=sum(gt.values());npred=sum(pred.values());fp=max(0,npred-tp)
    nnoise=max(1,sum(unit_counter(corrupted,primitive).values())-nclean)
    precision=tp/max(1,npred);recall=tp/max(1,nclean);f1=2*precision*recall/max(1e-30,precision+recall)
    removal=float(np.clip(1-fp/nnoise,0,1))
    # Body preservation is the essential denoising invariant: its cubic weight
    # makes a destructive radial crop fail even if it removes many artifacts.
    score=100*(removal**1.6)*f1*(recall**3)
    if pred==unit_counter(corrupted,primitive) and nnoise>0:score=0.0
    return {"score":float(np.clip(score,0,100)),"precision":precision,"recall":recall,"f1":f1,
            "main_body_preservation_rate":recall,"residual_noise_units":int(fp),"noise_removal_rate":removal,
            "identity_copy_detected":bool(candidate==corrupted and nnoise>0)}
