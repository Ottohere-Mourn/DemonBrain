"""Portable deterministic T geometry scorer. No asset authoring or network clients."""
import copy, math
from collections import Counter
from types import SimpleNamespace
import numpy as np
from .protocol import validate, decode_a1, make_a1, parse, voxel_centers
from .transforms import axis_angle, transform_a1, transform_mesh, quaternion_matrix
from .metrics import (six_view_iou, foreground_psnr, nearest_neighbors, voxel_iou,
                      sample_mesh_surface, identity_copy_detected, nearest_color_neighbors)
from .rendering import render_views
from .surface import directed_coverage
from . import metrics


def _point_cloud(obj, primitive, count=512):
    if primitive=='M1':
        pts,rgb=sample_mesh_surface(obj,count=1024,seed=20261203)
    elif primitive=='V1':
        from .protocol import voxel_centers
        rows=np.asarray(obj['occupied'],int)
        pts=voxel_centers(rows[:,:3],obj['resolution']);rgb=rows[:,3:]
    elif primitive=='A1':
        p,s,q,c=decode_a1(obj)
        dirs=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],[0,0,0]],float)
        cloud=[];colors=[]
        for mu,sigma,quat,color in zip(p,s,q,c):
            R=quaternion_matrix(quat)
            cloud.extend([mu+1.5*R@(sigma*d) for d in dirs])
            colors.extend([color]*len(dirs))
        pts=np.asarray(cloud,float);rgb=np.asarray(colors,float)
    else:raise ValueError('unknown primitive')
    pts=np.asarray(pts,float);rgb=np.asarray(rgb,float)
    # Permutation-invariant deterministic subset bounds the quadratic NN work.
    order=np.lexsort((rgb[:,2],rgb[:,1],rgb[:,0],pts[:,2],pts[:,1],pts[:,0]))
    if len(order)>count:order=order[np.linspace(0,len(order)-1,count,dtype=int)]
    return pts[order],rgb[order]

def _metric_pair(pred,truth,primitive):
    pi,mi=render_views(pred,primitive,size=128,extent=4.2)
    ti,mt=render_views(truth,primitive,size=128,extent=4.2)
    sil=six_view_iou(mi,mt)['mean']
    psnr=float(np.mean([foreground_psnr(a,b,ma,mb) for a,b,ma,mb in zip(pi,ti,mi,mt)]))
    pp,pc=_point_cloud(pred,primitive);tp,tc=_point_cloud(truth,primitive)
    from .metrics import nearest_color_neighbors
    dpt,it=nearest_color_neighbors(pp,tp,pc,tc);dtp,ip=nearest_color_neighbors(tp,pp,tc,pc)
    chamfer=float((dpt.mean()+dtp.mean())/4.0) # world diameter is 2; symmetric mean over two directions
    cp=np.asarray(pc,float)/255.;ct=np.asarray(tc,float)/255.
    rgb=float((np.linalg.norm(cp-ct[it],axis=1).mean()+np.linalg.norm(ct-cp[ip],axis=1).mean())/(2*np.sqrt(3)))
    if primitive=='M1':
        from .metrics import surface_chamfer
        surface=surface_chamfer(pred,truth,samples=1024)
        chamfer=surface['geometry']/2.;rgb=surface['color']
    viou=float(voxel_iou(pred,truth)) if primitive=='V1' else None
    geom_sim=float(np.exp(-chamfer/.06))
    rgb_sim=float(np.exp(-rgb/.20))
    psnr_sim=float(np.clip(psnr/45.,0,1))
    structural=viou if viou is not None else geom_sim
    return {'six_view_iou':float(sil),'foreground_psnr_db':psnr,'bidirectional_geometry_chamfer':chamfer,
            'bidirectional_rgb_chamfer':rgb,'V1IoU':viou,'geometry_similarity':geom_sim,
            'rgb_similarity':rgb_sim,'psnr_similarity':psnr_sim,'structural_similarity':float(structural)}

def _is_flat_or_empty(obj,primitive):
    if primitive=='M1':
        v=np.asarray(obj.get('vertices',[]),float);f=np.asarray(obj.get('faces',[]),int)
        if not len(v) or not len(f):return True
        sv=np.linalg.svd(v-v.mean(0),compute_uv=False)
        return len(sv)<3 or sv[0]<=1e-12 or sv[-1]/sv[0]<1e-7
    if primitive=='V1':
        rows=np.asarray(obj.get('occupied',[]),int)
        if len(rows)<4:return True
        p=rows[:,:3].astype(float);w=np.linalg.eigvalsh(np.cov(p.T))
        return w[-1]<=1e-12 or w[0]/w[-1]<1e-7
    rows=np.asarray(obj.get('rows',[]),int)
    if not len(rows):return True
    p,s,_,_=decode_a1({'rows':rows.tolist()})
    if len(p)<4:return True
    sv=np.linalg.svd(p-p.mean(0),compute_uv=False)
    span=max(float(np.linalg.norm(np.ptp(p,axis=0))),1e-12)
    thin=float(np.median(np.min(s,axis=1)))
    return (sv[-1]/max(sv[0],1e-12)<1e-7 and thin/span<.01)

def _static_recall(candidate,primitive,static_ref):
    from .surface import directed_coverage
    return 1. if static_ref is None else directed_coverage(static_ref,candidate,primitive)

def evaluate_submission(ctx,submission):
    """Robust hidden-target evaluator. Malformed/empty/flat candidates return 0 internally."""
    primitive=ctx.target_primitive;truth=ctx.target_obj
    details={'caught_exception':None}
    try:
        # Any explicit malformed triangle table is rejected, including irrelevant extra fields.
        if isinstance(submission,dict) and 'faces' in submission:
            fv=np.asarray(submission['faces'])
            vv=np.asarray(submission.get('vertices',[]))
            if fv.ndim!=2 or fv.shape[1]!=3 or not np.issubdtype(fv.dtype,np.integer) or (len(fv) and (fv.min()<0 or fv.max()>=len(vv))):
                details.update({'rejected':'bad_face_indices','score':0.});ctx.metrics['last_eval']=details;return 0.
        is_move_task=ctx.question['category_code'].split('_')[0] in ('T2','T3') and ctx.input_primitive==primitive
        if is_move_task and identity_copy_detected(submission,ctx.input_obj):
            # Input-budget identity copies remain measurable even when the exact same encoding
            # exceeds a stricter output budget (e.g. an unwelded M1 mesh).
            obj=validate(submission,primitive,role='input')
            metrics=_metric_pair(obj,truth,primitive)
            preservation=_static_recall(obj,primitive,ctx.static_ref)
            score=(30*metrics['six_view_iou']+25*metrics['geometry_similarity']+
                   15*metrics['rgb_similarity']+10*metrics['psnr_similarity']+
                   10*metrics['structural_similarity']+10*preservation)
            details.update(metrics);details.update({'exact_static_recall':preservation,'identity_copy_detected':True,
                                                    'score':0.0})
            ctx.metrics['last_eval']=details
            return details['score']
        obj=validate(submission,primitive,role='output')
        if _is_flat_or_empty(obj,primitive):
            details.update({'rejected':'empty_or_flat_geometry','score':0.});ctx.metrics['last_eval']=details;return 0.
        metrics=_metric_pair(obj,truth,primitive)
        preservation=_static_recall(obj,primitive,ctx.static_ref)
        if ctx.question['category_code'].startswith('T1_'):
            preservation=float(.5*metrics['geometry_similarity']+.5*metrics['rgb_similarity'])
        score=(30*metrics['six_view_iou']+25*metrics['geometry_similarity']+
               15*metrics['rgb_similarity']+10*metrics['psnr_similarity']+
               10*metrics['structural_similarity']+10*preservation)
        # Identity is evaluated from geometric/content equivalence to the actual input,
        # not from an adversary case name.
        is_identity=False
        if ctx.input_primitive==primitive and ctx.question['category_code'].split('_')[0] in ('T2','T3'):
            is_identity=bool(identity_copy_detected(obj,ctx.input_obj))
            if is_identity:score=0.0
        if is_move_task:
            bundle={'question':ctx.question,'ground_truth':ctx.truth}
            from .kinematic_metrics import supplemental_metrics,score_hinge
            if ctx.question['category_code'].startswith('T2'):
                hinge=score_hinge(bundle,obj,metrics);score=hinge['score'];details.update(hinge)
            else:
                from .pillar_e import preservation_metrics
                edit=preservation_metrics(obj,ctx.input_obj,truth,primitive)
                score=min(score,edit['score']);details.update(edit)
                details.update(supplemental_metrics(bundle,obj))
        details.update(metrics);details.update({'exact_static_recall':preservation,'identity_copy_detected':is_identity,
                                                'score':float(np.clip(score,0,100))})
        ctx.metrics['last_eval']=details
        return details['score']
    except Exception as e:
        details.update({'caught_exception':type(e).__name__+': '+str(e),'score':0.})
        ctx.metrics['last_eval']=details
        return 0.
