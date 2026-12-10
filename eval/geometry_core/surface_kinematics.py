"""RGB surface-defined motion regions and full SE(3) residual diagnostics.

Fitting here is diagnostic ONLY. Geometry scores always use unregistered world
coordinates. Unidentifiable/nonrigid correspondences never certify a pose.
"""
import math
import numpy as np
from . import metrics
from .surface import split_regions,directed_coverage,supports,count
from .protocol import decode_a1

def assignment(cost):
    """Square Hungarian assignment, dependency-free and deterministic."""
    cost=np.asarray(cost,float);n=len(cost)
    if cost.shape!=(n,n):raise ValueError('paired landmarks required')
    u=np.zeros(n+1);v=np.zeros(n+1);p=np.zeros(n+1,int);way=np.zeros(n+1,int)
    for i in range(1,n+1):
        p[0]=i;j0=0;mins=np.full(n+1,np.inf);used=np.zeros(n+1,bool)
        while True:
            used[j0]=True;i0=p[j0];cur=cost[i0-1]-u[i0]-v[1:]
            free=np.flatnonzero(~used[1:])+1;better=cur[free-1]<mins[free]
            js=free[better];mins[js]=cur[js-1];way[js]=j0
            j1=int(free[np.argmin(mins[free])]);delta=mins[j1]
            u[p[used]]+=delta;v[used]-=delta;mins[~used]-=delta;j0=j1
            if p[j0]==0:break
        while j0:
            j1=way[j0];p[j0]=p[j1];j0=j1
    out=np.empty(n,int)
    for j in range(1,n+1):out[p[j]-1]=j-1
    return out

def landmarks(obj,primitive):
    if primitive=='M1':return np.unique(np.round(np.asarray(obj['vertices'])[np.unique(obj['faces'])],4),axis=0)
    if primitive=='A1':return decode_a1(obj)[0]
    return supports(obj,primitive)[0]

def pose(reference,predicted,primitive,trace):
    if not count(reference,primitive) or not count(predicted,primitive):return {'pose_valid':False,'pose_status':'EMPTY_MOVING_REGION'}
    from .kinematic_metrics import _geometry,_units
    geo=_geometry(_units(reference,primitive),_units(predicted,primitive),primitive)
    out={'moving_part_chamfer':geo['geometry'],'moving_part_color_chamfer':geo['color']}
    # A continuous surface equality certificate permits any equivalent tessellation.
    equal=directed_coverage(reference,predicted,primitive)>=.9999 and directed_coverage(predicted,reference,primitive)>=.9999
    if equal:
        return {**out,'pose_valid':True,'pose_status':'BIDIRECTIONAL_SURFACE_EQUIVALENCE',
                'angular_error_deg':0.,'hinge_translation_error':0.,'rigid_fit_residual':0.,'centroid_translation_error':0.}
    a=landmarks(reference,primitive);b=landmarks(predicted,primitive)
    if len(a)!=len(b) or len(a)<3:return {**out,'pose_valid':False,'pose_status':'UNIDENTIFIABLE_CORRESPONDENCE'}
    # Bound assignment cost without selecting according to input row order.
    ia=np.lexsort(a.T[::-1]);ib=np.lexsort(b.T[::-1]);a=a[ia];b=b[ib]
    if len(a)>160:
        indices=np.linspace(0,len(a)-1,160,dtype=int);a=a[indices];b=b[indices]
    da=np.sort(np.linalg.norm(a[:,None]-a[None],axis=2),axis=1)
    db=np.sort(np.linalg.norm(b[:,None]-b[None],axis=2),axis=1)
    cost=np.sqrt(np.maximum(0,(np.sum(da*da,1)[:,None]+np.sum(db*db,1)[None]-2*da@db.T)/len(a)))
    seeds=[None,assignment(cost)];fits=[]
    for seed in seeds:
        R=np.eye(3);t=b.mean(0)-a.mean(0)
        if seed is not None:
            try:R=metrics.kabsch_rotation(a,b[seed]);t=b[seed].mean(0)-R@a.mean(0)
            except ValueError:continue
        previous=None
        for _ in range(12):
            matched=assignment(np.sum((a[:,None]@R.T+t-b[None])**2,axis=2))
            try:R=metrics.kabsch_rotation(a,b[matched]);t=b[matched].mean(0)-R@a.mean(0)
            except ValueError:break
            if previous is not None and np.array_equal(previous,matched):break
            previous=matched
        residual=float(np.sqrt(np.mean(np.sum((a@R.T+t-b[matched])**2,1))))
        fits.append((residual,R,t,matched))
    if not fits:return {**out,'pose_valid':False,'pose_status':'DEGENERATE_CORRESPONDENCE'}
    residual,R,t,matched=min(fits,key=lambda x:x[0]);key=next((k for k in ('p0_world','p0_after_scale_and_preorientation') if k in trace),None)
    if key is None:return {**out,'pose_valid':False,'pose_status':'NO_WORLD_HINGE'}
    anchor=np.asarray(trace[key],float);shift=float(np.linalg.norm(R@anchor+t-anchor))
    angle=metrics.angular_error_deg(R,np.eye(3));valid=residual<=({'M1':.002,'V1':1e-6,'A1':.02}[primitive])
    # Center fits alone do not prove A1 orientation/covariance preservation.
    if primitive=='A1':
        from .transforms import quaternion_matrix
        _,sa,qa,_=decode_a1(reference);_,sb,qb,_=decode_a1(predicted)
        if len(sa)<=160:
            ca=np.array([quaternion_matrix(q)@np.diag(s*s)@quaternion_matrix(q).T for s,q in zip(sa,qa)])[ia]
            cb=np.array([quaternion_matrix(q)@np.diag(s*s)@quaternion_matrix(q).T for s,q in zip(sb,qb)])[ib][matched]
            cov=float(np.median([np.linalg.norm(R@x@R.T-y)/max(np.linalg.norm(x),1e-12) for x,y in zip(ca,cb)]))
            out['covariance_relative_residual']=cov;valid &= cov<=.12
        else:valid=False;out['covariance_status']='DENSE_AMBIGUOUS_ORIENTATION_NOT_CERTIFIED'
    return {**out,'pose_valid':bool(valid),'pose_status':'FULL_SE3_FIT' if valid else 'NONRIGID_OR_AMBIGUOUS',
            'angular_error_deg':angle,'hinge_translation_error':shift,'rigid_fit_residual':residual,
            'centroid_translation_error':float(np.linalg.norm(b.mean(0)-a.mean(0))),
            'residual_rotation':R.tolist(),'residual_translation':t.tolist(),'hinge_anchor_key':key}

def supplemental(bundle,pred):
    from .kinematic_metrics import _canonical,_angle,_units
    q=bundle['question'];gt=bundle['ground_truth'];p=q['output_primitive']
    source=_canonical(q['input_blocks'][0]['data'],p);target=_canonical(gt['target'],p);pred=_canonical(pred,p)
    if p=='V1' and len({source['resolution'],target['resolution'],pred['resolution']})!=1:
        return {'kinematic_metrics_status':'RESOLUTION_MISMATCH','angular_error_status':'RESOLUTION_MISMATCH','angular_error_deg':None}
    static,active,pactive=split_regions(source,target,pred,p)
    pres=directed_coverage(static,pred,p)
    result={'static_exact_preservation_rate':pres,'static_reference_units':count(static,p),
            'moving_reference_units':count(active,p),'moving_predicted_units':count(pactive,p),
            'static_region_method':'spatial surface coverage + RGB; no index identities',
            'moving_part_chamfer':None,'moving_part_color_chamfer':None}
    # Preserve documented diagnostics for readers of previous result schemas.
    legacy=_angle(_units(active,p),_units(pactive,p),p,gt.get('derivation_trace',{}))
    result.update(legacy)
    if count(static,p):
        if pres>=.9999:base_gap=0.
        elif p=='M1':
            from .surface import sample_mesh_surface,nearest_surface
            x,c=sample_mesh_surface(static,256);base_gap=float(nearest_surface(x,pred,c)[0].mean())
        else:base_gap=float(metrics.nearest_neighbors(supports(static,p)[0],supports(pred,p)[0])[0].mean())
    else:base_gap=0.
    result['static_base_chamfer']=base_gap
    if q['item_id'].startswith('T2'):
        measured=pose(active,pactive,p,gt.get('derivation_trace',{}))
        if p=='M1':
            from .surface import active_surface_coverage
            coverage=active_surface_coverage(active,pred,static,p)
            result['active_point_coverage']=coverage
            # Surface-equivalent retessellations need no vertex correspondence.
            # Permit <=0.5% quadrature boundary/color uncertainty, but only with
            # a separate tight world-space distance/RGB certificate. This is
            # not ICP registration; translated or wrongly rotated parts fail.
            if coverage['f1']>=.995 and coverage['geometry'] is not None and coverage['geometry']<=.0003 and coverage['color']<=.002:
                measured.update(pose_valid=True,pose_status='BIDIRECTIONAL_SPATIAL_SURFACE_EQUIVALENCE',
                                angular_error_deg=0.,hinge_translation_error=0.,rigid_fit_residual=0.,centroid_translation_error=0.)
            if coverage['geometry'] is not None:
                measured['moving_part_chamfer']=coverage['geometry'];measured['moving_part_color_chamfer']=coverage['color']
        # Legacy angles can remain diagnostic when a full hinge anchor is absent;
        # they NEVER satisfy the new full-SE3 pose gate.
        result.update(measured)
        if measured.get('pose_valid'):result['angular_error_status']='PREDICTION_DERIVED_KABSCH'
    else:
        from .kinematic_metrics import _geometry,_units
        g=_geometry(_units(active,p),_units(pactive,p),p)
        result.update(moving_part_chamfer=g['geometry'],moving_part_color_chamfer=g['color'],angular_error_deg=None,
                      angular_error_status='MULTIPART_SURFACE_TARGET_CHECK_NO_FABRICATED_GLOBAL_ANGLE')
    return result

def score_hinge(bundle,pred,measured=None):
    from .kinematic_metrics import _canonical
    q=bundle['question'];p=q['output_primitive'];m=supplemental(bundle,pred)
    s=m['static_exact_preservation_rate'];g=m.get('moving_part_chamfer');c=m.get('moving_part_color_chamfer')
    valid=m.get('pose_valid',False);angle=m.get('angular_error_deg',180.);shift=m.get('hinge_translation_error',4.);res=m.get('rigid_fit_residual',4.)
    geometry=math.exp(-(g or 0)/.03) if g is not None else 0.
    pose_quality=math.exp(-(angle/15)**2-(shift/.06)**2-(res/.03)**2) if valid else 0.
    color=math.exp(-(c or 0)/.20) if c is not None else 0.
    silhouette=(measured or {}).get('six_view_iou',0.)
    score=100*s*s*(.50*geometry+.30*pose_quality+.15*color+.05*silhouette)
    pose_ok=bool(valid and angle<=5 and shift<=.02 and res<=.02 and g is not None and g<=.02)
    if not pose_ok:score=min(score,25.)
    identity=metrics.identity_copy_detected(pred,_canonical(q['input_blocks'][0]['data'],p))
    if identity:score=0.
    return {**m,'score':float(score),'pose_hard_pass':pose_ok,'identity_copy_detected':identity,
            'formula':'100 * static_surface_coverage^2 * (0.50 moving_surface + 0.30 full_SE3_pose + 0.15 moving_RGB + 0.05 silhouette); invalid/wrong pose cap25; copy0'}
