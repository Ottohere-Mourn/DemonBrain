"""Prediction-derived T2/T3 diagnostics. No oracle pose certificate is a score.

The unchanged region is the multiset intersection of input and target primitive
units (including RGB). This cannot label a moving hinge-axis unit that happens
not to move. Mesh metrics integrate sampled surfaces; they are not analytic
surface integrals. Ambiguous correspondences never produce a fabricated angle.
"""
from collections import Counter
import numpy as np
from . import metrics
from .protocol import decode_a1, parse, voxel_centers
from .transforms import quaternion_matrix


def _canonical(obj, primitive):
    obj=parse(obj, primitive, role='input', composite=True) if isinstance(obj, str) else obj
    if primitive=='M1':
        # M1 v2 wire coordinates are 1e-4 integers; source input_blocks may
        # retain pre-serialization float precision whereas GT is wire-quantized.
        obj={**obj,'vertices':(np.rint(np.asarray(obj['vertices'])*10000)/10000).tolist()}
    return obj


def _units(obj, primitive):
    key={'M1':'faces','A1':'rows','V1':'occupied'}[primitive]
    if not obj.get(key):return []
    if primitive == 'M1':
        v=np.asarray(obj['vertices'],float)
        return [(v[f],np.asarray(c,int)) for f,c in zip(obj['faces'],obj['colors'])]
    if primitive == 'A1':
        p,s,q,c=decode_a1(obj)
        return [(p[i], quaternion_matrix(q[i])@np.diag(s[i]**2)@quaternion_matrix(q[i]).T, c[i]) for i in range(len(p))]
    n=obj['resolution']
    return [(np.asarray(x[:3],int),np.asarray(x[3:6],int),n) for x in obj['occupied']]


def _key(unit, primitive):
    if primitive == 'M1':
        tri,c=unit
        return (tuple(sorted(tuple(np.round(p,9)) for p in tri)),tuple(c))
    if primitive == 'A1':
        p,cov,c=unit
        return (tuple(np.round(p,9)),tuple(np.round(cov.ravel(),10)),tuple(c))
    p,c,n=unit
    return (tuple(p),tuple(c),n)


def _split(units, keys, primitive):
    remain=keys.copy();static=[];moving=[]
    for unit in units:
        key=_key(unit,primitive)
        if remain[key]>0:
            static.append(unit);remain[key]-=1
        else: moving.append(unit)
    return static,moving


def _mesh(units):
    return {'vertices':np.concatenate([u[0] for u in units]).tolist(),
            'faces':np.arange(len(units)*3).reshape(-1,3).tolist(),
            'colors':[np.asarray(u[1],int).tolist() for u in units]}


def _cloud(units, primitive):
    if not units: return np.empty((0,3)),np.empty((0,3))
    if primitive == 'M1':
        # Fixed support on continuous triangles, independent of vertex indices.
        p=[];c=[]
        for tri,rgb in units:
            p.extend([*tri,tri.mean(0)]);c.extend([rgb]*4)
        return np.asarray(p),np.asarray(c)
    if primitive == 'V1':
        n=units[0][2]
        return voxel_centers(np.asarray([u[0] for u in units]),n),np.asarray([u[1] for u in units])
    directions=np.concatenate([np.eye(3),-np.eye(3),np.asarray([[i,j,k] for i in (-1,1) for j in (-1,1) for k in (-1,1)])/np.sqrt(3)])
    p=[];c=[]
    for center,cov,rgb in units:
        # Covariance-derived finite ellipsoid support, not center-only scoring.
        values,vectors=np.linalg.eigh(cov)
        support=center+1.5*(directions*np.sqrt(np.maximum(values,0)))@vectors.T
        p.extend(support);c.extend([rgb]*len(support))
    return np.asarray(p),np.asarray(c)


def _geometry(reference, predicted, primitive):
    if not reference or not predicted:
        return {'geometry':None,'color':None,'status':'EMPTY_REGION'}
    if Counter(_key(u,primitive) for u in reference)==Counter(_key(u,primitive) for u in predicted):
        return {'geometry':0.0,'color':0.0,'status':'EXACT_UNIT_MULTISET'}
    if primitive == 'M1':
        result=metrics.surface_chamfer(_mesh(reference),_mesh(predicted),samples=256)
        result['status']='SAMPLED_CONTINUOUS_SURFACE'
        return result
    p,c=_cloud(reference,primitive);q,d=_cloud(predicted,primitive)
    result=metrics.color_chamfer(p,q,c,d)
    result['status']='VOXEL_CENTERS' if primitive=='V1' else 'FINITE_ELLIPSOID_SURFACE_SUPPORT'
    return result


def _landmarks(units, primitive):
    if primitive=='M1':
        return np.unique(np.round(np.concatenate([u[0] for u in units]),9),axis=0)
    if primitive=='V1': return _cloud(units,primitive)[0]
    return np.asarray([u[0] for u in units])


def _angle(reference,predicted,primitive,trace):
    sym=trace.get('measured_component_symmetry',[])
    is_so2=any('SO2' in str(s.get('symmetry_measurement',{}).get('sampled_equivalence_class','')) for s in sym)
    groups=trace.get('active_groups',[])
    if len(groups)>1 or len(trace.get('active_row_counts',[]))>1:
        return {'angular_error_deg':None,'angular_error_status':'MULTI_PART_NO_UNIQUE_CORRESPONDENCE'}
    if not reference or not predicted:
        return {'angular_error_deg':None,'angular_error_status':'EMPTY_MOVING_REGION'}
    a=_landmarks(reference,primitive);b=_landmarks(predicted,primitive)
    if is_so2:
        def axis(x):
            if len(x)<3:return None
            _,s,vt=np.linalg.svd(x-x.mean(0),full_matrices=False)
            if len(s)<3:return None
            gaps=[abs(s[0]-s[1]),abs(s[1]-s[2])]
            # Axis is unique only when one eigenvalue separates a repeated pair.
            idx=0 if gaps[0]>gaps[1] else 2
            if max(gaps)<max(s[0],1e-12)*1e-5: return None
            return vt[idx]
        aa=axis(a);bb=axis(b)
        err=None if aa is None or bb is None else float(np.degrees(np.arccos(np.clip(abs(aa@bb),0,1))))
        return {'angular_error_deg':None,'angular_error_status':'SYMMETRY_AWARE_AXIS_ONLY',
                'principal_axis_error_deg':err,'symmetry_note':'Finite sampled SO2-like certificate; self-spin is not penalized. Undirected PCA axis only.'}
    if len(a)!=len(b) or len(a)<3:
        return {'angular_error_deg':None,'angular_error_status':'CARDINALITY_OR_NONRIGID_MISMATCH'}
    # Sorted full pairwise-distance signatures are rigid invariants. Matching is
    # independent of input row order. Repeated/symmetric signatures are rejected.
    da=np.sort(np.linalg.norm(a[:,None]-a[None],axis=2),axis=1)
    db=np.sort(np.linalg.norm(b[:,None]-b[None],axis=2),axis=1)
    distance=np.sqrt(np.maximum(0,(np.sum(da*da,axis=1)[:,None]+np.sum(db*db,axis=1)[None,:]-2*da@db.T)/len(a)))
    candidates=np.argsort(distance,axis=1)
    scale=max(float(np.ptp(a,axis=0).max()),1e-6)
    tolerance=max(1e-7,0.025 if primitive=='A1' else (0.00025 if primitive=='M1' else 1e-6))
    pairs=[]
    for i,order in enumerate(candidates):
        j=int(order[0]);best=distance[i,j];second=distance[i,order[1]]
        if best<=tolerance and second-best>max(tolerance*.2,scale*1e-6) and np.argmin(distance[:,j])==i:
            pairs.append((i,j))
    if len(pairs)<3 or len(pairs)<len(a)*.25:
        return {'angular_error_deg':None,'angular_error_status':'AMBIGUOUS_CORRESPONDENCE','reliable_pairs':len(pairs)}
    aa=a[[i for i,j in pairs]];bb=b[[j for i,j in pairs]]
    try: rotation=metrics.kabsch_rotation(aa,bb)
    except ValueError:
        return {'angular_error_deg':None,'angular_error_status':'DEGENERATE_CORRESPONDENCE'}
    if primitive=='A1':
        # Centers alone cannot certify an ellipsoid rigid pose: covariance
        # must undergo the same fitted rotation (allowing wire quantization).
        for i,j in pairs:
            expected=rotation@reference[i][1]@rotation.T
            relative=float(np.linalg.norm(expected-predicted[j][1])/max(np.linalg.norm(expected),1e-12))
            if relative>.12:
                return {'angular_error_deg':None,'angular_error_status':'NON_RIGID_ELLIPSOID_COVARIANCE','covariance_relative_residual':relative}
    fitted=(a-a.mean(0))@rotation.T+b.mean(0)
    residual=metrics.chamfer(fitted,b)
    if residual>tolerance*2:
        return {'angular_error_deg':None,'angular_error_status':'NON_RIGID_RESIDUAL','rigid_fit_residual':residual}
    return {'angular_error_deg':metrics.angular_error_deg(rotation,np.eye(3)),
            'angular_error_status':'PREDICTION_DERIVED_KABSCH','reliable_pairs':len(pairs),'rigid_fit_residual':residual}


def supplemental_metrics(bundle, pred):
    """Return JSON-safe real model diagnostics for T2/T3; no score fabrication.

    Exact static preservation is RGB-aware and order/index invariant. Moving
    geometry includes all unmatched prediction units (including spurious ones).
    An unavailable/ambiguous angular diagnostic is None with an explicit status.
    """
    question=bundle['question'];ground=bundle['ground_truth']
    item=question.get('item_id','')
    if not item.startswith(('T2_','T3_')): return {}
    primitive=question['output_primitive']
    blocks=question.get('input_blocks',[])
    if not blocks: return {'kinematic_metrics_status':'NO_SOURCE_INPUT'}
    source=_canonical(blocks[0]['data'],primitive)
    target=_canonical(ground['target'],primitive);pred=_canonical(pred,primitive)
    if primitive=='V1' and len({source['resolution'],target['resolution'],pred['resolution']})>1:
        return {'kinematic_metrics_status':'RESOLUTION_MISMATCH','static_base_chamfer':None,'moving_part_chamfer':None,'angular_error_deg':None,'angular_error_status':'RESOLUTION_MISMATCH'}
    su,tu,pu=(_units(x,primitive) for x in (source,target,pred))
    common=Counter(_key(u,primitive) for u in su)&Counter(_key(u,primitive) for u in tu)
    static,target_active=_split(tu,common,primitive)
    pred_static,pred_active=_split(pu,common,primitive)
    preservation=len(pred_static)/len(static) if static else None
    moving=_geometry(target_active,pred_active,primitive)
    # Reference-static to ALL predicted geometry: lost exact tessellation need
    # not imply lost geometry. Coverage is directed, not a symmetric part score.
    coverage=None
    if static and pu:
        if preservation==1: coverage=0.0
        elif primitive=='M1':
            points,_=metrics.sample_mesh_surface(_mesh(static),128)
            triangles=np.asarray(_mesh(pu)['vertices']).reshape(-1,3,3)
            coverage=float(np.mean([min(metrics.point_triangle_distance(p,t) for t in triangles) for p in points]))
        else:
            p,_=_cloud(static,primitive);q,_=_cloud(pu,primitive)
            coverage=float(metrics.nearest_neighbors(p,q)[0].mean())
    result={'kinematic_metrics_status':'PREDICTION_DERIVED',
        'static_region_method':'input/target RGB-aware unit multiset intersection; unchanged hinge units may also be included',
        'static_reference_units':len(static),'moving_reference_units':len(target_active),
        'moving_predicted_units':len(pred_active),'static_exact_preservation_rate':preservation,
        'static_base_chamfer':coverage,'static_base_chamfer_method':'directed reference-static to complete prediction surface/finite support coverage',
        'moving_part_chamfer':moving['geometry'],'moving_part_color_chamfer':moving['color'],
        'moving_part_metric_status':moving['status']}
    result.update(_angle(target_active,pred_active,primitive,ground.get('derivation_trace',{})))
    return result





# v2.1 production entry points; older helpers retained for provenance readers.
from .surface_kinematics import supplemental as supplemental_metrics, score_hinge

