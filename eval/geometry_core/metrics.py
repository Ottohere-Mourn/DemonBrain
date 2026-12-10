"""Deterministic world-frame metrics; no registration hidden inside scores.

Collision certificates are conservative: finite pose grids are NOT proofs over
all SE(3). An uncertain continuous segment must never count as collision-free.
No scipy/rtree dependency; exact triangle distances (within float64 arithmetic).
"""
from __future__ import annotations
import itertools
import math
import numpy as np
from .transforms import axis_angle,check_rotation,transform_points

def silhouette_iou(a,b):
    a=np.asarray(a,bool);b=np.asarray(b,bool)
    if a.shape!=b.shape: raise ValueError('mask shape mismatch')
    union=np.logical_or(a,b).sum()
    return float(np.logical_and(a,b).sum()/union) if union else 1.

def six_view_iou(a,b):
    if len(a)!=6 or len(b)!=6: raise ValueError('exactly six masks')
    values=[silhouette_iou(x,y) for x,y in zip(a,b)]
    return {'mean':float(np.mean(values)),'views':values,'registered':False}

def foreground_psnr(a,b,mask_a,mask_b):
    a=np.asarray(a,float);b=np.asarray(b,float);m=np.asarray(mask_a,bool)|np.asarray(mask_b,bool)
    if a.shape!=b.shape or m.shape!=a.shape[:2]: raise ValueError('image/mask shape')
    if not m.any(): return 100.
    mse=float(np.mean((a[m]-b[m])**2))
    return 100. if mse<1e-16 else float(10*np.log10(255**2/mse))

def nearest_neighbors(a,b,chunk=256):
    a=np.asarray(a,float);b=np.asarray(b,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=b.shape[1] or not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all(): raise ValueError('finite nonempty point sets required')
    ds=[];ids=[]
    for start in range(0,len(a),chunk):
        d=np.sum((a[start:start+chunk,None]-b[None])**2,axis=2);i=np.argmin(d,axis=1)
        ds.extend(np.sqrt(d[np.arange(len(i)),i]));ids.extend(i)
    return np.array(ds),np.array(ids)

def chamfer(a,b,*,normalizer=1.):
    if normalizer<=0: raise ValueError('normalizer must be positive')
    ab,_=nearest_neighbors(a,b);ba,_=nearest_neighbors(b,a)
    return float((ab.mean()+ba.mean())/(2*normalizer))

def color_chamfer(a,b,colors_a,colors_b,*,normalizer=1.):
    da,ia=nearest_color_neighbors(a,b,colors_a,colors_b);db,ib=nearest_color_neighbors(b,a,colors_b,colors_a)
    ca=np.asarray(colors_a,float)/255;cb=np.asarray(colors_b,float)/255
    return {'geometry':float((da.mean()+db.mean())/(2*normalizer)),
              'color':float((np.linalg.norm(ca-cb[ia],axis=1).mean()+np.linalg.norm(cb-ca[ib],axis=1).mean())/(2*np.sqrt(3)))}


def nearest_color_neighbors(a,b,colors_a,colors_b,chunk=128):
    """Geometric NN, resolving only exact-distance ties by RGB agreement.

    Coincident supports of different-colored ellipsoids must not make even
    GT-vs-GT depend on which row happened to appear first.
    """
    a=np.asarray(a,float);b=np.asarray(b,float);ca=np.asarray(colors_a,float);cb=np.asarray(colors_b,float)
    if not len(a) or not len(b):raise ValueError('nonempty point sets required')
    ds=[];ids=[]
    for start in range(0,len(a),chunk):
        d=np.sum((a[start:start+chunk,None]-b[None])**2,axis=2);best=d.min(1)
        cd=np.sum((ca[start:start+chunk,None]-cb[None])**2,axis=2)
        ix=np.argmin(np.where(d<=best[:,None]+1e-16,cd,np.inf),axis=1)
        ds.extend(np.sqrt(best));ids.extend(ix)
    return np.asarray(ds),np.asarray(ids)

def voxel_iou(a,b):
    if a['resolution']!=b['resolution']: raise ValueError('same-resolution exact metric required')
    sa={tuple(x[:3]) for x in a['occupied']};sb={tuple(x[:3]) for x in b['occupied']}
    return len(sa&sb)/len(sa|sb) if sa|sb else 1.

def identity_copy_detected(pred,source,*,tolerance=1e-9):
    """Order-independent exact copies; objects or point arrays, including RGB."""
    def canonical(x):
        if isinstance(x,dict):
            if 'rows' in x: return sorted(map(tuple,x['rows']))
            if 'occupied' in x: return (x['resolution'],sorted(map(tuple,x['occupied'])))
            if 'faces' in x:
                v=np.asarray(x['vertices'],float)
                return sorted(tuple(sorted(tuple(np.rint(p/max(tolerance,1e-12)).astype(np.int64)) for p in v[f]))+tuple(c) for f,c in zip(x['faces'],x['colors']))
        return sorted(map(tuple,np.round(np.asarray(x,float)/max(tolerance,1e-12)).astype(np.int64)))
    return canonical(pred)==canonical(source)

def kabsch_rotation(source,target):
    a=np.asarray(source,float);b=np.asarray(target,float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3: raise ValueError('paired 3D points required')
    ac=a-a.mean(0);bc=b-b.mean(0)
    if np.linalg.matrix_rank(ac)<2: raise ValueError('rotation is not identifiable')
    u,_,vt=np.linalg.svd(ac.T@bc);d=np.eye(3);d[-1,-1]=np.linalg.det(vt.T@u.T)
    return vt.T@d@u.T

def angular_error_deg(actual,expected):
    a=check_rotation(actual);b=check_rotation(expected)
    return float(np.degrees(np.arccos(np.clip((np.trace(a@b.T)-1)/2,-1,1))))

def obb_principal_spans(points):
    """PCA-oriented box (not minimum-volume OBB). Retains original world axes."""
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<3: raise ValueError('3D points required')
    center=p.mean(0);_,singular,vt=np.linalg.svd(p-center,full_matrices=False);axes=vt.T
    if np.linalg.det(axes)<0: axes[:,-1]*=-1
    projected=(p-center)@axes;lo=projected.min(0);hi=projected.max(0)
    ambiguous=bool(any(abs(singular[i]-singular[j])<max(singular[0],1e-12)*1e-6 for i,j in ((0,1),(1,2))))
    return {'center':(center+axes@((lo+hi)/2)).tolist(),'axes':axes.tolist(),'spans':(hi-lo).tolist(),'axes_ambiguous':ambiguous,'method':'PCA OBB; not minimum-volume'}

from .surface import sample_mesh_surface, surface_chamfer, nearest_surface


def se2_pose(x,z,yaw_deg):
    return {'R':axis_angle([0,1,0],yaw_deg),'t':[float(x),0.,float(z)]}

def se3_pose_grid(translations,euler_angles):
    from .transforms import euler_xyz
    return [{'R':euler_xyz(angles),'t':list(t)} for t in translations for angles in euler_angles]

def point_triangle_distance(p,tri):
    """Closest point on a closed triangle, including edges, in float64."""
    a,b,c=np.asarray(tri,float);p=np.asarray(p,float);ab=b-a;ac=c-a
    n=np.cross(ab,ac);nn=n@n
    candidates=[]
    if nn>1e-28:
        q=p-((p-a)@n/nn)*n;den=(ab@ab)*(ac@ac)-(ab@ac)**2
        u=((q-a)@ab*(ac@ac)-(q-a)@ac*(ab@ac))/den
        v=((q-a)@ac*(ab@ab)-(q-a)@ab*(ab@ac))/den
        if u>=-1e-12 and v>=-1e-12 and u+v<=1+1e-12: candidates.append(q)
    for x,y in ((a,b),(b,c),(c,a)):
        e=y-x;t=np.clip((p-x)@e/(e@e),0,1) if e@e>1e-28 else 0.;candidates.append(x+t*e)
    return min(float(np.linalg.norm(p-q)) for q in candidates)

def segment_distance(p1,q1,p2,q2):
    p1,q1,p2,q2=map(lambda x:np.asarray(x,float),(p1,q1,p2,q2));u=q1-p1;v=q2-p2;w=p1-p2
    a=u@u;b=u@v;c=v@v;d=u@w;e=v@w;den=a*c-b*b
    vals=[]
    if den>1e-24:
        s=(b*e-c*d)/den;t=(a*e-b*d)/den
        if 0<=s<=1 and 0<=t<=1: vals.append(np.linalg.norm(w+s*u-t*v))
    for p,x,y in ((p1,p2,q2),(q1,p2,q2),(p2,p1,q1),(q2,p1,q1)):
        z=y-x;t=np.clip((p-x)@z/(z@z),0,1) if z@z>1e-24 else 0;vals.append(np.linalg.norm(p-x-t*z))
    return float(min(vals))

def _segment_triangle(p,q,tri):
    a,b,c=tri;direction=q-p;e1=b-a;e2=c-a;h=np.cross(direction,e2);det=e1@h
    if abs(det)<1e-14: return False
    inv=1/det;s=p-a;u=inv*(s@h)
    if u < -1e-12 or u>1+1e-12: return False
    v=inv*(direction@np.cross(s,e1));t=inv*(e2@np.cross(s,e1))
    return v>=-1e-12 and u+v<=1+1e-12 and -1e-12<=t<=1+1e-12

def triangle_distance(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    edges=((0,1),(1,2),(2,0))
    if any(_segment_triangle(a[i],a[j],b) or _segment_triangle(b[i],b[j],a) for i,j in edges): return 0.
    return min([point_triangle_distance(p,b) for p in a]+[point_triangle_distance(p,a) for p in b]+[segment_distance(a[i],a[j],b[k],b[l]) for i,j in edges for k,l in edges])

def surface_min_clearance(mesh_a,mesh_b):
    """Exact triangle-pair minimum; AABB lower bounds only prune impossible minima."""
    a=np.asarray(mesh_a['vertices'],float)[np.asarray(mesh_a['faces'],int)];b=np.asarray(mesh_b['vertices'],float)[np.asarray(mesh_b['faces'],int)]
    if not len(a) or not len(b): raise ValueError('nonempty surfaces required')
    best=float('inf');blo=b.min(1);bhi=b.max(1)
    for ta in a:
        delta=np.maximum(0,np.maximum(ta.min(0)-bhi,blo-ta.max(0)));lower=np.linalg.norm(delta,axis=1)
        for j in np.argsort(lower):
            if lower[j]>=best: break
            best=min(best,triangle_distance(ta,b[j]))
            if best<=1e-12: return 0.
    return float(best)

def point_inside_closed_mesh(point,mesh):
    """Oriented solid-angle winding; valid only for watertight consistently wound meshes."""
    tri=np.asarray(mesh['vertices'],float)[np.asarray(mesh['faces'],int)]-np.asarray(point,float)
    x,y,z=tri[:,0],tri[:,1],tri[:,2];lx=np.linalg.norm(x,axis=1);ly=np.linalg.norm(y,axis=1);lz=np.linalg.norm(z,axis=1)
    numerator=np.einsum('ij,ij->i',x,np.cross(y,z))
    denominator=lx*ly*lz+np.einsum('ij,ij->i',x,y)*lz+np.einsum('ij,ij->i',y,z)*lx+np.einsum('ij,ij->i',z,x)*ly
    return bool(abs(np.sum(2*np.arctan2(numerator,denominator)))>2*np.pi)

def is_watertight(mesh):
    counts={}
    for f in mesh['faces']:
        for i,j in ((0,1),(1,2),(2,0)):
            e=tuple(sorted((f[i],f[j])));counts[e]=counts.get(e,0)+1
    return bool(counts) and all(n==2 for n in counts.values())

def meshes_collide(a,b,*,tolerance=1e-9,solid=True):
    if surface_min_clearance(a,b)<=tolerance: return True
    if solid:
        if is_watertight(a) and any(point_inside_closed_mesh(p,a) for p in b['vertices']): return True
        if is_watertight(b) and any(point_inside_closed_mesh(p,b) for p in a['vertices']): return True
    return False

def _relative_axis(R0,R1):
    R=R1@R0.T;angle=angular_error_deg(R,np.eye(3));theta=np.deg2rad(angle)
    if angle<1e-9: return np.array([0.,1.,0.]),0.
    # Eigen axis robust for pi rotations.
    vals,vecs=np.linalg.eig(R);axis=np.real(vecs[:,np.argmin(np.abs(vals-1))]);axis/=np.linalg.norm(axis)
    if angle<179.999 and np.dot(axis,np.array([R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1]]))<0: axis=-axis
    return axis,theta

def continuous_sweep(mesh,obstacles,start,end,*,clearance=0.,max_depth=14):
    """Certified linear translation + shortest-geodesic rotation segment.

    start/end = {R:3x3,t:3}. At each interval, exact midpoint distance minus
    max vertex displacement bounds the entire subsegment. Unresolved contacts
    return uncertain (never pass). Obstacles are static surface/closed solids.
    """
    from .transforms import transform_mesh
    R0=check_rotation(start.get('R',np.eye(3)));R1=check_rotation(end.get('R',np.eye(3)))
    t0=np.asarray(start.get('t',(0,0,0)),float);t1=np.asarray(end.get('t',(0,0,0)),float)
    axis,theta=_relative_axis(R0,R1);radius=float(np.linalg.norm(mesh['vertices'],axis=1).max())
    speed=float(np.linalg.norm(t1-t0))+radius*theta;evaluations=0;minimum=float('inf')
    def visit(lo,hi,depth):
        nonlocal evaluations,minimum
        mid=(lo+hi)/2;R=axis_angle(axis,np.degrees(theta)*mid)@R0;t=t0+mid*(t1-t0)
        m=transform_mesh(mesh,R,t);evaluations+=1
        ds=[surface_min_clearance(m,o) for o in obstacles];d=min(ds,default=float('inf'));minimum=min(minimum,d)
        if any(meshes_collide(m,o) for o in obstacles) or d<=clearance: return 'collision'
        if d-speed*(hi-lo)/2>clearance+1e-10: return 'free'
        if depth>=max_depth: return 'uncertain'
        left=visit(lo,mid,depth+1)
        if left=='collision': return left
        right=visit(mid,hi,depth+1)
        return 'collision' if right=='collision' else ('free' if left==right=='free' else 'uncertain')
    status=visit(0.,1.,0)
    return {'status':status,'certified_free':status=='free','evaluations':evaluations,'minimum_sampled_clearance':minimum,'method':'adaptive Lipschitz vertex-displacement certificate'}

def swept_path(mesh,obstacles,poses,*,clearance=0.,max_depth=14):
    if len(poses)<2: raise ValueError('path requires >=2 poses')
    segments=[continuous_sweep(mesh,obstacles,a,b,clearance=clearance,max_depth=max_depth) for a,b in zip(poses,poses[1:])]
    return {'certified_free':all(s['certified_free'] for s in segments),'segments':segments}

def pose_grid_collision(mesh,obstacles,poses):
    from .transforms import transform_mesh
    results=[any(meshes_collide(transform_mesh(mesh,p.get('R'),p.get('t',(0,0,0))),o) for o in obstacles) for p in poses]
    return {'collisions':results,'all_sampled_poses_blocked':all(results),'universal_impossibility_proven':False,'warning':'finite pose samples alone never prove all SE(2)/SE(3) blocked'}

def obstruction_certificate(*,object_min_width,aperture_max_width,margin=.2):
    """Analytic separating invariant. Caller must prove supplied global width bounds.

    A valid global minimum-caliper bound exceeds aperture maximum support width
    for every allowed orientation. Bounds derived from AABB/PCA alone are NOT valid.
    """
    if object_min_width<=0 or aperture_max_width<=0: raise ValueError('positive certified width bounds required')
    return {'blocked_for_all_orientations':object_min_width>=aperture_max_width*(1+margin),'bound_ratio':object_min_width/aperture_max_width,'requires_certified_global_width_bounds':True}
