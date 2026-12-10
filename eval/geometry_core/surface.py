"""World-frame surface coverage, independent of wire indices and row order.

Nearest point/triangle distances are exact float64; area integration is a
deterministic stratified approximation, NOT an analytic surface integral.
"""
from __future__ import annotations
import numpy as np

def canonical_mesh(mesh):
    v=np.asarray(mesh['vertices'],float)
    pairs=sorted((tuple(sorted(map(tuple,v[f]))),tuple(c)) for f,c in zip(mesh['faces'],mesh['colors']))
    triangles=np.asarray([x[0] for x in pairs],float)
    vertices,indices=np.unique(triangles.reshape(-1,3),axis=0,return_inverse=True)
    return {'vertices':vertices.tolist(),'faces':indices.reshape(-1,3).tolist(),'colors':[list(x[1]) for x in pairs]}

def sample_mesh_surface(mesh,count=2048,seed=20261203):
    m=canonical_mesh(mesh);tri=np.asarray(m['vertices'])[m['faces']];rgb=np.asarray(m['colors'])
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    if count<1 or not len(tri) or area.sum()<=0:raise ValueError('nondegenerate surface required')
    ids=np.searchsorted(np.cumsum(area)/area.sum(),(np.arange(count)+.5)/count)
    rng=np.random.default_rng(seed);u=np.sqrt(rng.random(count));w=rng.random(count)
    return np.einsum('ni,nij->nj',np.c_[1-u,u*(1-w),u*w],tri[ids]),rgb[ids]

def nearest_surface(points,mesh,colors=None):
    m=canonical_mesh(mesh);tri=np.asarray(m['vertices'])[m['faces']];rgb=np.asarray(m['colors'])
    a=tri[:,0];ab=tri[:,1]-a;ac=tri[:,2]-a;n=np.cross(ab,ac)
    nn=np.sum(n*n,1);d00=np.sum(ab*ab,1);d01=np.sum(ab*ac,1);d11=np.sum(ac*ac,1)
    denom=np.maximum(d00*d11-d01*d01,1e-30);ds=[];cs=[]
    for start in range(0,len(points),64):
        p=np.asarray(points[start:start+64])[:,None,:];ap=p-a
        h=np.einsum('bfi,fi->bf',ap,n);projection=ap-h[:,:,None]*n/np.maximum(nn,1e-30)[:,None]
        d20=np.einsum('bfi,fi->bf',projection,ab);d21=np.einsum('bfi,fi->bf',projection,ac)
        u=(d11*d20-d01*d21)/denom;v=(d00*d21-d01*d20)/denom
        inside=(u>=-1e-12)&(v>=-1e-12)&(u+v<=1+1e-12)&(nn>1e-24)
        best=np.full(h.shape,np.inf)
        for j,k in [(0,1),(1,2),(2,0)]:
            e=tri[:,k]-tri[:,j];pp=p-tri[:,j]
            z=np.clip(np.einsum('bfi,fi->bf',pp,e)/np.maximum(np.sum(e*e,1),1e-30),0,1)
            best=np.minimum(best,np.sum((pp-z[:,:,None]*e)**2,2))
        d=np.where(inside,h*h/np.maximum(nn,1e-30),best);minimum=d.min(1)
        # At shared edges choose nearest RGB among geometrically tied faces.
        if colors is not None:
            color=np.asarray(colors[start:start+64]);cd=np.sum((color[:,None]-rgb[None])**2,2)
            ix=np.argmin(np.where(d<=minimum[:,None]+1e-16,cd,np.inf),axis=1)
        else:ix=np.argmin(d,axis=1)
        ds.extend(np.sqrt(np.maximum(minimum,0)));cs.extend(rgb[ix])
    return np.asarray(ds),np.asarray(cs)

def surface_chamfer(a,b,*,samples=2048,seed=20261203,normalizer=1.):
    if normalizer<=0:raise ValueError('positive normalizer required')
    if canonical_mesh(a)==canonical_mesh(b):g=c=0.
    else:
        pa,ca=sample_mesh_surface(a,samples,seed);pb,cb=sample_mesh_surface(b,samples,seed)
        da,ac=nearest_surface(pa,b,ca);db,bc=nearest_surface(pb,a,cb)
        g=float((da.mean()+db.mean())/2)
        c=float((np.linalg.norm((ca-ac)/255,axis=1).mean()+np.linalg.norm((cb-bc)/255,axis=1).mean())/(2*np.sqrt(3)))
    return {'geometry':g/normalizer,'color':c,'samples_per_direction':samples,
            'method':'canonical stratified area quadrature / exact continuous point-triangle distance; no registration'}

def subset(obj,p,mask):
    mask=np.asarray(mask,bool)
    if p=='M1':
        out={**obj,'faces':np.asarray(obj['faces'])[mask].tolist(),'colors':np.asarray(obj['colors'])[mask].tolist()}
        for field in ('part_ids','source_face_indices'):
            if field in out:out[field]=np.asarray(out[field])[mask].tolist()
        return out
    key='rows' if p=='A1' else 'occupied'
    return {**obj,key:np.asarray(obj[key])[mask].tolist()}

def count(obj,p):return len(obj[{'M1':'faces','A1':'rows','V1':'occupied'}[p]])

def supports(obj,p):
    from .protocol import decode_a1,voxel_centers
    from .transforms import quaternion_matrix
    if p=='M1':return sample_mesh_surface(obj,1024)
    if p=='V1':
        a=np.asarray(obj['occupied']);return voxel_centers(a[:,:3],obj['resolution']),a[:,3:]
    c,s,q,rgb=decode_a1(obj);dirs=np.r_[np.eye(3),-np.eye(3)]
    points=np.array([mu+1.5*(dirs*si)@quaternion_matrix(qi).T for mu,si,qi in zip(c,s,q)])
    return points.reshape(-1,3),np.repeat(rgb,6,axis=0)

def directed_coverage(reference,pred,p,*,tolerance=None,color_tolerance=.025,samples=1024):
    if not count(reference,p):return 1.
    if not count(pred,p):return 0.
    tolerance=tolerance if tolerance is not None else {'M1':.0003,'A1':.015,'V1':1e-8}[p]
    if p=='M1':
        points,colors=sample_mesh_surface(reference,samples);d,c=nearest_surface(points,pred,colors)
    else:
        from .metrics import nearest_color_neighbors
        points,colors=supports(reference,p);other,rgb=supports(pred,p)
        d,ix=nearest_color_neighbors(points,other,colors,rgb);c=rgb[ix]
    return float(np.mean((d<=tolerance)&(np.linalg.norm((colors-c)/255,axis=1)<=color_tolerance)))

def coverage_f1(a,b,p):
    def agreement(reference,pred):
        if p!='M1':return directed_coverage(reference,pred,p)
        if not count(reference,p):return 1.
        if not count(pred,p):return 0.
        x,c=sample_mesh_surface(reference,2048);d,r=nearest_surface(x,pred,c)
        # Continuous color agreement: a tiny legal RGB deviation must not turn
        # a whole triangle into a missing surface. Spatial tolerance stays tight.
        rgb=np.linalg.norm((c-r)/255,axis=1)/np.sqrt(3)
        return float(np.mean((d<=.0003)*np.exp(-rgb/.20)))
    x=agreement(a,b);y=agreement(b,a)
    return 2*x*y/(x+y) if x+y else 0.

def active_surface_coverage(active,pred,static,p,samples=2048):
    """Spatially mask sampled surface points, NOT whole triangle indices.

    A newly tessellated face can straddle a static/moving boundary. Classifying
    that entire face as moving falsely charges the static area as extra motion.
    The point-level mask handles that case without requiring matching topology.
    """
    if p!='M1':
        candidate=subset(pred,p,~region_mask(pred,static,p))
        f=coverage_f1(active,candidate,p)
        return {'f1':f,'precision':directed_coverage(candidate,active,p) if count(candidate,p) else 0.,
                'recall':directed_coverage(active,pred,p),'geometry':None,'color':None}
    if not count(active,p) or not count(pred,p):return {'f1':0.,'precision':0.,'recall':0.,'geometry':None,'color':None}
    x,cx=sample_mesh_surface(active,samples);d1,r1=nearest_surface(x,pred,cx)
    y,cy=sample_mesh_surface(pred,samples*2)
    if count(static,p):
        ds,cs=nearest_surface(y,static,cy)
        mask=~((ds<=.0003)&(np.linalg.norm((cy-cs)/255,axis=1)<=.025))
        y,cy=y[mask],cy[mask]
    if not len(y):return {'f1':0.,'precision':0.,'recall':0.,'geometry':None,'color':None}
    d2,r2=nearest_surface(y,active,cy)
    recall=float(np.mean((d1<=.0003)*np.exp(-np.linalg.norm((cx-r1)/255,axis=1)/(np.sqrt(3)*.20))))
    precision=float(np.mean((d2<=.0003)*np.exp(-np.linalg.norm((cy-r2)/255,axis=1)/(np.sqrt(3)*.20))))
    geometry=float((d1.mean()+d2.mean())/2)
    color=float((np.linalg.norm((cx-r1)/255,axis=1).mean()+np.linalg.norm((cy-r2)/255,axis=1).mean())/(2*np.sqrt(3)))
    return {'f1':2*precision*recall/max(precision+recall,1e-30),'precision':precision,'recall':recall,
            'geometry':0. if geometry<1e-12 else geometry,'color':0. if color<1e-12 else color}

def surface_measure(obj,p):
    """Tessellation-independent mass for residual-surface penalties."""
    if not count(obj,p):return 0.
    if p=='M1':
        t=np.asarray(obj['vertices'])[obj['faces']]
        return float(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).sum()/2)
    if p=='A1':
        from .rendering import decode_a1
        _,s,_,_=decode_a1(obj);a,b,c=(1.5*s).T;k=1.6075
        return float((4*np.pi*(((a*b)**k+(a*c)**k+(b*c)**k)/3)**(1/k)).sum())
    return float(count(obj,p))

def region_mask(obj,reference,p):
    """Classify by spatial surface+color, never by vertex/triangle identities.

    Nine barycentric witnesses per triangle cover its interior as well as edges.
    Partial boundary-straddling faces conservatively remain in active region.
    """
    if not count(reference,p):return np.zeros(count(obj,p),bool)
    if p=='M1':
        tri=np.asarray(obj['vertices'])[obj['faces']];rgb=np.asarray(obj['colors'])
        weights=np.array([[1/3]*3,[.8,.1,.1],[.1,.8,.1],[.1,.1,.8],[.5,.5,0],[.5,0,.5],[0,.5,.5]])
        pts=np.einsum('si,fij->fsj',weights,tri);colors=np.repeat(rgb,len(weights),axis=0)
        d,c=nearest_surface(pts.reshape(-1,3),reference,colors)
        good=(d<=.0003)&(np.linalg.norm((colors-c)/255,axis=1)<=.025)
        return good.reshape(len(tri),len(weights)).all(1)
    # A1 uses full ellipsoid supports, not center-only correspondence.
    from .metrics import nearest_color_neighbors
    x,colors=supports(obj,p);y,rgb=supports(reference,p);d,ix=nearest_color_neighbors(x,y,colors,rgb)
    good=(d<=({'A1':.015,'V1':1e-8}[p]))&(np.linalg.norm((colors-rgb[ix])/255,axis=1)<=.025)
    return good.reshape(count(obj,p),-1).all(1)

def split_regions(source,target,pred,p):
    static=subset(target,p,region_mask(target,source,p))
    active=subset(target,p,~region_mask(target,source,p))
    pred_active=subset(pred,p,~region_mask(pred,static,p))
    return static,active,pred_active
