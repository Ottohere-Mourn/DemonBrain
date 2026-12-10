"""Shared world-origin orthographic framing. No independent auto-alignment.

A1 uses opaque Mahalanobis<=1.5 ellipsoid supports for geometry comparison;
this deterministic QA renderer is not a learned radiance/opacity renderer.
"""
import numpy as np
from PIL import Image,ImageDraw
from .protocol import decode_a1
from .transforms import VIEWS,normalize,quaternion_matrix

BG=(248,250,252)

def framing(objects,minimum=1.35):
    extent=float(minimum)
    for primitive,obj in objects:
        if primitive=='A1':
            p,s,q,_=decode_a1(obj)
            for pi,si,qi in zip(p,s,q):
                R=quaternion_matrix(qi);radius=1.5*np.sqrt((R*R)@(si*si))
                extent=max(extent,float(np.max(np.abs(pi)+radius))*1.08)
        elif primitive=='M1': extent=max(extent,float(np.abs(obj['vertices']).max())*1.08)
        else: extent=max(extent,1.08)
    # sqrt(3) protects every possible oblique projection of this cube.
    return extent*np.sqrt(3)

def _basis(eye,up):
    d=normalize(eye);r=normalize(np.cross(up,d));u=np.cross(d,r)
    return r,u,d

def render_views(obj,primitive,*,size=420,extent=2.35,include_oblique=False):
    if extent<=0 or size<16: raise ValueError('invalid camera')
    # Deterministic tie order for coincident/adjacent colored surfaces.
    if primitive=='M1':
        from .surface import canonical_mesh
        obj=canonical_mesh(obj)
    elif primitive in ('A1','V1'):
        key='rows' if primitive=='A1' else 'occupied'
        obj={**obj,key:sorted(obj[key])}
    views=list(VIEWS.items())
    if include_oblique: views.append(('oblique',([1.2,.9,1.5],[0,1,0])))
    if primitive=='V1':
        from .voxel import voxel_surface_mesh
        v,f,c,_=voxel_surface_mesh(obj);mesh={'vertices':v,'faces':f,'colors':c}
    elif primitive=='M1': mesh=obj
    elif primitive!='A1': raise ValueError('unknown renderer primitive')
    images=[];masks=[]
    for name,(eye,up0) in views:
        r,u,d=_basis(eye,up0);B=np.column_stack([r,u,d]);scale=.46*size/extent
        canvas=np.full((size,size,3),BG,np.uint8);depth=np.full((size,size),-np.inf)
        if primitive=='A1':
            p,s,q,c=decode_a1(obj)
            for pi,si,qi,ci in zip(p,s,q,c):
                R=quaternion_matrix(qi);cov=B.T@R@np.diag(si*si)@R.T@B;inv=np.linalg.inv(cov);pc=pi@B
                radius=1.5*np.sqrt(np.diag(cov));uv=np.array([size/2+pc[0]*scale,size/2-pc[1]*scale])
                x0=max(0,int(np.floor(uv[0]-radius[0]*scale)));x1=min(size-1,int(np.ceil(uv[0]+radius[0]*scale)))
                y0=max(0,int(np.floor(uv[1]-radius[1]*scale)));y1=min(size-1,int(np.ceil(uv[1]+radius[1]*scale)))
                if x0>x1 or y0>y1: continue
                X,Y=np.meshgrid((np.arange(x0,x1+1)+.5-size/2)/scale-pc[0],-(np.arange(y0,y1+1)+.5-size/2)/scale-pc[1])
                a=inv[2,2];b=2*(inv[0,2]*X+inv[1,2]*Y);cc=inv[0,0]*X*X+2*inv[0,1]*X*Y+inv[1,1]*Y*Y-2.25
                disc=b*b-4*a*cc;z=pc[2]+(-b+np.sqrt(np.maximum(disc,0)))/(2*a)
                db=depth[y0:y1+1,x0:x1+1];hit=(disc>=0)&(z>db);db[hit]=z[hit];canvas[y0:y1+1,x0:x1+1][hit]=ci
        else:
            v=np.asarray(mesh['vertices'],float);f=np.asarray(mesh['faces'],int);c=np.asarray(mesh['colors'],int)
            uv=np.c_[size/2+v@r*scale,size/2-v@u*scale];z=v@d
            for face,color in zip(f,c):
                p=uv[face];zz=z[face]
                x0=max(0,int(np.floor(p[:,0].min())));x1=min(size-1,int(np.ceil(p[:,0].max())))
                y0=max(0,int(np.floor(p[:,1].min())));y1=min(size-1,int(np.ceil(p[:,1].max())))
                if x0>x1 or y0>y1:continue
                X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
                den=(p[1,1]-p[2,1])*(p[0,0]-p[2,0])+(p[2,0]-p[1,0])*(p[0,1]-p[2,1])
                if abs(den)<1e-12:continue
                a=((p[1,1]-p[2,1])*(X-p[2,0])+(p[2,0]-p[1,0])*(Y-p[2,1]))/den
                b=((p[2,1]-p[0,1])*(X-p[2,0])+(p[0,0]-p[2,0])*(Y-p[2,1]))/den;cc=1-a-b
                dep=a*zz[0]+b*zz[1]+cc*zz[2];db=depth[y0:y1+1,x0:x1+1]
                hit=(a>=-1e-10)&(b>=-1e-10)&(cc>=-1e-10)&(dep>=db-1e-10)
                db[hit]=dep[hit];canvas[y0:y1+1,x0:x1+1][hit]=color
        images.append(Image.fromarray(canvas));masks.append(np.isfinite(depth))
    return images,masks

def visual_card(objects,path,*,labels=None,size=420,include_oblique=True):
    """objects [(primitive,obj),...] use one shared extent for all columns/states."""
    extent=framing(objects);cols=[]
    for i,(p,o) in enumerate(objects):
        views,_=render_views(o,p,size=size,extent=extent,include_oblique=include_oblique)
        panel=Image.new('RGB',(size*3,size*3+60),BG);draw=ImageDraw.Draw(panel)
        draw.text((12,15),(labels or [p for p,_ in objects])[i],fill=(25,35,45))
        for j,img in enumerate(views):
            x=(j%3)*size;y=(j//3)*size+60;panel.paste(img,(x,y));draw.text((x+8,y+8),list(VIEWS)[j] if j<6 else 'oblique',fill=(10,10,10))
        cols.append(panel)
    card=Image.new('RGB',(size*3*len(cols),size*3+60),BG)
    for i,c in enumerate(cols):card.paste(c,(i*size*3,0))
    card.save(path);return {'extent':extent,'width':card.width,'height':card.height,'shared_world_origin':True}
