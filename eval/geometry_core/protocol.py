"""Core-150 codecs; deliberately independent of both legacy validators.

Canonical objects: M1 {vertices, faces, colors}; A1 {rows};
V1 {resolution, occupied}. Coordinates in M1 objects are continuous floats.
All indices are zero based. V1 centers always span [-1,1], not [-2,2].
"""
from __future__ import annotations
import json
import math
import re
import numpy as np

GRID_SIZES = (16, 20, 24, 32)
INPUT_GRID_SIZES = (16, 20, 24, 28, 32)  # U3_12 input-only canvas
CONTINUOUS_BOUNDS = (-2., 2.)
OUTPUT_RECOMMENDED = {'M1': (25, 500), 'A1': (25, 500), 'V1': (25, 900)}
INPUT_CEILINGS = {'M1': 1800, 'A1': 1800, 'V1': 2500}
COMPOSITE_CEILING = 4000

class ProtocolError(ValueError):
    pass

def _array(value, columns, name, *, integer=False, empty=False):
    def has_bool(x):
        return isinstance(x,(bool,np.bool_)) or (isinstance(x,(list,tuple)) and any(has_bool(v) for v in x))
    if has_bool(value): raise ProtocolError(name + ': booleans are not numeric protocol fields')
    try:
        raw = np.asarray(value)
        if raw.dtype.kind == 'b' or raw.dtype.kind not in 'iuf':
            raise ProtocolError(name + ': numeric values required')
        a = np.asarray(value, dtype=float)
    except (ValueError, TypeError, OverflowError) as e:
        raise ProtocolError(name + ': invalid numeric array') from e
    if empty and a.size == 0:
        return np.empty((0, columns), dtype=int if integer else float)
    if a.ndim != 2 or a.shape[1] != columns or not np.isfinite(a).all():
        raise ProtocolError(name + ': wrong shape or nonfinite')
    if integer and not np.equal(a, np.round(a)).all():
        raise ProtocolError(name + ': integers required')
    return a.astype(np.int64) if integer else a

def unit_count(obj, primitive):
    return len(obj[{'M1': 'faces', 'V1': 'occupied', 'A1': 'rows'}[primitive]])

def validate(obj, primitive, *, role='output', composite=False):
    if role not in ('input', 'output') or primitive not in INPUT_CEILINGS:
        raise ProtocolError('unknown role or primitive')
    if not isinstance(obj, dict):
        raise ProtocolError('object required')
    cap = COMPOSITE_CEILING if composite else INPUT_CEILINGS[primitive]
    if primitive == 'M1':
        v = _array(obj.get('vertices'), 3, 'vertices')
        f = _array(obj.get('faces'), 3, 'faces', integer=True)
        c = _array(obj.get('colors'), 3, 'colors', integer=True)
        vmax, fmax = (550, 550) if role == 'output' else (cap * 3, cap)
        if not 3 <= len(v) <= vmax or not 1 <= len(f) <= fmax:
            raise ProtocolError('M1 vertex/face ceiling exceeded')
        if np.abs(v).max() > 2. + 1e-10 or f.min() < 0 or f.max() >= len(v):
            raise ProtocolError('M1 coordinates/indices out of bounds')
        if len(c) != len(f):
            raise ProtocolError('one RGB per face required')
        area = np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]], v[f[:,2]]-v[f[:,0]]), axis=1)/2
        if (area < 1e-8).any():
            raise ProtocolError('degenerate face; sanitize source mesh before encoding')
        result = {'vertices': v.tolist(), 'faces': f.tolist(), 'colors': c.tolist()}
    elif primitive == 'V1':
        n = obj.get('resolution')
        if type(n) is not int or n not in (INPUT_GRID_SIZES if role=='input' else GRID_SIZES):
            raise ProtocolError('unsupported grid (28 is input-only)')
        a = _array(obj.get('occupied'), 6, 'occupied', integer=True)
        if not 1 <= len(a) <= (1000 if role == 'output' else cap):
            raise ProtocolError('V1 occupancy ceiling exceeded')
        if np.any(a[:,:3] < 0) or np.any(a[:,:3] >= n):
            raise ProtocolError('voxel index out of bounds')
        if len(np.unique(a[:,:3], axis=0)) != len(a):
            raise ProtocolError('duplicate occupied cell')
        c = a[:,3:]
        result = {'resolution': n, 'occupied': a.tolist()}
    else:
        a = _array(obj.get('rows'), 13, 'A1 rows', integer=True)
        if not (20 if role == 'output' else 1) <= len(a) <= (550 if role == 'output' else cap):
            raise ProtocolError('A1 row ceiling/floor exceeded')
        if np.abs(a[:,:3]).max() > 200:
            raise ProtocolError('A1 position out of bounds')
        # Log scales, not linear radii. Bound numerical under/overflow explicitly.
        if np.any(a[:,3:6] < -80) or np.any(a[:,3:6] > 48):
            raise ProtocolError('A1 log scale outside finite supported range [-80,48]')
        q = a[:,6:10]
        if np.any(np.abs(q)>100) or np.any(q[:,0]<0) or np.any(np.linalg.norm(q,axis=1)<1):
            raise ProtocolError('invalid canonical wxyz quaternion')
        c = a[:,10:13]
        result = {'rows': a.tolist()}
    if np.any(c < 0) or np.any(c > 255):
        raise ProtocolError('RGB outside [0,255]')
    return result

def validate_inputs(blocks, *, category=''):
    """Validate total scene/state input, not just each constituent block.

    blocks: iterable of (primitive, canonical_object). U3/U4/U5 aggregate cap4000.
    """
    scene = category.split('_')[0] in ('U3','U4','U5')
    pairs = list(blocks)
    out = [validate(o,p,role='input',composite=scene) for p,o in pairs]
    total = sum(unit_count(o,p) for (p,_),o in zip(pairs,out))
    limit = 4000 if scene else (2500 if all(p=='V1' for p,_ in pairs) else 1800)
    if not out or total > limit:
        raise ProtocolError('aggregate input ceiling exceeded')
    return out

def parse(text, primitive, *, role='output', composite=False):
    if not isinstance(text,str) or not text.strip():
        raise ProtocolError('empty primitive')
    try:
        if primitive == 'V1':
            obj = json.loads(text)
            if set(obj) != {'resolution','occupied'}:
                raise ProtocolError('V1 keys mismatch')
        elif primitive == 'A1':
            lines = [x.strip() for x in text.strip().splitlines() if x.strip()]
            if lines[0].strip() == 'A1' or lines[0].strip().lower().startswith('x,y,z,'):
                lines = lines[1:]
            body='\n'.join(lines)
            if body.startswith(('[','{')):
                data=json.loads(body);obj={'rows':data} if isinstance(data,list) else data
                if not isinstance(obj,dict) or set(obj)!={'rows'}:raise ProtocolError('A1 JSON keys mismatch')
            else:obj = {'rows': [[int(s.strip()) for s in re.split(r'[\s,]+', line.strip())] for line in lines]}
        elif primitive == 'M1':
            lines=[x.strip() for x in text.strip().splitlines() if x.strip()]
            if lines[0] not in ('M1 1','M1 2'): raise ProtocolError('M1 header')
            scale=100 if lines[0]=='M1 1' else 10000
            nv=int(lines[1].split()[1])
            if lines[1].split()[0]!='V' or not 3<=nv<=12000: raise ProtocolError('vertex header')
            v=[[int(x.strip())/scale for x in re.split(r'[\s,]+', l.strip())] for l in lines[2:2+nv]]
            nf=int(lines[2+nv].split()[1])
            if lines[2+nv].split()[0]!='F' or nf<1: raise ProtocolError('face header')
            fc=[[int(x.strip()) for x in re.split(r'[\s,]+', l.strip())] for l in lines[3+nv:]]
            if any(len(x)!=6 for x in fc): raise ProtocolError('face row width: six integer columns required')
            if len(fc)!=nf and role=='output' and not 25<=len(fc)<=550:
                raise ProtocolError('actual face rows outside [25,550]')
            # Header count is advisory metadata, never a reason to reject valid geometry.
            # validate() retains all vertex/index/area/coordinate/RGB hard checks.
            obj={'vertices':v,'faces':[x[:3] for x in fc],'colors':[x[3:] for x in fc]}
        else: raise ProtocolError('unknown primitive')
        return validate(obj,primitive,role=role,composite=composite)
    except (ValueError,TypeError,KeyError,IndexError,OverflowError) as e:
        if isinstance(e,ProtocolError): raise
        raise ProtocolError('malformed '+primitive) from e

def encode(obj, primitive, *, role='output', composite=False, version=2):
    o=validate(obj,primitive,role=role,composite=composite)
    if primitive=='V1': return json.dumps(o,separators=(',',':'))
    if primitive=='A1': return 'A1\n'+'\n'.join(','.join(map(str,x)) for x in o['rows'])+'\n'
    if version not in (1,2): raise ProtocolError('M1 version')
    scale=100 if version==1 else 10000
    v=np.rint(np.asarray(o['vertices'])*scale).astype(int)
    # Quantization itself may collapse small source triangles: do not silently publish.
    quantized={**o,'vertices':(v/scale).tolist()}
    validate(quantized,'M1',role=role,composite=composite)
    return '\n'.join([f'M1 {version}',f'V {len(v)}',*(','.join(map(str,x)) for x in v),f"F {len(o['faces'])}",*(','.join(map(str,f+c)) for f,c in zip(o['faces'],o['colors']))])+'\n'

def voxel_centers(indices, resolution):
    if resolution not in INPUT_GRID_SIZES: raise ProtocolError('unsupported grid')
    return -1+(np.asarray(indices,dtype=float)+.5)*2/resolution

def continuous_to_grid(points, resolution):
    p=np.asarray(points,dtype=float)
    if resolution not in INPUT_GRID_SIZES or not np.isfinite(p).all() or np.any(p < -1) or np.any(p >= 1):
        raise ProtocolError('V1 points must lie in [-1,1)')
    return np.floor((p+1)*resolution/2).astype(int)

def decode_a1(obj):
    a=np.asarray(obj['rows'],float)
    return a[:,:3]/100, .001*2**(a[:,3:6]/4), a[:,6:10]/np.linalg.norm(a[:,6:10],axis=1)[:,None], a[:,10:13].astype(int)

def make_a1(centers, sigmas, quaternions, colors, *, role='output'):
    p,s,q,c=map(lambda a:np.asarray(a,float),(centers,sigmas,quaternions,colors))
    if np.any(s<=0) or not all(np.isfinite(a).all() for a in (p,s,q,c)) or np.any(np.linalg.norm(q,axis=1)<1e-12):
        raise ProtocolError('invalid continuous A1 parameters')
    q=q/np.linalg.norm(q,axis=1)[:,None];q[q[:,0]<0]*=-1
    a=np.c_[np.rint(p*100),np.rint(4*np.log2(s/.001)),np.rint(q*100),np.rint(c)].astype(int)
    return validate({'rows':a.tolist()},'A1',role=role)
