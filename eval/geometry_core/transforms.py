"""Right-handed column vectors. Angles are degrees; q=(w,x,y,z).

Embodied-right follows the Core150 contract f cross up, NOT camera-screen right.
"""
from __future__ import annotations
import numpy as np
from .protocol import decode_a1, make_a1, ProtocolError

UP=np.array([0.,1.,0.])
VIEWS={'front':([0,0,1],[0,1,0]),'back':([0,0,-1],[0,1,0]),
       'left':([-1,0,0],[0,1,0]),'right':([1,0,0],[0,1,0]),
       'top':([0,1,0],[0,0,-1]),'bottom':([0,-1,0],[0,0,1])}

def normalize(v):
    v=np.asarray(v,float); n=np.linalg.norm(v)
    if not np.isfinite(v).all() or n<1e-12: raise ValueError('nonfinite/zero vector')
    return v/n

def axis_angle(axis, degrees):
    x,y,z=normalize(axis);t=np.deg2rad(degrees);c,s=np.cos(t),np.sin(t)
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return c*np.eye(3)+(1-c)*np.outer([x,y,z],[x,y,z])+s*k

def euler_xyz(degrees):
    x,y,z=degrees
    return axis_angle([0,0,1],z)@axis_angle([0,1,0],y)@axis_angle([1,0,0],x)

def check_rotation(R):
    R=np.asarray(R,float)
    if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-8) or not np.isclose(np.linalg.det(R),1,atol=1e-8):
        raise ValueError('proper orthonormal rotation required')
    return R

def quaternion_multiply(a,b):
    w,x,y,z=normalize(a);v,i,j,k=normalize(b)
    q=np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])
    return q if q[0]>=0 else -q

def quaternion_matrix(q):
    w,x,y,z=normalize(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])

def matrix_quaternion(R):
    R=check_rotation(R)
    # Davenport matrix, robust at 180 degrees; eigenvector order x,y,z,w.
    k=np.array([[R[0,0]-R[1,1]-R[2,2],R[0,1]+R[1,0],R[0,2]+R[2,0],R[2,1]-R[1,2]],
                [R[0,1]+R[1,0],R[1,1]-R[0,0]-R[2,2],R[1,2]+R[2,1],R[0,2]-R[2,0]],
                [R[0,2]+R[2,0],R[1,2]+R[2,1],R[2,2]-R[0,0]-R[1,1],R[1,0]-R[0,1]],
                [R[2,1]-R[1,2],R[0,2]-R[2,0],R[1,0]-R[0,1],np.trace(R)]])/3
    _,v=np.linalg.eigh(k);q=v[:, -1][[3,0,1,2]]
    return q if q[0]>=0 else -q

def transform_points(points,R=None,t=(0,0,0),scale=1.,anchor=(0,0,0)):
    R=np.eye(3) if R is None else check_rotation(R)
    p=np.asarray(points,float);a=np.asarray(anchor,float)
    if not np.isfinite(p).all() or not np.isfinite(t).all() or not np.isfinite(scale) or scale<=0: raise ValueError('invalid transform')
    return (p-a)*scale@R.T+a+np.asarray(t,float)

def rigid_a1_parameters(obj,R,t=(0,0,0),anchor=(0,0,0),scale=1.):
    """Unquantized result for exact covariance tests / geometry evaluation."""
    R=check_rotation(R);p,s,q,c=decode_a1(obj);qr=matrix_quaternion(R)
    return transform_points(p,R,t,scale,anchor),s*scale,np.array([quaternion_multiply(qr,x) for x in q]),c

def transform_a1(obj,R,t=(0,0,0),anchor=(0,0,0),scale=1.,*,role='output'):
    return make_a1(*rigid_a1_parameters(obj,R,t,anchor,scale),role=role)

def reflect_a1_parameters(obj,normal,offset=0.):
    """Reflect plane n dot x=offset, not an invalid 'reflection quaternion'.

    R' = H R D with D=diag(-1,1,1) changes handedness back without changing
    diag(sigma²). Thus covariance' == H covariance H.T exactly before encoding.
    """
    n=normalize(normal);H=np.eye(3)-2*np.outer(n,n);D=np.diag([-1,1,1])
    p,s,q,c=decode_a1(obj);out=[]
    for si,qi in zip(s,q):
        old=quaternion_matrix(qi);new=H@old@D;qn=matrix_quaternion(new)
        cov=old@np.diag(si*si)@old.T
        nr=quaternion_matrix(qn)
        if not np.allclose(nr@np.diag(si*si)@nr.T,H@cov@H.T,atol=1e-12): raise ArithmeticError('reflection covariance mismatch')
        out.append(qn)
    return p@H.T+2*offset*n,s,np.array(out),c

def reflect_a1(obj,normal,offset=0.,*,role='output'):
    return make_a1(*reflect_a1_parameters(obj,normal,offset),role=role)

def embodied_axes(forward,up=UP):
    f=normalize(forward);u=normalize(up)
    if abs(np.dot(f,u))>1e-8: raise ValueError('forward must be horizontal')
    r=normalize(np.cross(f,u))
    return {'forward':f,'right':r,'left':-r,'up':u}

def embodied_components(delta,forward):
    a=embodied_axes(forward);d=np.asarray(delta,float)
    return np.array([d@a['right'],d@a['up'],d@a['forward']])

def transform_mesh(mesh,R=None,t=(0,0,0),scale=1.,anchor=(0,0,0)):
    return {**mesh,'vertices':transform_points(mesh['vertices'],R,t,scale,anchor).tolist()}

def voxelize_scene(instances, *, resolution=20,role='input'):
    """Instances {mesh,R,t,scale,anchor}; transform continuous meshes THEN voxelize.

    Never rotate pre-existing discrete voxel arrays at oblique angles.
    """
    from .compiler_ext import voxelize_mesh,merge_meshes
    meshes=[transform_mesh(x['mesh'],x.get('R'),x.get('t',(0,0,0)),x.get('scale',1.),x.get('anchor',(0,0,0))) for x in instances]
    return voxelize_mesh(merge_meshes(meshes),resolution=resolution,role=role,composite=True)

def rotate_voxels_orthogonal(obj,R,anchor_indices):
    """Exact lattice permutation. Reject half-integer results, overlap, clipping."""
    R=check_rotation(R);rows=np.asarray(obj['occupied'],int);p=rows[:,:3];a=np.asarray(anchor_indices,float)
    result=(p-a)@R.T+a
    if not np.allclose(result,np.rint(result),atol=1e-8): raise ProtocolError('hinge does not preserve lattice centers')
    from .protocol import validate
    return validate({'resolution':obj['resolution'],'occupied':np.c_[np.rint(result).astype(int),rows[:,3:]].tolist()},'V1',role='input')
