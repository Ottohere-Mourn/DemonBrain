"""Exposed-cell surface mesh generation for V1."""
import numpy as np
def voxel_surface_mesh(obj, owners=None):
    rows=np.asarray(obj["occupied"],int);grid=int(obj["resolution"]);pitch=2.0/grid
    occupied={tuple(map(int,r[:3])) for r in rows};vertices=[];faces=[];colors=[];owner_ids=[]
    for i,row in enumerate(rows):
        cell=np.asarray(row[:3],int);lo=-1+cell*pitch
        for axis in range(3):
            other=[a for a in range(3) if a!=axis]
            for sign in (-1,1):
                neighbor=cell.copy();neighbor[axis]+=sign
                if tuple(map(int,neighbor)) in occupied: continue
                corners=[]
                for a,b in ((0,0),(1,0),(1,1),(0,1)):
                    q=lo.copy();q[axis]+=(sign>0)*pitch;q[other[0]]+=a*pitch;q[other[1]]+=b*pitch;corners.append(q)
                base=len(vertices);vertices.extend(corners)
                faces.extend([[base,base+1,base+2],[base,base+2,base+3]])
                colors.extend([row[3:],row[3:]])
                owner_ids.extend([int(owners[i]) if owners is not None else 0]*2)
    return np.asarray(vertices),np.asarray(faces,int),np.asarray(colors),np.asarray(owner_ids,int)
