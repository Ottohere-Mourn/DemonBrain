"""Private four-view Z-buffer renderer and offline G-pillar judge harness.

This module deliberately contains no HTTP client and no model SDK.  The judge
entry point is a dry-run-only request preparer; live API calls are disabled.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image, ImageDraw


MODES = {"M1", "V1", "A1"}
MAX_COUNT = {"M1": 550, "V1": 1500, "A1": 550}
VIEW_SPECS = (
    ("Front (+Z)", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ("Right (+X)", (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ("Top (+Y)", (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    ("Oblique Isometric (+X,+Y,+Z)", (1.0, 1.0, 1.0), (0.0, 1.0, 0.0)),
)


@dataclass(frozen=True)
class Preflight:
    mode: str
    primitive_count: int
    bounds_min: tuple[float, float, float]
    bounds_max: tuple[float, float, float]


def _finite_array(value: Any, shape_tail: tuple[int, ...] | None = None) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("geometry must contain finite numeric values")
    if shape_tail is not None and (arr.ndim != len(shape_tail) + 1 or tuple(arr.shape[1:]) != shape_tail):
        raise ValueError(f"expected rows with shape {shape_tail}")
    return arr


def _quat_matrix(q: Iterable[float]) -> np.ndarray:
    qw, qx, qy, qz = (float(x) for x in q)
    norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if not math.isfinite(norm) or norm < 1e-9:
        raise ValueError("invalid zero/non-finite quaternion")
    w, x, y, z = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def _decode_a1_rows(rows: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    data = _finite_array(rows, (13,))
    if not 20 <= len(data) <= MAX_COUNT["A1"]:
        raise ValueError("A1 row count must be in 20..550")
    centers = data[:, :3] / 100.0
    scale_codes = data[:, 3:6]
    if np.any(scale_codes < -80) or np.any(scale_codes > 80):
        raise ValueError("A1 scale code outside supported finite range")
    sigmas = 0.001 * np.exp2(scale_codes / 4.0)
    quats = data[:, 6:10]
    colors = data[:, 10:13]
    if np.any(colors < 0) or np.any(colors > 255):
        raise ValueError("A1 RGB outside 0..255")
    rotations = np.stack([_quat_matrix(q) for q in quats])
    return centers, sigmas, rotations, colors.astype(np.uint8)


def preflight(obj: Any, mode: str) -> Preflight:
    """Validate a candidate output and reject empty, malformed or flat scenes."""
    if mode not in MODES:
        raise ValueError("mode must be M1, V1, or A1")
    if isinstance(obj, str):
        obj = json.loads(obj)
    if not isinstance(obj, dict):
        raise ValueError("candidate must be a JSON object")
    if mode == "M1":
        verts = _finite_array(obj.get("vertices"), (3,))
        faces = _finite_array(obj.get("faces"), (3,))
        if not 1 <= len(faces) <= MAX_COUNT[mode]:
            raise ValueError("M1 face count must be in 1..550")
        if np.any(faces != np.floor(faces)) or np.any(faces < 0) or np.any(faces >= len(verts)):
            raise ValueError("M1 face index out of range")
        if np.max(np.abs(verts)) > 1.000001:
            raise ValueError("M1 coordinates outside supported [-1,1] world bounds")
        lo, hi = verts.min(axis=0), verts.max(axis=0)
        count = len(faces)
    elif mode == "V1":
        resolution = obj.get("resolution")
        occupied = _finite_array(obj.get("occupied"), (6,))
        if type(resolution) is not int or resolution not in (16, 20, 24, 32):
            raise ValueError("V1 resolution must be one of 16, 20, 24, 32")
        if not 1 <= len(occupied) <= MAX_COUNT[mode]:
            raise ValueError("V1 occupied-cell count must be in 1..1500")
        xyz = occupied[:, :3]
        rgb = occupied[:, 3:]
        if np.any(xyz != np.floor(xyz)) or np.any(xyz < 0) or np.any(xyz >= resolution):
            raise ValueError("V1 cell index outside grid")
        if np.any(rgb != np.floor(rgb)) or np.any(rgb < 0) or np.any(rgb > 255):
            raise ValueError("V1 RGB must be integer values in 0..255")
        keys = [tuple(int(v) for v in row) for row in xyz]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate V1 occupied cells")
        centers = -1.0 + (xyz + 0.5) * (2.0 / resolution)
        half = 1.0 / resolution
        lo, hi = centers.min(axis=0) - half, centers.max(axis=0) + half
        count = len(occupied)
    else:
        centers, sigmas, rotations, _ = _decode_a1_rows(obj.get("rows"))
        covariances = np.stack([r @ np.diag(s*s) @ r.T for r, s in zip(rotations, sigmas)])
        radius = 1.5 * np.sqrt(np.maximum(np.diagonal(covariances, axis1=1, axis2=2), 1e-15))
        lo, hi = (centers - radius).min(axis=0), (centers + radius).max(axis=0)
        count = len(centers)
    spans = hi - lo
    if not np.isfinite(spans).all() or np.any(spans <= 0.02):
        raise ValueError("3D envelope must span more than 0.02 on each world axis")
    if np.max(np.abs(np.concatenate([lo, hi]))) > 1.5:
        raise ValueError("decoded geometry extends outside supported world bounds")
    return Preflight(mode, count, tuple(float(x) for x in lo), tuple(float(x) for x in hi))


def _triangles(obj: dict[str, Any], mode: str) -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    result: list[tuple[np.ndarray, tuple[int, int, int]]] = []
    if mode == "M1":
        verts = np.asarray(obj["vertices"], dtype=np.float64)
        faces = np.asarray(obj["faces"], dtype=np.int64)
        colors = np.asarray(obj.get("colors", [[180, 190, 205]] * len(faces)), dtype=np.float64)
        if len(colors) == len(verts) and len(colors) != len(faces):
            colors = np.asarray([colors[f].mean(axis=0) for f in faces])
        for face, color in zip(faces, colors):
            result.append((verts[face], tuple(int(max(0, min(255, c))) for c in color[:3])))
        return result
    if mode == "V1":
        res = int(obj["resolution"])
        cells = {tuple(int(v) for v in row[:3]): tuple(int(v) for v in row[3:6]) for row in obj["occupied"]}
        h = 1.0 / res
        # Only exposed cube faces are emitted; the Z-buffer still resolves all overlap.
        face_defs = [
            ((1,0,0), ((1,-1,-1),(1,1,-1),(1,1,1),(1,-1,1))),
            ((-1,0,0), ((-1,-1,1),(-1,1,1),(-1,1,-1),(-1,-1,-1))),
            ((0,1,0), ((-1,1,-1),(-1,1,1),(1,1,1),(1,1,-1))),
            ((0,-1,0), ((-1,-1,1),(-1,-1,-1),(1,-1,-1),(1,-1,1))),
            ((0,0,1), ((1,-1,1),(1,1,1),(-1,1,1),(-1,-1,1))),
            ((0,0,-1), ((-1,-1,-1),(-1,1,-1),(1,1,-1),(1,-1,-1))),
        ]
        for cell, color in cells.items():
            center = -1.0 + (np.asarray(cell, dtype=float) + .5) * 2.0 / res
            for delta, corners in face_defs:
                neigh = tuple(cell[i] + delta[i] for i in range(3))
                if neigh in cells:
                    continue
                quad = np.asarray([center + h*np.asarray(c) for c in corners])
                result.append((quad[[0,1,2]], color)); result.append((quad[[0,2,3]], color))
        return result
    centers, sigmas, rotations, colors = _decode_a1_rows(obj["rows"])
    latitudes, longitudes = 6, 10
    for center, sigma, rotation, color in zip(centers, sigmas, rotations, colors):
        rings = []
        for j in range(latitudes + 1):
            phi = -math.pi/2 + math.pi*j/latitudes
            row = []
            for i in range(longitudes):
                theta = 2*math.pi*i/longitudes
                local = 1.5 * sigma * np.array([math.cos(phi)*math.cos(theta), math.sin(phi), math.cos(phi)*math.sin(theta)])
                row.append(center + rotation @ local)
            rings.append(row)
        c = tuple(int(x) for x in color)
        for j in range(latitudes):
            for i in range(longitudes):
                k = (i+1) % longitudes
                a,b,d,e = rings[j][i],rings[j][k],rings[j+1][k],rings[j+1][i]
                result.append((np.asarray([a,b,d]), c)); result.append((np.asarray([a,d,e]), c))
    return result


def _view_basis(eye: np.ndarray, up_hint: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    forward = -eye / np.linalg.norm(eye)  # camera-to-scene direction
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    return right, up, -forward  # screen X, screen Y, positive depth toward scene


def _shade(rgb: tuple[int,int,int], normal: np.ndarray) -> tuple[int,int,int]:
    n = normal / max(1e-12, np.linalg.norm(normal))
    light = np.array([0.35, 0.75, 0.55]); light /= np.linalg.norm(light)
    factor = 0.38 + 0.62 * max(0.0, float(np.dot(n, light)))
    return tuple(int(max(0, min(255, c*factor))) for c in rgb)


def _render_view(tris: list[tuple[np.ndarray, tuple[int,int,int]]], name: str, eyev: tuple[float,float,float], upv: tuple[float,float,float], size: int) -> Image.Image:
    eye, up_hint = np.asarray(eyev,dtype=float), np.asarray(upv,dtype=float)
    right, up, depth_axis = _view_basis(eye,up_hint)
    verts = np.concatenate([t[0] for t in tris],axis=0) if tris else np.zeros((1,3))
    basis=np.stack([right,up,depth_axis])
    projected=verts@basis.T
    span=max(float(np.ptp(projected[:,0])),float(np.ptp(projected[:,1])),0.05)
    scale=(size*0.77)/span; center=projected[:,:2].mean(axis=0)
    # ``depth_axis`` points from the scene toward the camera, so larger values
    # are nearer.  Keep the greatest depth per pixel (the previous +inf / <
    # pair accidentally selected the farthest surface and let back walls hide
    # foreground geometry).
    zbuf=np.full((size,size),-np.inf,dtype=np.float64)
    rgb=np.zeros((size,size,3),dtype=np.uint8); rgb[:]=[244,246,249]
    for pts,color in tris:
        q=pts@basis.T
        xy=np.empty((3,2),dtype=float)
        xy[:,0]=(q[:,0]-center[0])*scale+size/2
        xy[:,1]=-(q[:,1]-center[1])*scale+size/2
        minx=max(0,int(math.floor(xy[:,0].min()))); maxx=min(size-1,int(math.ceil(xy[:,0].max())))
        miny=max(0,int(math.floor(xy[:,1].min()))); maxy=min(size-1,int(math.ceil(xy[:,1].max())))
        if minx>maxx or miny>maxy: continue
        v0,v1,v2=xy; den=(v1[1]-v2[1])*(v0[0]-v2[0])+(v2[0]-v1[0])*(v0[1]-v2[1])
        if abs(den)<1e-10: continue
        xx,yy=np.meshgrid(np.arange(minx,maxx+1)+.5,np.arange(miny,maxy+1)+.5)
        w0=((v1[1]-v2[1])*(xx-v2[0])+(v2[0]-v1[0])*(yy-v2[1]))/den
        w1=((v2[1]-v0[1])*(xx-v2[0])+(v0[0]-v2[0])*(yy-v2[1]))/den
        w2=1-w0-w1; inside=(w0>=-1e-7)&(w1>=-1e-7)&(w2>=-1e-7)
        z=w0*q[0,2]+w1*q[1,2]+w2*q[2,2]
        view=zbuf[miny:maxy+1,minx:maxx+1]; update=inside&(z>view)
        if not update.any(): continue
        view[update]=z[update]
        normal=np.cross(pts[1]-pts[0],pts[2]-pts[0]); shaded=_shade(color,normal)
        rgbview=rgb[miny:maxy+1,minx:maxx+1]; rgbview[update]=shaded
    im=Image.fromarray(rgb,'RGB')
    draw=ImageDraw.Draw(im)
    draw.rectangle((0,0,size-1,size-1),outline=(100,110,125),width=2)
    draw.rectangle((5,5,min(size-1,5+len(name)*6),22),fill=(250,250,250))
    draw.text((9,7),name,fill=(20,30,45))
    # RGB axis triad in panel corner; the triad labels are fixed to world axes.
    origin=(24,size-27); axis_len=28
    for vec,col,label in [(np.array([1,0,0]),(210,40,40),'+X'),(np.array([0,1,0]),(30,145,45),'+Y'),(np.array([0,0,1]),(40,80,220),'+Z')]:
        dx,dy=(basis[:2]@vec)*axis_len
        end=(origin[0]+int(dx),origin[1]-int(dy)); draw.line((origin,end),fill=col,width=2); draw.text((end[0],end[1]-7),label,fill=col)
    return im


def render_four_view(obj: dict[str, Any] | str, mode: str, out_path: str | Path | None = None, panel_size: int = 320) -> Image.Image:
    if isinstance(obj,str): obj=json.loads(obj)
    preflight(obj,mode)
    tris=_triangles(obj,mode)
    panels=[_render_view(tris,*spec,panel_size) for spec in VIEW_SPECS]
    sheet=Image.new('RGB',(panel_size*2,panel_size*2),(235,238,243))
    for i,panel in enumerate(panels): sheet.paste(panel,((i%2)*panel_size,(i//2)*panel_size))
    if out_path is not None:
        path=Path(out_path); path.parent.mkdir(parents=True,exist_ok=True); sheet.save(path,format='PNG')
    return sheet


def prepare_gpt4o_judge_payload(item_id: str, candidate_obj: dict[str, Any] | str, mode: str, rubric: str, render_path: str | Path | None = None) -> dict[str, Any]:
    """Render and prepare a payload preview; does not send any network request."""
    image=render_four_view(candidate_obj,mode,render_path)
    return {
        "item_id": item_id,
        "mode": mode,
        "dry_run": True,
        "api_calls": 0,
        "image_size": list(image.size),
        "rubric": rubric,
        "expected_schema": {"c1":"0..2","c2":"0..2","c3":"0..2","c4":"0..2","c5":"0..2","total":"0..10","brief_reason":"string"},
        "status": "DRY_RUN_RENDERED_NOT_SENT",
    }


def judge_gpt4o(*args: Any, dry_run: bool = True, **kwargs: Any) -> dict[str, Any]:
    if not dry_run:
        raise RuntimeError("Live GPT-4o evaluation is disabled in this offline pipeline")
    return prepare_gpt4o_judge_payload(*args, **kwargs)
