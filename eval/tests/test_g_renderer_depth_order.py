"""Regression tests: nearest colored geometry must occlude a farther gray layer."""
from __future__ import annotations

import numpy as np
import pytest

from eval.scorers.g_renderer import render_four_view


def _cube(vertices, faces, center, half, color, face_colors, vertex_colors):
    x, y, z = center
    h = half
    start = len(vertices)
    vertices.extend([
        [x-h, y-h, z-h], [x+h, y-h, z-h], [x+h, y+h, z-h], [x-h, y+h, z-h],
        [x-h, y-h, z+h], [x+h, y-h, z+h], [x+h, y+h, z+h], [x-h, y+h, z+h],
    ])
    local_faces = [
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7],
    ]
    for f in local_faces:
        faces.append([start + i for i in f])
        face_colors.append(color)
    vertex_colors.extend([color] * 8)


def _mesh_fixture():
    vertices, faces, face_colors, vertex_colors = [], [], [], []
    gray = [150, 150, 150]
    red = [235, 35, 25]
    # Three far-side sheets cover the same orthographic projections.  The red
    # foreground block sits toward (+X,+Y,+Z), in front of each from its view.
    for axis in range(3):
        corners = []
        for a, b in [(-0.75, -0.75), (0.75, -0.75), (0.75, 0.75), (-0.75, 0.75)]:
            p = [0.0, 0.0, 0.0]
            p[axis] = -0.58
            other = [i for i in range(3) if i != axis]
            p[other[0]], p[other[1]] = a, b
            corners.append(p)
        base = len(vertices)
        vertices.extend(corners)
        faces.extend([[base, base+1, base+2], [base, base+2, base+3]])
        face_colors.extend([gray, gray])
        vertex_colors.extend([gray] * 4)
    _cube(vertices, faces, (0.34, 0.34, 0.34), 0.17, red, face_colors, vertex_colors)
    return {"vertices": vertices, "faces": faces, "colors": face_colors}


def _voxel_fixture():
    occupied = []
    gray = [150, 150, 150]
    red = [235, 35, 25]
    # Disjoint far sheets at index 2; the red block is toward the camera on
    # all three positive principal axes and overlaps each sheet in projection.
    for y in range(3, 22):
        for z in range(3, 22):
            occupied.append([2, y, z, *gray])
    for x in range(3, 22):
        for z in range(3, 22):
            occupied.append([x, 2, z, *gray])
    for x in range(3, 22):
        for y in range(3, 22):
            occupied.append([x, y, 2, *gray])
    for x in range(15, 19):
        for y in range(15, 19):
            for z in range(15, 19):
                occupied.append([x, y, z, *red])
    return {"resolution": 24, "occupied": occupied}


def _a1_fixture():
    # A broad far gray ellipsoid and a nearer red ellipsoid overlap in all four
    # projections. Protocol rows: center(centi), scale(log2 quarter steps),
    # quaternion(wxyz, hundredths), RGB.
    gray = [0, 0, 0, 34, 34, 34, 100, 0, 0, 0, 150, 150, 150]
    red = [34, 34, 34, 27, 27, 27, 100, 0, 0, 0, 235, 35, 25]
    return {"rows": [gray[:] for _ in range(20)] + [red[:] for _ in range(20)]}


@pytest.mark.parametrize("mode,obj", [
    ("M1", _mesh_fixture()),
    ("V1", _voxel_fixture()),
    ("A1", _a1_fixture()),
])
def test_near_red_geometry_wins_z_buffer_in_every_view(mode, obj):
    sheet = np.asarray(render_four_view(obj, mode, panel_size=256).convert("RGB"))
    # Red chroma survives Lambertian shading. Exclude the lower-left axis
    # triad and upper-left title label from each panel.
    red = (sheet[:, :, 0] > 1.6 * sheet[:, :, 1]) & (sheet[:, :, 0] > 1.4 * sheet[:, :, 2])
    for row in range(2):
        for col in range(2):
            y0, y1 = row * 256, (row + 1) * 256
            x0, x1 = col * 256, (col + 1) * 256
            roi = red[y0 + 28:y1 - 38, x0 + 36:x1 - 12]
            assert int(roi.sum()) >= 8, f"{mode} panel {(row, col)} hid the near red object"
