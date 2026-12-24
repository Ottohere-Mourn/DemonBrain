#!/usr/bin/env python3
"""Verify the published HD render bundle without modifying any files.

This is a deterministic integrity/projection-convention check, not the image
renderer.  The one-off rendering source used for these PNGs was not retained
in the current workspace; see the delivery note before claiming regeneration.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest_sha256.json"


def projection_basis(eye, up_hint):
    """Same right-handed orthogonal camera convention as g_renderer.py."""
    import numpy as np

    eye = np.asarray(eye, dtype=float)
    up_hint = np.asarray(up_hint, dtype=float)
    forward = -eye / np.linalg.norm(eye)
    right = np.cross(forward, up_hint)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    basis = np.stack([right, up, -forward])
    assert np.allclose(basis @ basis.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(basis) > 0.999999
    return basis


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items = manifest["items"]
    assert manifest["count"] == len(items) == 108
    for eye, up in [
        ((0, 0, 1), (0, 1, 0)),
        ((1, 0, 0), (0, 1, 0)),
        ((0, 1, 0), (0, 0, -1)),
        ((1, 1, 1), (0, 1, 0)),
    ]:
        projection_basis(eye, up)
    for item_id, meta in items.items():
        path = ROOT / meta["filename"]
        assert path.is_file() and path.stat().st_size > 0, item_id
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == meta["sha256"], item_id
        with Image.open(path) as im:
            assert im.size == (meta["width"], meta["height"]), item_id
            im.verify()
        assert 0.0 < meta["foreground_pixel_fraction"] < 1.0, item_id
    print(f"verified {len(items)}/108 PNG hashes, dimensions, and orthographic basis")


if __name__ == "__main__":
    main()
