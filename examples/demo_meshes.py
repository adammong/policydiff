"""Shrink a recording's embedded robot meshes so it can ship as a bundled demo.

Used by example_humanoid.py and example_bimanual.py. Requires
``pip install fast-simplification``.
"""

import numpy as np


def shrink(run, *, max_faces=1500, digits=5):
    """Decimate each mesh to at most ``max_faces`` triangles and round coordinates.

    MuJoCo Menagerie meshes are scanned or CAD-exported at full resolution. The
    viewer only needs a recognisable silhouette, so decimating keeps a demo to a
    few megabytes. Poses and joint positions are rounded to ``digits`` decimals
    (10 µm at the default), well below anything visible.
    """
    import fast_simplification

    for mesh in run.model["meshes"].values():
        verts = np.asarray(mesh["vertices"], dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(mesh["faces"], dtype=np.int64).reshape(-1, 3)
        if len(faces) > max_faces:
            verts, faces = fast_simplification.simplify(
                verts, faces, target_reduction=1 - max_faces / len(faces)
            )
        mesh["vertices"] = np.round(verts.astype(float), digits).ravel().tolist()
        mesh["faces"] = np.asarray(faces).ravel().tolist()
    run.motion["poses"] = np.round(run.motion["poses"], digits).tolist()
    run.motion["qpos"] = np.round(run.motion["qpos"], digits).tolist()
    run.frames = [
        [round(v, digits) if isinstance(v, float) else v for v in row]
        for row in run.frames
    ]
    return run
