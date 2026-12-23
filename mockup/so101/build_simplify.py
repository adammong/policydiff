import numpy as np


def simplify(mesh, cell=.003):
    v = np.array(mesh['vertices']).reshape(-1, 3); f = np.array(mesh['faces']).reshape(-1, 3)
    _, first, inv = np.unique(np.round(v / cell).astype(int), axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel(); c = np.stack([np.bincount(inv, v[:, k]) for k in range(3)], 1) / np.bincount(inv)[:, None]
    f = inv[f]; f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    f = f[np.unique(np.sort(f, 1), axis=0, return_index=True)[1]]
    return dict(vertices=c.round(4).ravel().tolist(), faces=f.ravel().tolist())


