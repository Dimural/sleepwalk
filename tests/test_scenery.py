import mujoco
import numpy as np
import pytest

pytest.importorskip("mujoco.rendering.filament.renderer")  # not in every MuJoCo build

from env import Env
from terrain import CELL, HALF, N


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_scenery_changes_nothing_but_the_picture(seed):
    plain, dressed = Env(seed), Env(seed, scenery=True)
    a, b = [e.reset(np.random.default_rng(0)) for e in (plain, dressed)]
    rng = np.random.default_rng(1)
    for _ in range(200):
        assert np.array_equal(a, b)
        action = rng.uniform(-1, 1, 11)
        a, b = plain.step(action)[0], dressed.step(action)[0]

    # The drawn ground passes through the points of the physics grid.
    m, d = dressed.model, dressed.data
    geom = next(g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                and m.mesh(m.geom_dataid[g]).name == "arena")
    mesh = m.mesh(m.geom_dataid[geom])
    points = m.mesh_vert[mesh.vertadr[0]:mesh.vertadr[0] + mesh.vertnum[0]]
    world = points @ d.geom_xmat[geom].reshape(3, 3).T + d.geom_xpos[geom]
    col, row = np.rint((world[:, :2] + HALF) / CELL).astype(int).T
    assert len(world) == N * N
    assert np.allclose(world[:, 2], plain.heights[row, col], atol=1e-4)
