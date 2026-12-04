import mujoco
import numpy as np

from ddpg.robot_visual import add_slide_linkages
from ddpg.tasks import CartesianTask


def test_linkages_follow_xyz_without_changing_training_state():
    env = CartesianTask("door")
    try:
        env.reset(seed=0)
        original_qpos, original_qvel = env.data.qpos.copy(), env.data.qvel.copy()
        original_mass = env.model.body_mass.copy()
        original_counts = env.model.nq, env.model.nv, env.model.ngeom
        for position in ([.1, -.1, .2], [.4, .3, .5]):
            scene = mujoco.MjvScene(env.model, maxgeom=32)
            add_slide_linkages(scene, position)
            geoms = {scene.geoms[i].label: scene.geoms[i] for i in range(scene.ngeom)}
            x,y,z = position
            np.testing.assert_allclose(geoms["X carriage"].pos, [x,-.3,.64])
            np.testing.assert_allclose(geoms["Y carriage"].pos, [x,y,.64])
            np.testing.assert_allclose(geoms["Z sliding linkage"].pos, [x,y,(.61+z)/2])
        np.testing.assert_array_equal(env.data.qpos, original_qpos)
        np.testing.assert_array_equal(env.data.qvel, original_qvel)
        np.testing.assert_array_equal(env.model.body_mass, original_mass)
        assert (env.model.nq, env.model.nv, env.model.ngeom) == original_counts
    finally:
        env.close()
