"""Render-only XYZ gantry linkages driven by the trained slide coordinates.

The training model puts all three slide joints on the effector body. These
scene primitives illustrate a serial Cartesian mechanism without adding mass,
collisions, joints, observations, or forces to the MuJoCo model.
"""
import mujoco
import numpy as np

SLIDE_COLORS = {"X": (0.96, .61, .08, 1), "Y": (.08, .75, .43, 1), "Z": (.22, .52, .98, 1)}


def add_slide_linkages(scene, position):
    x, y, z = map(float, position)

    def geom(kind, center, size, color, label):
        if scene.ngeom >= scene.maxgeom:
            raise RuntimeError("Insufficient scene capacity for the robot linkage visual")
        result = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(result, kind, np.asarray(size, dtype=float),
            np.asarray(center, dtype=float), np.eye(3).ravel(), np.asarray(color, dtype=np.float32))
        result.label = label
        scene.ngeom += 1
        return result

    def rod(start, end, radius, color, label):
        result = geom(mujoco.mjtGeom.mjGEOM_CYLINDER, [0,0,0], [radius, radius, radius], color, label)
        mujoco.mjv_connector(result, mujoco.mjtGeom.mjGEOM_CYLINDER, radius,
                             np.asarray(start,dtype=float), np.asarray(end,dtype=float))

    gray = (.55, .59, .65, 1)
    geom(mujoco.mjtGeom.mjGEOM_BOX, [.04,-.30,.02], [.045,.045,.02], gray, "Fixed base")
    rod([.04,-.30,.04], [.04,-.30,.64], .013, gray, "Fixed support")
    rod([.04,-.30,.64], [.48,-.30,.64], .012, SLIDE_COLORS["X"], "X guide")
    geom(mujoco.mjtGeom.mjGEOM_BOX, [x,-.30,.64], [.024,.024,.023], SLIDE_COLORS["X"], "X carriage")
    rod([x,-.30,.64], [x,.50,.64], .010, SLIDE_COLORS["Y"], "Y guide")
    geom(mujoco.mjtGeom.mjGEOM_BOX, [x,y,.64], [.023,.023,.026], SLIDE_COLORS["Y"], "Y carriage")
    rod([x,y,.61], [x,y,z], .010, SLIDE_COLORS["Z"], "Z sliding linkage")
    geom(mujoco.mjtGeom.mjGEOM_BOX, [x,y,.58], [.016,.016,.043], SLIDE_COLORS["Z"], "Z sleeve")


def render_robot(env, show_linkages=True):
    """Draw the current physical state, optionally with illustrative slide links."""
    frame = env.render()
    if not show_linkages:
        return frame
    scene = env._renderer.scene
    first = scene.ngeom
    add_slide_linkages(scene, env.data.qpos[:3])
    # The notebook legend identifies the axes; floating labels overlap in 3D.
    for i in range(first, scene.ngeom):
        scene.geoms[i].label = ""
    return env._renderer.render().copy()
