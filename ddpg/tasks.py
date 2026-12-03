"""Small 3D MuJoCo learning tasks; not the paper's articulated robot model."""
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np


def door_progress_reward(old_angle, angle, old_distance, distance, action, success, gamma=0.98):
    """Discount-consistent shaping; partial opening cannot pay a living reward."""
    def potential(q, d):
        return 10 * np.clip(q / (np.pi / 4), 0, 1) - 2 * np.clip(d, 0, 1)
    before = potential(old_angle, old_distance)
    after = 0.0 if success else potential(angle, distance)
    progress = float(gamma * after - before)
    time_cost = -0.1
    control_cost = -0.01 * float(action @ action)
    completion = 50.0 if success else 0.0
    components = dict(reward_progress=progress, reward_time=time_cost,
                      reward_control=control_cost, reward_completion=completion)
    return sum(components.values()), components


class CartesianTask(gym.Env):
    """A velocity-controlled XYZ end effector with physical door contact.

    No expert controller, demonstration data, or direct door actuator is used.
    All policy actions control only the three end-effector slide joints.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 25}

    def __init__(self, task="reach3d", render_mode=None, horizon=100, tolerance=0.025,
                 door_reward_version="progress_v2"):
        if task not in ("reach3d", "door"):
            raise ValueError("Task must be reach3d or door")
        if render_mode not in (None, "rgb_array") or horizon < 1 or tolerance <= 0:
            raise ValueError("Invalid rendering, horizon, or tolerance")
        self.task, self.render_mode = task, render_mode
        if door_reward_version not in ("legacy_v1", "progress_v2"):
            raise ValueError("Unknown door reward version")
        self.door_reward_version = door_reward_version
        self.horizon, self.tolerance = horizon, tolerance
        self.open_angle = np.pi / 4  # 45 degrees, held for five control steps
        self.frame_skip = 10
        self.dt = 0.04
        self._renderer = None
        door = '''
          <body name="door" pos="0 0 0">
            <joint name="hinge" type="hinge" axis="0 0 1" range="0 1.6" damping="0.6"/>
            <geom name="panel" type="box" pos="0.2 0 0.25" size="0.2 0.015 0.24"
                  mass="0.8" rgba="0.24 0.52 0.7 1"/>
            <site name="handle" pos="0.32 -0.035 0.25" size="0.025" rgba="1 0.75 0.15 1"/>
          </body>''' if task == "door" else ""
        xml = f'''<mujoco model="cartesian_{task}">
          <compiler angle="radian"/>
          <option timestep="0.004" gravity="0 0 0" integrator="implicitfast"/>
          <visual><global offwidth="640" offheight="480"/></visual>
          <worldbody>
            <light pos="0 -0.5 2"/>
            <camera name="overview" pos="1 -1.3 1" xyaxes="0.79 0.61 0 -0.3 0.39 0.87"/>
            <geom type="plane" pos="0 0 0" size="1 1 0.01" rgba="0.12 0.15 0.2 1"/>
            <geom type="cylinder" pos="0 0 0.25" size="0.016 0.25" rgba="0.7 0.7 0.7 1"
                  contype="0" conaffinity="0"/>
            <site name="target" pos="0.3 0.2 0.3" size="0.025" rgba="0.2 0.9 0.4 0.7"/>
            <body name="effector">
              <joint name="x" type="slide" axis="1 0 0" range="0.04 0.48" damping="0.5"/>
              <joint name="y" type="slide" axis="0 1 0" range="-0.3 0.5" damping="0.5"/>
              <joint name="z" type="slide" axis="0 0 1" range="0.08 0.52" damping="0.5"/>
              <geom type="sphere" size="0.035" mass="0.3" rgba="0.95 0.3 0.2 1"/>
            </body>
            {door}
          </worldbody>
          <actuator>
            <velocity joint="x" kv="15" ctrlrange="-0.4 0.4" forcerange="-10 10"/>
            <velocity joint="y" kv="15" ctrlrange="-0.4 0.4" forcerange="-10 10"/>
            <velocity joint="z" kv="15" ctrlrange="-0.4 0.4" forcerange="-10 10"/>
          </actuator>
        </mujoco>'''
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(-1.0, 1.0, (3,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (14,), np.float32)

    def _observation(self):
        goal = self.target if self.task == "reach3d" else self.data.site("handle").xpos.copy()
        angle = self.data.qpos[3] if self.task == "door" else 0.0
        velocity = self.data.qvel[3] if self.task == "door" else 0.0
        return np.concatenate((self.data.qpos[:3], self.data.qvel[:3], goal,
                               goal - self.data.qpos[:3], [angle, velocity])).astype(np.float32)

    def _info(self):
        distance = float(np.linalg.norm(self._observation()[9:12]))
        angle = float(self.data.qpos[3]) if self.task == "door" else 0.0
        return dict(distance=distance, door_angle=angle, is_success=self.hold >= 5,
                    target=self.target.tolist(), effector=self.data.qpos[:3].copy())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.steps, self.hold = 0, 0
        if self.task == "reach3d":
            self.data.qpos[:3] = [0.25, -0.12, 0.27]
            self.target = self.np_random.uniform([0.12, -0.05, 0.15], [0.4, 0.32, 0.42])
        else:
            self.data.qpos[:3] = self.np_random.uniform([0.29, -0.12, 0.22], [0.34, -0.09, 0.28])
            self.target = np.array([0.32, 0, 0.25])
        self.model.site("target").pos[:] = self.target
        self.model.site("target").rgba[3] = 0.7 if self.task == "reach3d" else 0.0
        mujoco.mj_forward(self.model, self.data)
        return self._observation(), self._info()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("Expected three finite actions")
        action = np.clip(action, -1, 1)
        old_angle = float(self.data.qpos[3]) if self.task == "door" else 0.0
        old_distance = self._info()["distance"]
        self.data.ctrl[:] = action * 0.4
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)
        mujoco.mj_forward(self.model, self.data)
        self.steps += 1
        info = self._info()
        reached = info["distance"] <= self.tolerance if self.task == "reach3d" else info["door_angle"] >= self.open_angle
        self.hold = self.hold + 1 if reached else 0
        success = self.hold >= 5
        if self.task == "reach3d":
            reward = -5 * info["distance"] - 0.01 * float(action @ action)
        elif self.door_reward_version == "legacy_v1":
            reward = (-2 * info["distance"] + 2 * info["door_angle"]
                      + 10 * (info["door_angle"] - old_angle) - 0.01 * float(action @ action))
        else:
            reward, components = door_progress_reward(old_angle, info["door_angle"], old_distance,
                                                       info["distance"], action, success)
        if self.task == "reach3d" or self.door_reward_version == "legacy_v1":
            reward += 5.0 if success else 0.0
        result_info = self._info()
        if self.task == "door" and self.door_reward_version == "progress_v2":
            result_info.update(components)
        return self._observation(), reward, success, self.steps >= self.horizon and not success, result_info

    def render(self):
        if self.render_mode != "rgb_array":
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._renderer.update_scene(self.data, camera="overview")
        return self._renderer.render().copy()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
