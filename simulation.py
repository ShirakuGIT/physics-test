"""MuJoCo simulation wrapper for a box-pushing task."""
import numpy as np
import mujoco
from typing import Optional


# ---------------------------------------------------------------------------
# Default object geometry (approximate YCB-like boxes)
# ---------------------------------------------------------------------------
BOX_SIZE = np.array([0.06, 0.10, 0.15])   # half-size in MuJoCo (w, d, h)
BOX_DENSITY = 500.0                        # kg/m^3 baseline


def make_model(true_mass: float,
               true_mu: float,
               box_size: np.ndarray = BOX_SIZE,
               table_size: np.ndarray = np.array([1.0, 1.0, 0.02]),
               integrator: str = "Euler") -> mujoco.MjModel:
    """
    Build a MuJoCo model with a box on a table.

    Parameters
    ----------
    true_mass : float
        Desired mass of the box (kg).
    true_mu : float
        Sliding friction coefficient between box and table.
    box_size : np.ndarray
        Half-size of the box [x, y, z] (m).
    table_size : np.ndarray
        Half-size of the table [x, y, z] (m).
    integrator : str
        MuJoCo integrator name.

    Returns
    -------
    model : mujoco.MjModel
    """
    # Compute inertia for a solid box with the given mass
    w, d, h = box_size * 2.0  # full sizes
    mass = true_mass
    ixx = (1.0 / 12.0) * mass * (h ** 2 + d ** 2)
    iyy = (1.0 / 12.0) * mass * (w ** 2 + h ** 2)
    izz = (1.0 / 12.0) * mass * (w ** 2 + d ** 2)

    xml = f"""
    <mujoco model="push_box">
      <compiler angle="radian" autolimits="true"/>
      <option timestep="0.002" integrator="{integrator}" gravity="0 0 -9.81">
        <flag warmstart="enable"/>
      </option>
      <statistic center="0 0 0.1" extent="0.5"/>

      <asset>
        <texture type="2d" name="table_tex" builtin="checker" rgb1="0.9 0.9 0.9"
                 rgb2="0.7 0.7 0.7" width="512" height="512"/>
        <material name="table_mat" texture="table_tex" texrepeat="5 5" reflectance="0.1"/>
        <material name="box_mat" rgba="0.8 0.3 0.3 1"/>
      </asset>

      <worldbody>
        <light pos="0 0 1.5" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
        <camera name="top" pos="0 -0.8 0.6" xyaxes="1 0 0 0 0.6 0.8"/>

        <!-- Table -->
        <body name="table" pos="0 0 -{table_size[2]}">
          <geom name="table_geom" type="box" size="{table_size[0]} {table_size[1]} {table_size[2]}"
                material="table_mat" friction="100 0.005 0.0001"
                contype="1" conaffinity="1"/>
        </body>

        <!-- Box -->
        <body name="box" pos="0 0 {box_size[2] + 0.001}">
          <freejoint name="box_joint"/>
          <inertial pos="0 0 0" mass="{mass}" diaginertia="{ixx} {iyy} {izz}"/>
          <geom name="box_geom" type="box" size="{box_size[0]} {box_size[1]} {box_size[2]}"
                material="box_mat" friction="{true_mu} 0.005 0.0001"
                contype="1" conaffinity="1" solref="0.01 1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    return model


class PushSim:
    """
    Lightweight wrapper around MuJoCo for the push task.
    """

    def __init__(self, true_mass: float, true_mu: float, seed: Optional[int] = None):
        self.true_mass = true_mass
        self.true_mu = true_mu
        self.model = make_model(true_mass, true_mu)
        self.data = mujoco.MjData(self.model)
        if seed is not None:
            np.random.seed(seed)

        self.box_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_dofadr = self.model.body_dofadr[self.box_id]

        # Measurement noise std
        self.acc_noise_std = 0.15  # m/s^2

        # Push geometry
        self.push_height = 0.7 * (BOX_SIZE[2] * 2.0)  # 70% of box height
        self.box_halfwidth = BOX_SIZE[0]

        # Reset data
        mujoco.mj_resetData(self.model, self.data)
        # Let box settle
        self._settle()

    def _settle(self, steps: int = 500):
        """Run physics forward with zero external force to let contacts settle."""
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)

    def get_state(self) -> dict:
        """Return current box state."""
        qpos = self.data.qpos[self.box_dofadr:self.box_dofadr + 7]
        qvel = self.data.qvel[self.box_dofadr:self.box_dofadr + 6]
        pos = qpos[:3].copy()
        quat = qpos[3:7].copy()
        vel = qvel[:3].copy()
        acc = self.data.qacc[self.box_dofadr:self.box_dofadr + 3].copy()
        return {
            "pos": pos,
            "quat": quat,
            "vel": vel,
            "acc": acc,
        }

    def apply_push(self, force: float) -> float:
        """
        Apply a push force in +x direction at the side face, at push_height.

        Returns the noisy measured acceleration along x.
        """
        fx = force
        # COM z is approximately BOX_SIZE[2] (box half-height)
        z_offset = self.push_height - BOX_SIZE[2]
        ty = z_offset * fx

        self.data.xfrc_applied[self.box_id, :] = [fx, 0.0, 0.0, 0.0, ty, 0.0]
        mujoco.mj_step(self.model, self.data)
        self.data.xfrc_applied[self.box_id, :] = 0.0  # clear for next step

        # Measure noisy acceleration
        acc_x = self.data.qacc[self.box_dofadr] + np.random.normal(0.0, self.acc_noise_std)
        return float(acc_x)

    def check_toppled(self, threshold_deg: float = 30.0) -> bool:
        """Check if the box has toppled by examining its z-axis orientation."""
        state = self.get_state()
        quat = state["quat"]
        w, x, y, z = quat
        rz = 1.0 - 2.0 * (x ** 2 + y ** 2)
        angle = np.degrees(np.arccos(np.clip(rz, -1.0, 1.0)))
        return angle > threshold_deg

    def reset(self):
        """Reset simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)
        self._settle()
