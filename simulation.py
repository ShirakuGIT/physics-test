"""MuJoCo simulation wrapper for a box-pushing task using real assets."""
import numpy as np
import mujoco
from typing import Optional

from assets_loader import build_mjcf


class PushSim:
    """
    Lightweight wrapper around MuJoCo for the push task.
    Uses real mesh assets from the assets/ folder.
    """

    def __init__(self,
                 class_name: str,
                 true_mass: float,
                 true_mu: float,
                 push_height_ratio: float = 0.7,
                 seed: Optional[int] = None):
        self.class_name = class_name
        self.true_mass = true_mass
        self.true_mu = true_mu
        self.model, self.info = build_mjcf(
            class_name,
            true_mass=true_mass,
            true_mu=true_mu,
            push_height_ratio=push_height_ratio,
        )
        self.data = mujoco.MjData(self.model)
        if seed is not None:
            np.random.seed(seed)

        self.box_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "box")
        self.box_dofadr = self.model.body_dofadr[self.box_id]

        # Measurement noise std
        self.acc_noise_std = 0.15  # m/s^2

        # Push geometry from actual mesh
        self.push_height = self.info["push_height"]
        self.box_halfwidth = self.info["width"] / 2.0
        self.box_height = self.info["height"]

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
        # COM z is approximately at body origin z (which is height/2 above table)
        # Push point z relative to COM:
        z_offset = self.push_height - (self.box_height / 2.0)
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
        # Body z-axis in world frame
        rz = 1.0 - 2.0 * (x ** 2 + y ** 2)
        angle = np.degrees(np.arccos(np.clip(rz, -1.0, 1.0)))
        return angle > threshold_deg

    def reset(self):
        """Reset simulation to initial state."""
        mujoco.mj_resetData(self.model, self.data)
        self._settle()
