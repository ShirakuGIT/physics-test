"""Safe push controller using current belief to set push force."""
import numpy as np
from typing import Tuple


class SafePushController:
    """
    Controller that:
      1. Chooses a push force based on estimated mass & friction.
      2. Aborts if topple risk exceeds a threshold.
    """

    def __init__(self,
                 target_distance: float = 0.5,
                 topple_threshold: float = 0.9,
                 push_height: float = 0.07,
                 box_width: float = 0.10,
                 safety_margin: float = 1.3):
        """
        Parameters
        ----------
        target_distance : float
            Desired translation along the push axis (m).
        topple_threshold : float
            Maximum allowed topple-risk ratio (0-1).
        push_height : float
            Height at which the box is pushed above table surface (m).
        box_width : float
            Width of the box along the axis perpendicular to push (m).
        safety_margin : float
            Extra margin multiplier on top of the minimum force needed to
            overcome friction.
        """
        self.target_distance = target_distance
        self.topple_threshold = topple_threshold
        self.push_height = push_height
        self.box_width = box_width
        self.safety_margin = safety_margin
        self.g = 9.81

    def compute_force(self, mass: float, mu: float) -> float:
        """
        Compute a desired push force.

        Strategy:
          - Must exceed static friction: F > mu * m * g.
          - Use a safety margin.
          - Cap at a reasonable value to avoid damage.
        """
        min_force = mu * mass * self.g
        desired = self.safety_margin * min_force
        # Also add a small term proportional to mass to guarantee motion
        desired += 0.5 * mass
        # Hard floor: need at least enough force to overcome stiction/noise
        desired = max(desired, 2.0)
        return float(np.clip(desired, 0.0, 20.0))

    def topple_risk(self, mass: float, force: float) -> float:
        """
        Compute the topple risk ratio.

        Toppling occurs when the applied torque exceeds restoring torque:
            F * h_push > m * g * (w / 2)
        Risk = F * h_push / (m * g * w / 2)
        """
        if mass <= 0:
            return float('inf')
        restoring = mass * self.g * (self.box_width / 2.0)
        applied = force * self.push_height
        return applied / restoring

    def step(self, belief_mean: np.ndarray, distance_moved: float) -> Tuple[float, bool, str]:
        """
        Parameters
        ----------
        belief_mean : np.ndarray, shape (2,)
            [estimated_mass, estimated_friction].
        distance_moved : float
            Current translation achieved.

        Returns
        -------
        force : float
            Force to apply (0 if aborted or target reached).
        active : bool
            True if the trial should continue.
        status : str
            One of {'pushing', 'target_reached', 'topple_risk', 'slipped'}.
        """
        mass, mu = belief_mean

        if distance_moved >= self.target_distance:
            return 0.0, False, "target_reached"

        force = self.compute_force(mass, mu)
        risk = self.topple_risk(mass, force)

        if risk > self.topple_threshold:
            return 0.0, False, "topple_risk"

        return force, True, "pushing"
