"""Extended Kalman Filter for online mass and friction estimation."""
import numpy as np
from typing import Tuple


class PushEKF:
    """
    EKF that estimates [mass, friction] from force and acceleration measurements.

    Measurement model (during sliding):
        a = F / m - mu * g
    where F is the applied push force, a is the measured linear acceleration,
    m is the object mass, mu is the kinetic friction coefficient, and g is gravity.
    """

    def __init__(self,
                 prior_mean: np.ndarray,
                 prior_cov: np.ndarray,
                 process_noise: float = 1e-4,
                 measurement_noise: float = 0.05):
        """
        Parameters
        ----------
        prior_mean : np.ndarray, shape (2,)
            Initial estimate [mass, mu].
        prior_cov : np.ndarray, shape (2, 2)
            Initial covariance.
        process_noise : float
            Diagonal process noise added to covariance at each predict step.
        measurement_noise : float
            Variance of the acceleration measurement.
        """
        self.x = prior_mean.copy().astype(float)   # state [m, mu]
        self.P = prior_cov.copy().astype(float)    # covariance
        self.Q = np.eye(2) * process_noise
        self.R = measurement_noise                 # scalar measurement noise
        self.g = 9.81

    def predict(self) -> None:
        """Prediction step (parameters are assumed constant)."""
        self.P = self.P + self.Q

    def update(self, force: float, acc: float) -> None:
        """
        Update step with a new (force, acceleration) pair.

        The sliding model a = F/m - mu*g is only valid when the object is
        actually moving. If acceleration is near zero while force is applied,
        the object is likely stuck (static friction regime) and we skip the
        update to avoid biasing the estimates.
        """
        # Skip update in static-friction regime
        if abs(acc) < 0.15 and abs(force) > 0.0:
            return

        m, mu = self.x
        if m <= 0.01:
            m = 0.01  # guard against division by zero

        # Measurement prediction h(x)
        h = force / m - mu * self.g

        # Jacobian H = [dh/dm, dh/dmu]
        H = np.array([-force / (m ** 2), -self.g])

        # Innovation
        y = acc - h

        # Innovation covariance
        S = H @ self.P @ H + self.R

        # Kalman gain
        K = self.P @ H / S

        # State update
        self.x = self.x + K * y

        # Joseph-form covariance update for better numerical stability
        I_KH = np.eye(2) - np.outer(K, H)
        self.P = I_KH @ self.P @ I_KH.T + np.outer(K, K) * self.R

        # Enforce physical bounds
        self.x[0] = np.clip(self.x[0], 0.01, 5.0)
        self.x[1] = np.clip(self.x[1], 0.01, 2.0)

    def get_belief(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return current mean and covariance."""
        return self.x.copy(), self.P.copy()
    
    
