"""Mock VLM prior that returns Gaussian distributions over mass and friction."""
import re
import numpy as np
from typing import Tuple, Optional
import ollama

# ---------------------------------------------------------------------------
# Mock priors based on object class (fallback when Ollama is unavailable)
# ---------------------------------------------------------------------------
MOCK_PRIORS = {
    "foam_brick":      {"mass_mean": 0.05, "mass_std": 0.02, "mu_mean": 0.25, "mu_std": 0.08},
    "sugar_box":       {"mass_mean": 0.50, "mass_std": 0.10, "mu_mean": 0.40, "mu_std": 0.10},
    "mustard_bottle":  {"mass_mean": 0.60, "mass_std": 0.12, "mu_mean": 0.35, "mu_std": 0.10},
    "tuna_fish_can":   {"mass_mean": 0.20, "mass_std": 0.05, "mu_mean": 0.30, "mu_std": 0.08},
    "pudding_box":     {"mass_mean": 0.40, "mass_std": 0.08, "mu_mean": 0.45, "mu_std": 0.10},
    "pitcher_base":    {"mass_mean": 0.80, "mass_std": 0.15, "mu_mean": 0.35, "mu_std": 0.10},
    "windex_bottle":   {"mass_mean": 0.70, "mass_std": 0.12, "mu_mean": 0.30, "mu_std": 0.08},
    "mug":             {"mass_mean": 0.35, "mass_std": 0.08, "mu_mean": 0.40, "mu_std": 0.10},
    "plate":           {"mass_mean": 0.30, "mass_std": 0.07, "mu_mean": 0.20, "mu_std": 0.05},
    "power_drill":     {"mass_mean": 1.20, "mass_std": 0.20, "mu_mean": 0.35, "mu_std": 0.10},
    "tennis_ball":     {"mass_mean": 0.06, "mass_std": 0.01, "mu_mean": 0.50, "mu_std": 0.15},
    "cups":            {"mass_mean": 0.15, "mass_std": 0.05, "mu_mean": 0.25, "mu_std": 0.08},
    "wood_blocks":     {"mass_mean": 0.25, "mass_std": 0.07, "mu_mean": 0.40, "mu_std": 0.10},
    "books":           {"mass_mean": 0.50, "mass_std": 0.15, "mu_mean": 0.45, "mu_std": 0.10},
    "bowl":            {"mass_mean": 0.40, "mass_std": 0.10, "mu_mean": 0.20, "mu_std": 0.06},
    "coke_bottle":     {"mass_mean": 0.50, "mass_std": 0.10, "mu_mean": 0.15, "mu_std": 0.05},
    "glass_bottle":    {"mass_mean": 0.60, "mass_std": 0.12, "mu_mean": 0.15, "mu_std": 0.05},
    "soft_toy":        {"mass_mean": 0.20, "mass_std": 0.08, "mu_mean": 0.60, "mu_std": 0.15},
    "vase":            {"mass_mean": 0.50, "mass_std": 0.15, "mu_mean": 0.25, "mu_std": 0.08},
    "volley_ball":     {"mass_mean": 0.30, "mass_std": 0.05, "mu_mean": 0.55, "mu_std": 0.15},
    "wine_glass":      {"mass_mean": 0.25, "mass_std": 0.08, "mu_mean": 0.15, "mu_std": 0.05},
    "default":         {"mass_mean": 0.50, "mass_std": 0.25, "mu_mean": 0.35, "mu_std": 0.15},
}


def _normalize_class(name: str) -> str:
    """Map raw asset names to canonical class keys."""
    name = name.lower()
    for key in MOCK_PRIORS:
        if key in name:
            return key
    return "default"


def _parse_ollama_response(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Extract mass (kg) and friction coefficient from LLM text."""
    mass, mu = None, None
    # Look for patterns like "mass: 0.5 kg" or "0.5 kg" or "mass is approximately 0.5"
    m_mass = re.search(r"mass[^\d]*(\d+\.?\d*)\s*kg", text, re.IGNORECASE)
    if m_mass:
        mass = float(m_mass.group(1))
    m_mu = re.search(r"friction[^\d]*(\d+\.?\d*)", text, re.IGNORECASE)
    if m_mu:
        mu = float(m_mu.group(1))
    return mass, mu


def get_vlm_prior(object_class: str,
                  use_ollama: bool = True,
                  model: str = "llava:latest") -> Tuple[np.ndarray, np.ndarray]:
    """
    Return a Gaussian prior over (mass, friction) as (mean, covariance).

    Parameters
    ----------
    object_class : str
        Object name / class (e.g. "061_foam_brick").
    use_ollama : bool
        If True, try to query the local Ollama instance.
    model : str
        Ollama model tag.

    Returns
    -------
    mean : np.ndarray, shape (2,)
        [mass_mean, mu_mean]
    cov : np.ndarray, shape (2, 2)
        Diagonal covariance matrix.
    """
    key = _normalize_class(object_class)
    mock = MOCK_PRIORS.get(key, MOCK_PRIORS["default"])

    if use_ollama:
        try:
            prompt = (
                f"Estimate the mass (in kg) and the kinetic friction coefficient "
                f"for pushing a '{object_class}' on a wooden table. "
                f"Respond with exactly two numbers: mass in kg and friction coefficient. "
                f"Example: 'mass: 0.5 kg, friction: 0.3'"
            )
            resp = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.2, "num_predict": 60},
            )
            text = resp["message"]["content"]
            mass_est, mu_est = _parse_ollama_response(text)

            if mass_est is not None and mu_est is not None:
                # Use Ollama estimate but keep conservative mock std for safety
                mean = np.array([mass_est, mu_est])
                cov = np.diag([mock["mass_std"] ** 2, mock["mu_std"] ** 2])
                return mean, cov
        except Exception as e:
            print(f"[VLM] Ollama query failed ({e}), falling back to mock prior.")

    # Fallback / mock mode
    mean = np.array([mock["mass_mean"], mock["mu_mean"]])
    cov = np.diag([mock["mass_std"] ** 2, mock["mu_std"] ** 2])
    return mean, cov


def get_fixed_guess_prior() -> Tuple[np.ndarray, np.ndarray]:
    """Return a generic fixed guess prior (uninformed)."""
    mean = np.array([0.5, 0.35])
    cov = np.diag([0.3 ** 2, 0.2 ** 2])
    return mean, cov


def get_uninformed_prior() -> Tuple[np.ndarray, np.ndarray]:
    """Return a very broad (uninformed) prior."""
    mean = np.array([0.5, 0.35])
    cov = np.diag([1.0 ** 2, 0.5 ** 2])
    return mean, cov
