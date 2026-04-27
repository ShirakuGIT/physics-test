"""Evaluation loop comparing control conditions across randomized trials."""
import numpy as np
from dataclasses import dataclass
from typing import List, Dict, Callable, Tuple, Optional

from simulation import PushSim
from controller import SafePushController
from ekf import PushEKF
from vlm_prior import get_vlm_prior, get_fixed_guess_prior, get_uninformed_prior


@dataclass
class TrialResult:
    success: bool
    aborted: bool
    reason: str
    total_force: float          # sum of |force| over steps (efficiency proxy)
    final_distance: float
    belief_error_mass: float
    belief_error_mu: float
    num_steps: int


ConditionFactory = Callable[[str, float, float], Tuple[SafePushController, Optional[PushEKF], Optional[Tuple[np.ndarray, np.ndarray]]]]


def _sample_true_params(rng: np.random.Generator) -> Tuple[str, float, float]:
    """
    Sample object class, true mass, and true friction.
    """
    classes = [
        "061_foam_brick", "004_sugar_box", "006_mustard_bottle",
        "007_tuna_fish_can", "061_foam_brick", "004_sugar_box",
        "019_pitcher_base", "022_windex_bottle", "025_mug",
        "061_foam_brick", "004_sugar_box", "007_tuna_fish_can"
    ]
    obj_class = rng.choice(classes)
    # True parameters are sampled independently (the VLM prior may be biased)
    true_mass = rng.uniform(0.05, 1.5)
    true_mu = rng.uniform(0.1, 0.8)
    return obj_class, true_mass, true_mu


def run_trial(obj_class: str,
              true_mass: float,
              true_mu: float,
              make_controller_ekf: ConditionFactory,
              max_steps: int = 400,
              step_force_duration: int = 5,
              rng: Optional[np.random.Generator] = None) -> TrialResult:
    """
    Run a single push trial.

    Parameters
    ----------
    obj_class : str
        Object class name (for VLM prior).
    true_mass, true_mu : float
        Ground-truth physical parameters.
    make_controller_ekf : callable
        Returns (controller, ekf_or_None, prior_or_None).
    max_steps : int
        Maximum simulation steps.
    step_force_duration : int
        Number of physics steps per control step.
    rng : np.random.Generator
        Random number generator.
    """
    ctrl, ekf, prior = make_controller_ekf(obj_class, true_mass, true_mu)
    sim = PushSim(true_mass, true_mu, seed=None if rng is None else int(rng.integers(0, 1 << 31)))

    total_force = 0.0
    start_pos = sim.get_state()["pos"].copy()
    distance_moved = 0.0
    reason = "max_steps"
    active = True
    step = 0

    while active and step < max_steps:
        state = sim.get_state()
        pos = state["pos"]
        distance_moved = np.linalg.norm(pos[:2] - start_pos[:2])

        # Update EKF if available
        if ekf is not None:
            ekf.predict()

        # Controller decision
        if prior is not None and ekf is not None:
            belief, _ = ekf.get_belief()
        elif prior is not None:
            belief = prior[0]
        else:
            # no prior, no EKF -> use fixed guess
            belief = np.array([0.5, 0.35])

        force, active_ctrl, status = ctrl.step(belief, distance_moved)
        if not active_ctrl:
            reason = status
            active = False
            break

        # Apply force for step_force_duration physics steps
        for _ in range(step_force_duration):
            acc_x = sim.apply_push(force)
            total_force += abs(force)
            step += 1
            if step >= max_steps:
                break
            if sim.check_toppled():
                reason = "toppled"
                active = False
                break
            # EKF update using measured acceleration
            if ekf is not None:
                ekf.update(force, acc_x)

        if reason == "toppled":
            break

    final_pos = sim.get_state()["pos"]
    final_distance = np.linalg.norm(final_pos[:2] - start_pos[:2])
    success = (reason == "target_reached")
    aborted = (reason in ("topple_risk", "toppled"))

    # Belief error (use final EKF belief, or prior mean, or fixed guess)
    if ekf is not None:
        final_belief, _ = ekf.get_belief()
    elif prior is not None:
        final_belief = prior[0]
    else:
        final_belief = np.array([0.5, 0.35])

    err_mass = abs(final_belief[0] - true_mass)
    err_mu = abs(final_belief[1] - true_mu)

    return TrialResult(
        success=success,
        aborted=aborted,
        reason=reason,
        total_force=total_force,
        final_distance=final_distance,
        belief_error_mass=err_mass,
        belief_error_mu=err_mu,
        num_steps=step,
    )


def make_condition_no_prior(obj_class: str, true_mass: float, true_mu: float):
    """No prior, no EKF: fixed guess controller."""
    ctrl = SafePushController()
    return ctrl, None, None


def make_condition_fixed_guess(obj_class: str, true_mass: float, true_mu: float):
    """Fixed uninformed prior + EKF."""
    ctrl = SafePushController()
    prior_mean, prior_cov = get_fixed_guess_prior()
    ekf = PushEKF(prior_mean, prior_cov)
    return ctrl, ekf, (prior_mean, prior_cov)


def make_condition_vlm_ekf(obj_class: str, true_mass: float, true_mu: float):
    """VLM prior + EKF."""
    ctrl = SafePushController()
    prior_mean, prior_cov = get_vlm_prior(obj_class, use_ollama=True)
    ekf = PushEKF(prior_mean, prior_cov)
    return ctrl, ekf, (prior_mean, prior_cov)


def evaluate(num_trials: int = 20, seed: int = 42) -> Dict[str, List[TrialResult]]:
    """
    Run the full evaluation across three conditions.
    """
    rng = np.random.default_rng(seed)
    conditions = {
        "no_prior": make_condition_no_prior,
        "fixed_guess": make_condition_fixed_guess,
        "vlm_ekf": make_condition_vlm_ekf,
    }
    results: Dict[str, List[TrialResult]] = {name: [] for name in conditions}

    for i in range(num_trials):
        obj_class, true_mass, true_mu = _sample_true_params(rng)
        print(f"\n--- Trial {i+1}/{num_trials} | {obj_class} | mass={true_mass:.3f} mu={true_mu:.3f} ---")

        for name, factory in conditions.items():
            res = run_trial(obj_class, true_mass, true_mu, factory, rng=rng)
            results[name].append(res)
            print(f"  {name:12s}: success={res.success} reason={res.reason:12s} "
                  f"dist={res.final_distance:.3f}m force_sum={res.total_force:.1f}N "
                  f"err_mass={res.belief_error_mass:.3f} err_mu={res.belief_error_mu:.3f}")

    return results


def summarize(results: Dict[str, List[TrialResult]]) -> None:
    """Print summary statistics."""
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY")
    print("=" * 70)
    for name, trials in results.items():
        n = len(trials)
        successes = sum(t.success for t in trials)
        aborts = sum(t.aborted for t in trials)
        avg_force = np.mean([t.total_force for t in trials])
        avg_dist = np.mean([t.final_distance for t in trials])
        avg_err_mass = np.mean([t.belief_error_mass for t in trials])
        avg_err_mu = np.mean([t.belief_error_mu for t in trials])
        print(f"\n{name}")
        print(f"  Success rate      : {successes}/{n} ({100*successes/n:.1f}%)")
        print(f"  Abort rate        : {aborts}/{n} ({100*aborts/n:.1f}%)")
        print(f"  Avg total force   : {avg_force:.1f} N")
        print(f"  Avg distance      : {avg_dist:.3f} m")
        print(f"  Avg mass error    : {avg_err_mass:.3f} kg")
        print(f"  Avg friction error: {avg_err_mu:.3f}")


