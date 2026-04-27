#!/usr/bin/env python3
"""Visualize a single push trial using the actual mesh assets."""
import argparse
import time
import numpy as np
import mujoco
import mujoco.viewer

from simulation import PushSim
from controller import SafePushController
from ekf import PushEKF
from vlm_prior import get_vlm_prior, get_fixed_guess_prior


def run_visualized(obj_class: str,
                   true_mass: float,
                   true_mu: float,
                   condition: str = "vlm_ekf",
                   push_height_ratio: float = 0.7,
                   target_distance: float = 0.5):
    """Run a single trial with interactive visualization."""

    # Build simulation
    sim = PushSim(obj_class, true_mass, true_mu, push_height_ratio=push_height_ratio)
    info = sim.info

    # Setup controller / EKF / prior based on condition
    if condition == "no_prior":
        ctrl = SafePushController(
            target_distance=target_distance,
            push_height=info["push_height"],
            box_width=info["width"],
        )
        ekf = None
        prior = None
    elif condition == "fixed_guess":
        ctrl = SafePushController(
            target_distance=target_distance,
            push_height=info["push_height"],
            box_width=info["width"],
        )
        prior_mean, prior_cov = get_fixed_guess_prior()
        ekf = PushEKF(prior_mean, prior_cov)
        prior = (prior_mean, prior_cov)
    elif condition == "vlm_ekf":
        ctrl = SafePushController(
            target_distance=target_distance,
            push_height=info["push_height"],
            box_width=info["width"],
        )
        prior_mean, prior_cov = get_vlm_prior(obj_class, use_ollama=True)
        ekf = PushEKF(prior_mean, prior_cov)
        prior = (prior_mean, prior_cov)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    start_pos = sim.get_state()["pos"].copy()
    distance_moved = 0.0
    step = 0
    active = True
    status = "pushing"

    # Viewer callback data
    push_force = 0.0
    belief_text = ""

    with mujoco.viewer.launch_passive(sim.model, sim.data) as viewer:
        # Let the user see the initial state
        print(f"Visualizing: {obj_class} | mass={true_mass:.3f} mu={true_mu:.3f} | condition={condition}")
        print("Close the viewer window to stop.")

        while viewer.is_running() and active and step < 2000:
            state = sim.get_state()
            pos = state["pos"]
            distance_moved = np.linalg.norm(pos[:2] - start_pos[:2])

            if ekf is not None:
                ekf.predict()

            # Get current belief
            if prior is not None and ekf is not None:
                belief, _ = ekf.get_belief()
            elif prior is not None:
                belief = prior[0]
            else:
                belief = np.array([0.5, 0.35])

            force, active_ctrl, status = ctrl.step(belief, distance_moved)
            if not active_ctrl:
                active = False
                push_force = 0.0
            else:
                push_force = force

            # Apply force for a few physics steps per viewer frame
            for _ in range(5):
                if active:
                    acc_x = sim.apply_push(push_force)
                    if ekf is not None:
                        ekf.update(push_force, acc_x)
                else:
                    mujoco.mj_step(sim.model, sim.data)
                step += 1
                if sim.check_toppled():
                    status = "toppled"
                    active = False
                    push_force = 0.0

            # Update viewer overlay
            m_str = f"{belief[0]:.3f}"
            mu_str = f"{belief[1]:.3f}"
            viewer.user_scn.ngeom = 0
            belief_text = (
                f"Obj: {obj_class}  |  "
                f"True: m={true_mass:.2f} mu={true_mu:.2f}  |  "
                f"Belief: m={m_str} mu={mu_str}  |  "
                f"Force: {push_force:.2f}N  |  "
                f"Dist: {distance_moved:.3f}m  |  "
                f"Status: {status}"
            )
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = 1
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = 1

            # Sync and sleep
            viewer.sync()
            time.sleep(0.005)

        # Keep viewer open after trial ends
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)

    print(f"Trial finished: {status} | distance={distance_moved:.3f}m")


def main():
    parser = argparse.ArgumentParser(description="Visualize a push trial with real meshes")
    parser.add_argument("--obj", type=str, default="061_foam_brick",
                        help="Object class from assets/")
    parser.add_argument("--mass", type=float, default=0.5, help="True mass (kg)")
    parser.add_argument("--mu", type=float, default=0.3, help="True friction")
    parser.add_argument("--condition", type=str, default="vlm_ekf",
                        choices=["no_prior", "fixed_guess", "vlm_ekf"])
    parser.add_argument("--push_height", type=float, default=0.5,
                        help="Push height as fraction of object height")
    parser.add_argument("--target", type=float, default=0.5,
                        help="Target distance (m)")
    args = parser.parse_args()

    run_visualized(
        obj_class=args.obj,
        true_mass=args.mass,
        true_mu=args.mu,
        condition=args.condition,
        push_height_ratio=args.push_height,
        target_distance=args.target,
    )


if __name__ == "__main__":
    main()
