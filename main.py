#!/usr/bin/env python3
"""Entry point for the pusher EKF evaluation."""
import argparse

from evaluate import evaluate, summarize


def main():
    parser = argparse.ArgumentParser(description="Push-box EKF evaluation")
    parser.add_argument("--trials", type=int, default=20, help="Number of randomized trials")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    results = evaluate(num_trials=args.trials, seed=args.seed)
    summarize(results)


if __name__ == "__main__":
    main()
