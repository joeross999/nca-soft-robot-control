"""Evaluate a saved NCA checkpoint on the 10 training and 10 held-out Walker-v0 bodies.

This script was added when the project was published and was not part of the course
submission. It repeats the evaluation that model_05_gradient_BC.py runs every 100 epochs
during training (its "Full Agent Control Eval" and "Holdout body eval" blocks): one
500-step episode per body with the model in full control, scored as the episode's mean
reward divided by the mean reward of that body's pretrained expert. Each result is
printed beside the value MLflow logged for the same checkpoint during the original run.

  python evaluate.py                # large model, the one the notebooks demonstrate
  python evaluate.py --model small  # the smaller model from the report's comparison

The first run downloads the EvoGym dataset (about 200 MB) and records one expert episode
per body into expert_episodes_cache/, which model_05_gradient_BC.py also reads.
"""
import argparse
import csv
import os
import pickle
import time

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
# The project scripts open cached_signatures.pkl relative to the working directory.
os.chdir(PROJECT_DIR)

import numpy as np
import torch
from datasets import load_dataset

import model_05_gradient_BC as m05
from robot_with_policy_test import RobotWithPolicy
from body_autoencoder_VAE import load_cached_signatures

# The training scripts do not pin a dataset version. This is the commit that was in the
# local cache of the machine that ran the reported training.
DATASET_REVISION = "d70b80fae5a3a7b0decfaff6744ae09da556dd2a"
EPISODE_LENGTH = 500  # trajectory_length in behaviour_cloning()
LOGGED_METRICS = os.path.join(PROJECT_DIR, "results", "mlflow_eval_metrics.csv")

# Settings of the two final training runs as MLflow logged them (results/mlflow_run_params.csv),
# the checkpoint each run saved as best_model.pth, and the epoch at which it was saved.
MODELS = {
  "large": {
    "checkpoint": "best_model.pth",
    "run_name": "whimsical-boar-406",
    "epoch": 20399,
    "message_size": 16,
    "memory_size": 32,
    "hidden_size": 128,
    "message_decay_factor": 1,
    "encoding_loss_weight": 0.1,
  },
  "small": {
    "checkpoint": "best_model_small.pth",
    "run_name": "useful-bat-414",
    "epoch": 17699,
    "message_size": 8,
    "memory_size": 16,
    "hidden_size": 64,
    "message_decay_factor": 0.1,
    "encoding_loss_weight": 0.05,
  },
}


def make_config(settings):
  # Same values as the __main__ block of model_05_gradient_BC.py, apart from the settings above.
  n_weights = 5
  action_distance_weight_base = 0.16
  action_distance_weight_decay = 0.3
  action_distance_weights = np.array([action_distance_weight_base * action_distance_weight_decay ** i for i in range(n_weights)])
  return m05.Config(message_size=settings["message_size"],
                    memory_size=settings["memory_size"],
                    memory_decay_factor=0.1,
                    message_decay_factor=settings["message_decay_factor"],
                    observation_size=23,
                    embedding_size=4,
                    message_step_count=4,
                    encoding_loss_weight=settings["encoding_loss_weight"],
                    action_distance_weights=action_distance_weights,
                    window_size=40,
                    hidden_size=settings["hidden_size"])


def load_robots():
  # Same selection as model_05_gradient_BC.py: the 20 highest-reward Walker-v0 robots,
  # even ranks for training and odd ranks held out.
  dataset = load_dataset("EvoGym/robots-with-policies", revision=DATASET_REVISION)
  df = dataset["train"].to_pandas()
  walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
  selected = [0,2,4,6,8,10,12,14,16,18]
  selected_holdout = [1,3,5,7,9,11,13,15,17,19]
  # create_robot_from_class reads cached_signatures as a module-level name, which
  # model_05_gradient_BC.py only defines inside its __main__ block, so it is set here.
  m05.cached_signatures = load_cached_signatures()
  robots = []
  robots_holdout = []
  for index in walkers.iloc[selected].index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    robots.append(m05.create_robot_from_class(robot))
  for index in walkers.iloc[selected_holdout].index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    robots_holdout.append(m05.create_robot_from_class(robot))
  return robots, robots_holdout


def load_or_record_expert_episode(robot, config):
  cache_path = os.path.join(m05.expert_episodes_cache_dir, f"robot_{robot['id']}.pkl")
  if os.path.exists(cache_path):
    with open(cache_path, "rb") as f:
      return pickle.load(f)
  episode = m05.record_expert_trajectory(robot, config, EPISODE_LENGTH)
  with open(cache_path, "wb") as f:
    pickle.dump(episode, f)
  return episode


def load_logged_values(run_name, epoch):
  logged = {}
  with open(LOGGED_METRICS, newline="") as f:
    for row in csv.DictReader(f):
      if row["run_name"] == run_name and int(row["step"]) == epoch:
        logged[row["key"]] = float(row["value"])
  return logged


def format_logged(value):
  return "n/a" if value is None else f"{value:.4f}"


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description="Evaluate a published NCA checkpoint on the training and held-out bodies.")
  parser.add_argument("--model", choices=["large", "small"], default="large", help="which of the two published checkpoints to evaluate")
  args = parser.parse_args()

  start = time.time()
  settings = MODELS[args.model]
  config = make_config(settings)
  model = m05.NCA_Model(config)
  model.load_state_dict(torch.load(os.path.join(PROJECT_DIR, "checkpoint_resume", settings["checkpoint"]), weights_only=True))
  model.eval()
  parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
  robots, robots_holdout = load_robots()
  logged = load_logged_values(settings["run_name"], settings["epoch"])

  print(f"\nModel: {args.model}, {parameter_count} trainable parameters, checkpoint_resume/{settings['checkpoint']}")
  print(f"Logged values: MLflow run {settings['run_name']} at epoch {settings['epoch']}, from results/mlflow_eval_metrics.csv\n")
  print(f"{'bodies':<9} {'body id':<36} {'this run':>9} {'logged':>9}")

  results = []
  for group, key_prefix, group_robots in [("training", "eval_reward_", robots), ("held-out", "eval_reward_HOLDOUT_", robots_holdout)]:
    for robot in group_robots:
      expert_episode = load_or_record_expert_episode(robot, config)
      trajectory = m05.record_trajectory(model, robot, config, EPISODE_LENGTH)
      relative_reward = np.mean([e["reward"] for e in trajectory]) / np.mean([e["reward"] for e in expert_episode])
      logged_reward = logged.get(key_prefix + robot["id"])
      results.append((group, robot["id"], relative_reward, logged_reward))
      print(f"{group:<9} {robot['id']:<36} {relative_reward:>9.4f} {format_logged(logged_reward):>9}", flush=True)

  print()
  for group, logged_key in [("training", "eval_reward"), ("held-out", "eval_holdout_reward")]:
    mean_reward = np.mean([result[2] for result in results if result[0] == group])
    print(f"mean over the 10 {group} bodies: {mean_reward:.4f} (logged {format_logged(logged.get(logged_key))})")
  if all(result[3] is None for result in results):
    print("None of these body ids appear in the logged run, so the dataset selection differs from the original.")

  output_path = os.path.join(PROJECT_DIR, "results", f"evaluate_{args.model}.csv")
  with open(output_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["bodies", "body_id", "relative_reward", "logged_relative_reward"])
    writer.writerows(results)
  print(f"\nWrote results/evaluate_{args.model}.csv. Finished in {time.time() - start:.0f} seconds.")
