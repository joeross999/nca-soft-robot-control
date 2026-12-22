from ast import expr
import os
import random
import pickle
import imageio
import numpy as np
import gymnasium as gym
import optuna
import mlflow
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from datasets import load_dataset
from robot_with_policy_test import RobotWithPolicy, deserialize_policy_and_rms, normalize_obs

from evogym import get_full_connectivity
from data_filtering import get_corner_indices, indices_per_voxel, robot_encoding
from data_filtering_torch import flat_to_space, space_to_flat, get_state
from body_autoencoder_VAE import encode_body, pretrained_encoder, cache_normalized_signatures, load_cached_signatures
from model_05_gradient_BC import NCA_Model, Config
from torch.utils.flop_counter import FlopCounterMode

project_dir = os.path.dirname(os.path.abspath(__file__))
checkpoints_dir = os.path.join(project_dir, "checkpoints_resume")
os.makedirs(checkpoints_dir, exist_ok=True)

# mlflow.set_tracking_uri("http://127.0.0.1:5010")  # portability: commented out so MLflow uses MLFLOW_TRACKING_URI if set, otherwise a local store
mlflow.set_experiment("final_nca_05_eval")


def damage_body(body):
  damaged_body = body.copy()
  body_filter = damaged_body > 0
  actuator_mask = damaged_body >= 3

  x,y = np.where(actuator_mask > 0)
  index = random.sample(range(len(x)), 1)[0]
  x = x[index]
  y = y[index]
  damaged_body[x,y] = 2
  actuator_mask[x,y] = False
  actuator_voxel_mask = actuator_mask.flatten()[body_filter.flatten()]
  return damaged_body, body_filter, actuator_mask, actuator_voxel_mask

def create_robot_with_damage(robot):
  body = robot["body"]
  damaged_body, body_filter, actuator_mask, actuator_voxel_mask = damage_body(body)
  connections = get_full_connectivity(damaged_body)
  corners = get_corner_indices(damaged_body)
  voxel_count = np.sum(body_filter)
  voxel_indices = indices_per_voxel(corners, damaged_body)
  body_encoding = robot_encoding(damaged_body)
  encoder = pretrained_encoder(os.path.join(project_dir, "body_autoencoder_VAE_MLFLOW.pth"))
  body_signature = encode_body(encoder, damaged_body)
  return {
      "body": damaged_body,
      "connections": connections,
      "voxel_count": voxel_count,
      "voxel_indices": voxel_indices,
      "body_encoding": body_encoding,
      "body_filter": torch.tensor(body_filter),
      "actuator_voxel_mask": actuator_voxel_mask,
      "actuator_mask": torch.tensor(actuator_mask),
      "env": gym.make("Walker-v0", body=damaged_body, connections=connections, render_mode="rgb_array"),
      "body_signature": body_signature,
      "id": f"{robot['id']}_DAMAGED",
    }

if __name__ == "__main__":
  dataset = load_dataset("EvoGym/robots-with-policies")
  df = dataset["train"].to_pandas()
  walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
  selected = [0,2,4,6,8,10,12,14,16,18]
  walkers_training = walkers.iloc[selected]
  n_weights = 5
  action_distance_weight_base = 0.16
  action_distance_weight_decay = 0.3
  action_distance_weights = np.array([action_distance_weight_base * action_distance_weight_decay ** i for i in range(n_weights)])
  encoding_loss_weight = 0.05

  config = Config(message_size=8, 
                memory_size=16, 
                memory_decay_factor=0.1,
                message_decay_factor=1,
                observation_size=23, 
                embedding_size=4, 
                message_step_count=4,
                encoding_loss_weight=encoding_loss_weight,
                action_distance_weights=action_distance_weights,
                window_size=40,
                hidden_size=64,
                )
  robots = []
  cached_signatures = load_cached_signatures()
  for index in walkers_training.index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    actuator_mask = (robot.body >= 3)
    body_filter = robot.body > 0
    corners = get_corner_indices(robot.body)
    body = robot.body
    connections = get_full_connectivity(body)
    voxel_count = np.sum(body_filter)
    robots.append({
      "body": body,
      "connections": connections,
      "reward": robot.reward,
      "voxel_count": np.sum(body_filter),
      "voxel_indices": indices_per_voxel(corners, body),
      "body_encoding": robot_encoding(body),
      "body_filter": torch.tensor(body_filter),
      "actuator_voxel_mask": actuator_mask.flatten()[body_filter.flatten()],
      "actuator_mask": torch.tensor(actuator_mask),
      "env": gym.make("Walker-v0", body=body, connections=connections, render_mode="rgb_array"),
      "policy": deserialize_policy_and_rms(robot.policy_blob),
      "body_signature": cached_signatures[robot.uid],
      "id": robot.uid,
    })
  model = NCA_Model(config)
  # model.load_state_dict(torch.load(os.path.join(checkpoints_dir, "best_model.pth"), weights_only=True))

  for robot in robots:
    cache_path = os.path.join(project_dir, "expert_episodes_cache", f"robot_{robot['id']}.pkl")
    with open(cache_path, "rb") as f:
      episode = pickle.load(f)
    print("total reward: ", sum([e["reward"] for e in episode]))
    robot["episodes"] = [episode]
  
  
  print("model params: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
  for r in robots:
    expert_model, expert_obs_rms = r["policy"]
    print("expert params: ", sum(p.numel() for p in expert_model.parameters() if p.requires_grad))
  flop_counter = FlopCounterMode(display=True)
  
  state = torch.zeros(1, config.observation_size, 5, 5)
  memory = torch.zeros(1, config.memory_size, 5, 5)
  messages = torch.zeros(1, config.message_size, 5, 5)
  body_filter = robots[0]["body_filter"]
  with flop_counter:
    model.forward(state, memory, messages, body_filter)
  print(flop_counter.get_total_flops())
  
  obs, info = robots[0]["env"].reset()
  obs = normalize_obs(obs, robots[0]["policy"][1])
  obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
  recurrent_hidden_states = torch.zeros(1, robots[0]["policy"][0].recurrent_hidden_state_size)
  masks = torch.zeros(1, 1)

  flop_counter_expert = FlopCounterMode(display=True)
  with flop_counter_expert:
    robots[0]["policy"][0].act(obs, recurrent_hidden_states, masks, deterministic=True)
  print(flop_counter_expert.get_total_flops())
  # with mlflow.start_run():
  #   for robot in robots:
  #     filename = os.path.join(project_dir, "eval", f"recorded_trajectory_robot_{robot['id']}.mp4")
  #     record_trajectory(model, robot, config, 500, render=True, filename=filename)
  #     mlflow.log_artifact(filename)
      
  #     print("damaging robot ", robot["id"])
  #     damages = [create_robot_with_damage(robot) for i in range(3)]
  #     for i, damaged_robot in enumerate(damages):
  #       filename = os.path.join(project_dir, "eval", f"recorded_trajectory_robot_{damaged_robot['id']}_{i}.mp4")
  #       record_trajectory(model, damaged_robot, config, 500, render=True, filename=filename)
  #       mlflow.log_artifact(filename)
  
sum([16019,15441,15441,15763,15061,15507,14995,15953,15317,15317])