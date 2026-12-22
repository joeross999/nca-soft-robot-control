import os
import random
from datasets import load_dataset
from robot_with_policy_test import RobotWithPolicy
# from final.robot_with_policy_test import action
import imageio
from multiprocess import Pool, Value

import cma
import numpy as np
import gymnasium as gym
import optuna
import mlflow
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from evogym import get_full_connectivity
from data_filtering import get_corner_indices, indices_per_voxel, robot_encoding, get_state, flat_to_space, space_to_flat
from body_autoencoder import pretrained_encoder, encode_body
robot_idx = Value('i', 0)

project_dir = os.path.dirname(os.path.abspath(__file__))
checkpoints_dir = os.path.join(project_dir, "checkpoints")
os.makedirs(checkpoints_dir, exist_ok=True)

# mlflow.set_tracking_uri("http://127.0.0.1:5010")  # portability: commented out so MLflow uses MLFLOW_TRACKING_URI if set, otherwise a local store
mlflow.set_experiment("final_nca_project_model_03b")

def create_model(config):
  message_size = config.message_size
  memory_size = config.memory_size
  observation_size = config.observation_size
  embedding_size = config.embedding_size
  input_size = message_size * 4 + memory_size + observation_size
  output_size = 1 + message_size + memory_size + embedding_size
  hidden_size = config.hidden_size
  print(f"MODEL: {input_size} -> {hidden_size} -> {output_size}")
  return nn.Sequential(
    nn.Linear(input_size, hidden_size),
    nn.Tanh(),
    # nn.Linear(hidden_size, hidden_size),
    # nn.Tanh(),
    nn.Linear(hidden_size, output_size),
    nn.Tanh(),
  )
  
def create_messenger(message_size):
  messenger = nn.Conv2d(message_size, message_size * 4, kernel_size=3, bias=False, padding=1)
  messenger.weight.data.zero_()
  positions = [(0,1), (2,1), (1,0), (1,2)]
  for pos_index, pos in enumerate(positions):
    for message in range(message_size):
      messenger.weight.data[pos_index * message_size + message, message, pos[0], pos[1]] = 1

  messenger.requires_grad = False
  return messenger

def get_params(model):
  return parameters_to_vector(model.parameters()).detach().numpy()

def set_params(model, params):
  vector_to_parameters(torch.tensor(params, dtype=torch.float32), model.parameters())

def forward_pass_step(model, messenger, state, memory, messages, config, body_filter):
  embedding_size = config.embedding_size
  memory_size = config.memory_size
  model_input = np.concatenate([state, memory, messages], axis=1)
  output = model(torch.from_numpy(model_input).float()).detach().numpy()
  action = output[:, 0]
  encoding = output[:, 1:1+embedding_size]
  memory = output[:, 1+embedding_size:1+embedding_size+memory_size]
  messages = output[:, 1+embedding_size+memory_size:]
  messages_in_space = flat_to_space(messages, body_filter)
  passed_messages = messenger(torch.from_numpy(messages_in_space).float().unsqueeze(0)).detach().numpy()
  flattened_passed_messages = space_to_flat(passed_messages.squeeze(0), body_filter)
  return action, encoding, memory, flattened_passed_messages

def forward_pass(model, messenger, state, memory, messages, config, body_filter):
  for i in range(config.message_step_count):
    action, encoding, memory, messages = forward_pass_step(model, messenger, state, memory, messages, config, body_filter)
  return action * 0.5 + 1.1, encoding, memory, messages

def initialize(_robots, _config):
  global model, robots, config, connections, messenger
  for robot in _robots:
    robot["env"] = gym.make("Walker-v0", body=robot["body"], connections=robot["connections"], render_mode="rgb_array")
  robots = _robots
  config = _config
  model = create_model(config)
  messenger = create_messenger(config.message_size)

class Config:
  def __init__(self, message_size, memory_size, hidden_size, observation_size, embedding_size, message_step_count, action_distance_weights=[0.1], encoding_distance_weight=0.1):
    self.message_size = message_size
    self.memory_size = memory_size
    self.hidden_size = hidden_size
    self.observation_size = observation_size
    self.message_step_count = message_step_count
    self.embedding_size = embedding_size
    self.action_distance_weights = np.array(action_distance_weights, dtype=np.float32)
    self.encoding_distance_weight = encoding_distance_weight
    
def distance(action1, action2):
  return np.mean(np.sqrt(np.square(action1 - action2)))

def evaluate_model(params): 
  robot = robots[robot_idx.value]
  env = robot["env"]
  voxel_count = robot["voxel_count"]
  voxel_indices = robot["voxel_indices"]
  body_signature = robot["body_signature"]
  body_filter = robot["body_filter"]
  actuator_voxel_mask = robot["actuator_voxel_mask"]
  body_encoding = robot["body_encoding"]
  
  obs, info = env.reset()
  base = env.unwrapped
  
  set_params(model, params)
  memory = np.tile(np.zeros(config.memory_size), (voxel_count, 1))
  messages = np.tile(np.zeros(config.message_size * 4), (voxel_count, 1))
  
  accumulated_reward = 0
  acc_penalized_reward = 0
  prev_actions = []
  for i in range(300):
    time = base.get_time()
    robot_vel = base.get_vel_com_obs("robot")
    robot_orientation = base.get_ort_obs("robot")
    state = get_state(base, time, voxel_indices, voxel_count, body_encoding, robot_vel, robot_orientation)
    
    action, encoding, memory, messages = forward_pass(model, messenger, state, memory, messages, config, body_filter)
    ## Currently persisting messages between steps
    # messages = np.tile(np.zeros(config.message_size * 4), (voxel_count, 1))
    action_masked = action[actuator_voxel_mask]
    
    obs, direct_reward, terminated, truncated, info = env.step(action_masked)
    
    # smoothing penalty to reduce jumpy actions 
    # weights controlled by timestep through action_distance_weights
    smoothness_factor = 1.0
    if(len(config.action_distance_weights) > 0 and len(prev_actions) > 0):
      action_distance = config.action_distance_weights[-len(prev_actions):] @ [distance(prev, action_masked)for prev in prev_actions]
      smoothness_factor = 1.0 / (1.0 + action_distance)
    

    penalized_reward = direct_reward * smoothness_factor
    
    prev_actions.append(action_masked)
    prev_actions = prev_actions[-len(config.action_distance_weights):]
    
    acc_penalized_reward += penalized_reward
    accumulated_reward += direct_reward
    if terminated or truncated:
      break
  # print(f"Smoothness factor: {smoothness_factor}, Accumulated penalized reward: {acc_penalized_reward}, Accumulated reward: {accumulated_reward}")
  encoding_distance = distance(robot["body_signature"], np.mean(encoding, axis=0)) 
  encoding_factor = config.encoding_distance_weight / (1.0 + encoding_distance) 

  normalized_reward = accumulated_reward / robot["reward"]
  normalized_penalized_reward = acc_penalized_reward / robot["reward"] + encoding_factor
  return normalized_penalized_reward, normalized_reward

def record_episode(model, params, robots, config, filename="episode.mp4"):
  robot = robots[robot_idx.value]
  env = gym.make("Walker-v0", body=robot["body"], connections=robot["connections"], render_mode="rgb_array")
  voxel_count = robot["voxel_count"]
  voxel_indices = robot["voxel_indices"]
  body_encoding = robot["body_encoding"]
  body_filter = robot["body_filter"]
  actuator_voxel_mask = robot["actuator_voxel_mask"]

  obs, info = env.reset()
  base = env.unwrapped
  
  messenger = create_messenger(config.message_size)
  set_params(model, params)
  memory = np.tile(np.zeros(config.memory_size), (voxel_count, 1))
  messages = np.tile(np.zeros(config.message_size * 4), (voxel_count, 1))

  frames = []
  for step in range(300):
    frame = env.render()
    frames.append(frame)
    
    time = base.get_time()
    robot_vel = base.get_vel_com_obs("robot")
    robot_orientation = base.get_ort_obs("robot")
    state = get_state(base, time, voxel_indices, voxel_count, encodings, robot_vel, robot_orientation)
    
    action, encoding, memory, messages = forward_pass(model, messenger, state, memory, messages, config, body_filter)
    
    ## Currently persisting messages between steps
    # messages = np.tile(np.zeros(config.message_size * 4), (voxel_count, 1))
    
    env_action = action[actuator_voxel_mask]
    obs, reward, terminated, truncated, _ = env.step(env_action)
    if terminated or truncated:
        break
  
  imageio.mimsave(filename, frames, fps=50)
  env.close()
  return filename

def train_with_weights(trial, action_distance_weights, robots):
  # n_weights = 5
  # action_distance_weight_base = trial.suggest_float("action_smooth_weight_base", 0.0, 0.1, step=0.01)
  # action_distance_weight_decay = trial.suggest_float("action_smooth_weight_decay", 0.0, 1.0, step=0.01)
  # action_distance_weights = np.array([action_distance_weight_base * action_distance_weight_decay ** i for i in range(n_weights)])

  with mlflow.start_run():
    process_count = 8
    message_size = 4
    memory_size = 4
    message_step_count = 4
    # encoding_distance_weight = trial.suggest_float("encoding_distance_weight", 0.0, 1.0, step=0.1)
    encoding_distance_weight = 0.2
    embedding_size = 8
    config = Config(message_size=message_size, 
                    memory_size=memory_size, 
                    hidden_size=32,
                    observation_size=23, 
                    embedding_size=embedding_size,
                    message_step_count=message_step_count,
                    action_distance_weights=action_distance_weights,
                    encoding_distance_weight=encoding_distance_weight)
    model = create_model(config)
    x0 = get_params(model)
    sigma0 = 0.65
    # sigma0 = trial.suggest_float("sigma", 0.1, 1.0, step=0.1)
    # popsize = trial.suggest_int("popsize", 16, 64, step=16)
    maxiter = 1602
    es = cma.CMAEvolutionStrategy(x0, sigma0, {'popsize': 32, 'maxiter': maxiter,})
    body_count = 0
    body_batch = 25

    mlflow.log_params({
      "message_size": config.message_size,
      "memory_size": config.memory_size,
      "message_step_count": config.message_step_count,
      "observation_size": config.observation_size,
      "hidden_size": config.hidden_size,
      "process_count": process_count,
      "env_name": "Walker-v0",
      "episode_length": 300,
      "n_action_distance_weights": len(action_distance_weights),
      "action_distance_weights": action_distance_weights.tolist(),
      # "optuna_trial_number": trial.number,
      # "action smoothing approach": "scale reward by smoothness factor",
      "multi_body_training": True,
      "body_batch": body_batch,
      "maxiter": maxiter,
      "sigma0": sigma0,
      "encoding_distance_weight": encoding_distance_weight,
      "body": len(robots),
      "random_body": False,
    })
    with Pool(process_count, initializer=initialize, initargs=(robots, config)) as pool:
      recent_gen_rewards = []
      while not es.stop():
        gen = es.countiter
        model_proposals = es.ask()
        if(body_count >= body_batch):
          robot_idx.value = random.randint(0, len(robots) - 1)
          body_count = 0
        body_count += 1
        penalized_scores, accumulated_scores = zip(*pool.map(evaluate_model, model_proposals))
        es.tell(model_proposals, -np.array(penalized_scores))
        es.disp()
        recent_gen_rewards.append(np.mean(accumulated_scores))
        recent_gen_rewards = recent_gen_rewards[-10:]
        mlflow.log_metrics({
          "average_reward": np.mean(accumulated_scores),
          "average_penalized_reward": np.mean(penalized_scores),
          "generation_best_reward": max(accumulated_scores),
          "generation_best_penalized_reward": max(penalized_scores),
          "sigma": es.sigma,
        }, step=gen)
        # trial.report(np.mean(accumulated_scores), step=gen)
        # if trial.should_prune():
        #   raise optuna.exceptions.TrialPruned()
        if(gen % 100 == 80):
          path = os.path.join(checkpoints_dir, f"model_step_{gen}.npy")
          np.save(path, es.result.xbest)
          mlflow.log_artifact(path)
          video_path = record_episode(model, es.result.xbest, robots, config, os.path.join(checkpoints_dir, f"episode_{gen}.mp4"))
          mlflow.log_artifact(video_path)
          
    return np.mean(recent_gen_rewards)
  
if __name__ == "__main__":
  dataset = load_dataset("EvoGym/robots-with-policies")
  df = dataset["train"].to_pandas()
  print(df["env_name"].unique())
  walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
  selected = [0,3,25,14,5,8,17,21,32,38]
  walkers_training = walkers.iloc[selected]
  encoder = pretrained_encoder(os.path.join(project_dir, "body_autoencoder.pth"))
  
  robots = []
  for index in walkers_training.index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    print(f"Robot body: {robot.body}")
    print(f"Robot reward: {robot.reward}")
    print(f"Robot UID: {robot.uid}")
    print(f"Robot env name: {robot.env_name}")
    actuator_mask = (robot.body >= 3).flatten()
    body_filter = robot.body > 0
    corners = get_corner_indices(robot.body)
    body = robot.body
    connections = get_full_connectivity(body)
    robots.append({
      "body": body,
      "connections": connections,
      "reward": robot.reward,
      "voxel_count": np.sum(body_filter),
      "voxel_indices": indices_per_voxel(corners, body),
      "body_encoding": robot_encoding(body),
      "body_filter": body_filter,
      "actuator_voxel_mask": actuator_mask[body_filter.flatten()],
      "body_signature": encode_body(encoder, body),
    })
  
  # pruner = optuna.pruners.MedianPruner(
  #   n_startup_trials=3,   # let at least 2 trials run fully before pruning
  #   n_warmup_steps=20,     # don't prune in the very first epoch
  #   interval_steps=1,
  # )
  n_weights = 5
  action_distance_weight_base = 0.16
  action_distance_weight_decay = 0.3
  action_distance_weights = np.array([action_distance_weight_base * action_distance_weight_decay ** i for i in range(n_weights)])

  sampler = optuna.samplers.TPESampler()
  study = optuna.create_study(
    study_name="final_nca_project_model_03b",
    direction="maximize",
    # pruner=pruner,   
    sampler=sampler,
  )
  # study.optimize(lambda trial: train_with_weights(trial, action_distance_weights, robots), n_trials=30)  
  train_with_weights(None, action_distance_weights, robots)