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

project_dir = os.path.dirname(os.path.abspath(__file__))
checkpoints_dir = os.path.join(project_dir, "checkpoints")
episode_recordings_dir = os.path.join(project_dir, "episode_recordings")
expert_episodes_cache_dir = os.path.join(project_dir, "expert_episodes_cache")
checkpoints_resume_dir = os.path.join(project_dir, "checkpoint_resume")
os.makedirs(checkpoints_dir, exist_ok=True)
os.makedirs(episode_recordings_dir, exist_ok=True)
os.makedirs(expert_episodes_cache_dir, exist_ok=True)
os.makedirs(checkpoints_resume_dir, exist_ok=True)

# mlflow.set_tracking_uri("http://127.0.0.1:5010")  # portability: commented out so MLflow uses MLFLOW_TRACKING_URI if set, otherwise a local store
mlflow.set_experiment("final_nca_project_model_05")

class NCA_Model(nn.Module):
  def __init__(self, config):
    super(NCA_Model, self).__init__()
    self.config = config
    self.memory_start = 2 + config.embedding_size
    self.message_start = self.memory_start + config.memory_size
    self.processor = create_single_neuron_processor(config)
    self.register_buffer('messenger', create_messenger(config.message_size))
    self.register_buffer('leaky_memory', torch.ones(1, config.get_output_size(), 1, 1))
    self.leaky_memory[:, self.memory_start:self.message_start] = config.memory_decay_factor
    self.leaky_memory[:, self.message_start:] = config.message_decay_factor
  
  def memory_update(self, output, memory, messages):
    prev_mems = torch.zeros_like(output)
    prev_mems[:, self.memory_start:self.message_start] = memory
    prev_mems[:, self.message_start:] = messages
    return prev_mems.lerp(output, self.leaky_memory)
    
  def retrieve_elements(self, output):
    return output[:, 0], output[:, 1], output[:, 2:2+self.config.embedding_size], output[:, self.memory_start:self.message_start], output[:, self.message_start:]

  def forward(self, state, memory, messages, body_filter):
    body_filter = body_filter.squeeze(0).squeeze(0)
    messages = torch.zeros_like(messages)
    for i in range(self.config.message_step_count):
      passed_messages = nn.functional.conv2d(messages, self.messenger, padding=1) * body_filter
      model_input = torch.cat([state, memory, passed_messages], dim=1)
      output = self.processor(model_input) * body_filter
      
      action, value, shape_guess, memory, messages = self.retrieve_elements(self.memory_update(output, memory, messages))
    return action * 0.5 + 1.1, value, shape_guess, memory, messages


def create_single_neuron_processor(config):
  hidden_size = config.hidden_size
  return nn.Sequential(
    nn.Conv2d(config.get_input_size(), hidden_size, kernel_size=1),
    nn.Tanh(),
    nn.Conv2d(hidden_size, hidden_size, kernel_size=1),
    nn.Tanh(),
    nn.Dropout2d(0.1),
    nn.Conv2d(hidden_size, hidden_size, kernel_size=1),
    nn.Tanh(),
    nn.Conv2d(hidden_size, config.get_output_size(), kernel_size=1),
    nn.Tanh(),
  )
  
def create_messenger(message_size):
  messenger = torch.zeros(message_size * 4, message_size, 3, 3)
  positions = [(0,1), (2,1), (1,0), (1,2)]
  for pos_index, pos in enumerate(positions):
    for message in range(message_size):
      messenger[pos_index * message_size + message, message, pos[0], pos[1]] = 1
      
  return messenger

class Config:
  def __init__(self,
              message_size, 
              memory_size, 
              observation_size, 
              embedding_size, 
              message_step_count, 
              action_distance_weights, 
              encoding_loss_weight, 
              memory_decay_factor, 
              message_decay_factor,
              window_size,
              hidden_size):
    self.message_size = message_size
    self.memory_size = memory_size
    self.observation_size = observation_size
    self.embedding_size = embedding_size
    self.message_step_count = message_step_count
    self.action_distance_weights = np.array(action_distance_weights, dtype=np.float32)
    self.encoding_loss_weight = encoding_loss_weight
    self.memory_decay_factor = memory_decay_factor
    self.message_decay_factor = message_decay_factor
    self.window_size = window_size
    self.hidden_size = hidden_size  
  
  def get_output_size(self):
    return 2 + self.message_size + self.memory_size + self.embedding_size
  
  def get_input_size(self):
    return self.message_size * 4 + self.memory_size + self.observation_size
  
def action_distance(action1, action2):
  return np.mean(np.sqrt(np.square(action1 - action2)))

def record_expert_trajectory(robot, config, episode_length):
  env = robot["env"]
  actor_critic, obs_rms = robot["policy"]
  obs, info = env.reset()
  recurrent_hidden_states = torch.zeros(1, actor_critic.recurrent_hidden_state_size)
  masks = torch.zeros(1, 1)
  episode = []
  for i in range(episode_length):
    with torch.no_grad():
      obs = normalize_obs(obs, obs_rms)
      obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
      base = env.unwrapped
      time = base.get_time()
      robot_vel = base.get_vel_com_obs("robot")
      robot_orientation = base.get_ort_obs("robot")
      state = get_state(base, time, robot["voxel_indices"], robot["voxel_count"], robot["body_encoding"], robot_vel, robot_orientation)
      value, expert_action, _, recurrent_hidden_states = actor_critic.act(
          obs, recurrent_hidden_states, masks, deterministic=True
      )
      
    obs, reward, terminated, truncated, _ = env.step(expert_action+1.0)
    done = terminated or truncated
    masks.fill_(0.0 if (done) else 1.0)
    episode.append({
      "action": np.clip(expert_action + 1.0, .6, 1.6),
      "value": value,
      "obs": obs,
      "state": state,
      "reward": reward,
    })
    if done == True:
      break
    
  return episode



def record_trajectory(model, robot, config, episode_length, render=False, filename="recorded_trajectory.mp4", swap_step=-1):
  env = robot["env"]
  voxel_count = robot["voxel_count"]
  voxel_indices = robot["voxel_indices"]
  body_encoding = robot["body_encoding"]
  body_filter = robot["body_filter"]
  actuator_voxel_mask = robot["actuator_voxel_mask"]
  
  obs, info = env.reset()
  base = env.unwrapped
  
  expert_model, expert_obs_rms = robot["policy"]
  recurrent_hidden_states = torch.zeros(1, expert_model.recurrent_hidden_state_size)
  masks = torch.zeros(1, 1)

  memory = torch.zeros(1, config.memory_size, 5, 5)
  messages = torch.zeros(1, config.message_size, 5, 5)
  
  accumulated_reward = 0
  acc_penalized_reward = 0
  action_cache = []
  episode = []
  frames = []
  with torch.no_grad():
    for i in range(episode_length):
      obs = normalize_obs(obs, expert_obs_rms)
      obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
      time = base.get_time()
      robot_vel = base.get_vel_com_obs("robot")
      robot_orientation = base.get_ort_obs("robot")
      state = get_state(base, time, voxel_indices, voxel_count, body_encoding, robot_vel, robot_orientation)
      state_in_space = flat_to_space(state, robot["body_filter"])

      agent_action, value, encoding, memory, messages = model(state_in_space, memory, messages, robot["body_filter"])
      action_masked = space_to_flat(agent_action.unsqueeze(0), robot["body_filter"]).squeeze(-1)[:, robot["actuator_voxel_mask"]]
      
      with torch.no_grad():
        value, expert_action, _, recurrent_hidden_states = expert_model.act(
            obs, recurrent_hidden_states, masks, deterministic=True
        )
        
      action = expert_action + 1.0 if swap_step >= 0 and i >= swap_step else action_masked.detach().numpy()

      obs, direct_reward, terminated, truncated, info = env.step(action)
      if render:
        frame = env.render()
        frames.append(frame)
      
      done = terminated or truncated
      masks.fill_(0.0 if (done) else 1.0)

      episode.append({
        "agent_action": action_masked,
        "action": np.clip(expert_action + 1.0, .6, 1.6),
        "value": value.squeeze(0),
        "encoding": encoding.squeeze(0),
        "state": state,
        "reward": direct_reward,
      })
      if done:
        break

  if render:
    imageio.mimsave(filename, frames, fps=50)

  return episode

def load_checkpoint(model, checkpoint_path):
  print("loading checkpoint", checkpoint_path)
  model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
  mlflow.log_param("checkpoint_resume", checkpoint_path)
  mlflow.log_artifact(checkpoint_path, artifact_path="checkpoints_resume")


def behaviour_cloning(model, robots, robots_holdout, config, epochs, optimizer):
  # device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
  device = torch.device("cpu")
  with mlflow.start_run():
    mlflow.log_params(config.__dict__)
    best_reward = 0
    model = model.to(device)
    body_filters = torch.stack([robot["body_filter"].unsqueeze(0) for robot in robots])
    actuator_masks = torch.stack([robot["actuator_mask"].unsqueeze(0) for robot in robots])
    signatures = torch.stack([torch.tensor(robot["body_signature"]) for robot in robots])
    body_filters = body_filters.to(device)
    actuator_masks = actuator_masks.to(device)
    signatures = signatures.to(device)
    eval_rewards_by_robot = {robot["id"]: 0.5 for robot in robots}
    highlighted_robots = []
    robot_idxs = []
    eval_reward_leak = 0.2
    discarded_takeovers = 10
    for epoch in range(epochs):
      print(f"Epoch {epoch} of {epochs}")
      optimizer.zero_grad()
    
      windows = []

      robot_idxs = []
      for robot_idx, robot in enumerate(robots):
        samples = 2 if robot["id"] in highlighted_robots else 1
        for _ in range(samples):
          robot_idxs.append(robot_idx)
          episode = random.choice(robot["episodes"])
          window_start = random.randint(0, len(episode) - config.window_size)
          window_end = window_start + config.window_size
          window = episode[window_start:window_end]
          windows.append(window)
      body_filters_batch = body_filters[robot_idxs]
      actuator_masks_batch = actuator_masks[robot_idxs]
      signatures_batch = signatures[robot_idxs]
      memory = torch.zeros(len(windows), config.memory_size, 5, 5)
      messages = torch.zeros(len(windows), config.message_size, 5, 5)
      memory = memory.to(device)
      messages = messages.to(device)
      
      total_loss = torch.tensor(0.0, device=device)
      action_losses = []
      encoding_losses = []
      for step in range(config.window_size):
        states = torch.cat([flat_to_space(windows[r][step]["state"], body_filters_batch[r].squeeze(0)) for r in range(len(windows))], dim=0)
        expert_actions = torch.cat([flat_to_space(windows[r][step]["action"].unsqueeze(-1), actuator_masks_batch[r].squeeze(0)) for r in range(len(windows))], dim=0)
        states = states.to(device)
        expert_actions = expert_actions.to(device)
        
        agent_action, value, encoding, memory, messages = model(states, memory, messages, body_filters_batch)

        if step > config.window_size / 2:
          # avg_encoding = encoding.sum(dim=(2,3)) / body_filters_batch.sum(dim=(2,3))
          signatures_expanded = signatures_batch.unsqueeze(-1).unsqueeze(-1)
          encoding_mask = body_filters_batch * config.encoding_loss_weight
          encoding_loss = ((encoding - signatures_expanded)**2 * encoding_mask).mean()
          action_masked = agent_action.unsqueeze(1) * actuator_masks_batch
          action_loss = nn.functional.mse_loss(action_masked, expert_actions)
          total_loss += action_loss + encoding_loss
          action_losses.append(action_loss.item())
          encoding_losses.append(encoding_loss.item())
      
      total_loss.backward()
      torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
      mlflow.log_metrics({
        "action_loss": np.mean(action_losses),
        "encoding_loss": np.mean(encoding_losses),
        "loss": total_loss.item() / (len(window)/2),
      }, step=epoch )
      optimizer.step()
    
      if epoch % 100 == 99:
        print(f"Evaluating at epoch {epoch}")
        model.eval()
        rewards = []
        holdout_rewards = []
        render = epoch % 500 == 499
        trajectory_length = 500
        # Takeover window decided by discarded count (by reward) from last eval
        takeover_window = list(range(15, 150)) if discarded_takeovers < 5 else list(range(1, 50))
        discarded_takeovers = 0
        for robot in robots:
          # Expert Agent Takeover Eval
          for swap_step in random.sample(takeover_window, 2):
            filename = os.path.join(episode_recordings_dir, f"recorded_trajectory_{robot['id']}_epoch_{epoch}_TAKEOVER_{swap_step}.mp4")
            eval_trajectory = record_trajectory(model, robot, config, trajectory_length, render=render, filename=filename, swap_step=swap_step)
            relative_reward = np.mean([e["reward"] for e in eval_trajectory]) / np.mean([e["reward"] for e in robot["episodes"][0]])
            if len(eval_trajectory) < config.window_size * 2: 
              print(f"Eval trajectory to small for training window. Robot: {robot['id']}, Epoch: {epoch}, Swap step: {swap_step}")
            elif relative_reward < 0.5:
              print(f"Eval trajectory discarded for low reward. Robot: {robot['id']}, Epoch: {epoch}, Swap step: {swap_step}")
              discarded_takeovers += 1
            else:
              robot["episodes"] = robot["episodes"][:1] + robot["episodes"][1:][-9:] + [eval_trajectory]
            if render: mlflow.log_artifact(filename)

          # Full Agent Control Eval
          filename = os.path.join(episode_recordings_dir, f"recorded_trajectory_{robot['id']}_epoch_{epoch}.mp4")
          eval_trajectory = record_trajectory(model, robot, config, trajectory_length, render=render, filename=filename)
          relative_reward = np.mean([e["reward"] for e in eval_trajectory]) / np.mean([e["reward"] for e in robot["episodes"][0]])
          if len(eval_trajectory) < config.window_size * 2:
            print(f"Eval trajectory to small for training window. Robot: {robot['id']}, Epoch: {epoch}")
          elif relative_reward < 0.3:
            print(f"Eval trajectory discarded for low reward. Robot: {robot['id']}, Epoch: {epoch}")
          else: 
            robot["episodes"] = robot["episodes"][:1] + robot["episodes"][1:][-9:] + [eval_trajectory]
          eval_rewards_by_robot[robot["id"]] = (1-eval_reward_leak) * eval_rewards_by_robot[robot["id"]] + eval_reward_leak * relative_reward
          if render: mlflow.log_artifact(filename)
          rewards.append(relative_reward)
          mlflow.log_metric(f"eval_reward_{robot['id']}", relative_reward, step=epoch)

        # Holdout body eval
        for robot in robots_holdout:
          filename = os.path.join(episode_recordings_dir, f"recorded_trajectory_HOLDOUT_{robot['id']}_epoch_{epoch}.mp4")
          eval_trajectory = record_trajectory(model, robot, config, trajectory_length, render=render, filename=filename)
          if not eval_trajectory:
            print(f"failed to record eval for holdout robot: {robot['id']}")
            continue
          relative_reward = np.mean([e["reward"] for e in eval_trajectory]) / np.mean([e["reward"] for e in robot["episodes"][0]])
          if render: mlflow.log_artifact(filename)
          holdout_rewards.append(relative_reward)
          mlflow.log_metric(f"eval_reward_HOLDOUT_{robot['id']}", relative_reward, step=epoch)
        sorted_robots_by_eval = sorted(eval_rewards_by_robot.items(), key=lambda x: x[1])[:2]
        highlighted_robots = [robot_id for robot_id, _ in sorted_robots_by_eval]
        for robot in robots:
          mlflow.log_metric(f"robot_{robot['id']}_highlighted", 1 if robot["id"] in highlighted_robots else 0, step=epoch)
        mlflow.log_metrics({
          "eval_reward": np.mean(rewards),
          "eval_holdout_reward": np.mean(holdout_rewards),
        }, step=epoch)
        torch.save(model.state_dict(), os.path.join(checkpoints_dir, f"model_epoch_{epoch}.pth"))
        mlflow.log_artifact(os.path.join(checkpoints_dir, f"model_epoch_{epoch}.pth"), artifact_path="checkpoints")
        if np.mean(rewards) > best_reward:
          best_reward = np.mean(rewards)
          torch.save(model.state_dict(), os.path.join(checkpoints_dir, f"best_model.pth"))
          mlflow.log_artifact(os.path.join(checkpoints_dir, f"best_model.pth"), artifact_path="checkpoints")
          mlflow.log_metrics({
            "best_reward": best_reward,
            "best_reward_epoch": epoch,
          }, step=epoch)
        model.train()
    return best_reward
  
def create_robot_from_class(robot):
    actuator_mask = (robot.body >= 3)
    body_filter = robot.body > 0
    corners = get_corner_indices(robot.body)
    body = robot.body
    connections = get_full_connectivity(body)
    voxel_count = np.sum(body_filter)
    robot_dict = {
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
    }
    return robot_dict

if __name__ == "__main__":
  dataset = load_dataset("EvoGym/robots-with-policies")
  df = dataset["train"].to_pandas()
  print(df["env_name"].unique())
  walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
  selected = [0,2,4,6,8,10,12,14,16,18]
  selected_holdout = [1,3,5,7,9,11,13,15,17,19]
  walkers_training = walkers.iloc[selected]
  walkers_holdout = walkers.iloc[selected_holdout]
  n_weights = 5
  action_distance_weight_base = 0.16
  action_distance_weight_decay = 0.3
  action_distance_weights = np.array([action_distance_weight_base * action_distance_weight_decay ** i for i in range(n_weights)])
  encoding_loss_weight = 0.1

  config = Config(message_size=16, 
                memory_size=32, 
                memory_decay_factor=0.1,
                message_decay_factor=1,
                observation_size=23, 
                embedding_size=4, 
                message_step_count=4,
                encoding_loss_weight=encoding_loss_weight,
                action_distance_weights=action_distance_weights,
                window_size=40,
                hidden_size=128,
                )
  # encoder = pretrained_encoder(os.path.join(project_dir, "body_autoencoder_VAE_MLFLOW.pth"))
  robots = []
  robots_holdout = []
  cached_signatures = load_cached_signatures()
  for index in walkers_training.index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    robots.append(create_robot_from_class(robot))
  for index in walkers_holdout.index:
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])
    robots_holdout.append(create_robot_from_class(robot))
  model = NCA_Model(config)

  for robot in robots + robots_holdout:
    cache_path = os.path.join(expert_episodes_cache_dir, f"robot_{robot['id']}.pkl")
    with open(cache_path, "rb") as f:
      episode = pickle.load(f)
    print("total reward: ", sum([e["reward"] for e in episode]))
    robot["episodes"] = [episode]
    
  optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
  behaviour_cloning(model, robots, robots_holdout, config, 25000, optimizer)
  # sampler = optuna.samplers.TPESampler()
  # study = optuna.create_study(
  #   study_name="final_nca_project_model_05_RL",
  #   direction="maximize",
  #   # pruner=pruner,   
  #   sampler=sampler,
  # )
  # study.optimize(lambda trial: behaviour_cloning(model, messenger, robots, config, 100, optimizer, trial), n_trials=30)  
