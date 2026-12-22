import io
import torch
import gymnasium as gym
import evogym.envs
from datasets import load_dataset
import numpy as np
from dataclasses import dataclass
import imageio
###### These imports are necessary for policy deserialization #######
from stable_baselines3.common.running_mean_std import RunningMeanStd
from a2c_ppo_acktr.model import Policy
#####################################################################

### THIS IS SOURCE CODE FROM THE EVO_GYM LIBRARY ###
### IT'S INCLUDED HERE TO BE USED AS A DEMO OF A SINGLE PRETRAINED BODY ###
### AND I IMPORT THE CLASSES HERE IN SOME OF THE NOTEBOOKS TO ACCOMPLISH THE BEHAVIOR CLONING LEARNING ###

@dataclass
class RobotWithPolicy:
    uid: str
    body: np.ndarray
    connections: np.ndarray
    reward: float
    env_name: str
    generated_by: str
    policy_blob: bytes
    
    @classmethod
    def from_dict(cls, data: dict):
        return cls(
            uid=data["uid"],
            body=np.array(data["body"], dtype=np.int64),
            connections=np.array(data["connections"], dtype=np.int64),
            reward=data["reward"],
            env_name=data["env_name"],
            generated_by=data["generated_by"],
            policy_blob=data["policy_blob"],
        )
        
def deserialize_policy_and_rms(blob: bytes):
    """
    Deserialize the policy and running mean/std from a byte blob.
    """
    buffer = io.BytesIO(blob)
    return torch.load(buffer, weights_only=False, map_location='cpu')

def normalize_obs(
    obs: np.ndarray,
    obs_rms: RunningMeanStd,
    epsilon: float = 1e-8,
    clip_obs: float = 10.0
) -> np.ndarray:
    """
    Normalize the observation.
    """
    return np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + epsilon), -clip_obs, clip_obs)

if __name__ == "__main__":
    dataset = load_dataset("EvoGym/robots-with-policies")
    df = dataset["train"].to_pandas()
    print(df["env_name"].unique())
    walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
    index = walkers.index[0]
    robot = RobotWithPolicy.from_dict(dataset["train"][int(index)])

    actor_critic, obs_rms = deserialize_policy_and_rms(robot.policy_blob)
    
    env = gym.make(
        robot.env_name,
        body=robot.body,
        connections=robot.connections,
        render_mode='human'
    )
    
    # Rollout
    recurrent_hidden_states = torch.zeros(1, actor_critic.recurrent_hidden_state_size)
    masks = torch.zeros(1, 1)
    obs, _ = env.reset()
    reward_sum = 0
    step_count = 0
    frames = []
    while True:
        frame = env.render()
        frames.append(frame)
        with torch.no_grad():
            obs = normalize_obs(obs, obs_rms)
            obs = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            value, action, _, recurrent_hidden_states = actor_critic.act(
                obs, recurrent_hidden_states, masks, deterministic=True
            )

        obs, reward, terminated, truncated, _ = env.step(action+1.0) # +1 needed for backwards compatibility, unfortunate
        done = terminated or truncated
        masks.fill_(0.0 if (done) else 1.0)
        reward_sum += reward
        step_count += 1
        if done == True:
            print(f"Total reward: {reward_sum}")
            print(f"Step count: {step_count}")
            break
    
    # imageio.mimsave('./model_01_resources/expert_episode.mp4', frames, fps=50)
    env.close()