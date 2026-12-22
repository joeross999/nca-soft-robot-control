import io
import torch
import torch.nn as nn
from datasets import load_dataset
import numpy as np
from dataclasses import dataclass

###### These imports are necessary for policy deserialization #######
from stable_baselines3.common.running_mean_std import RunningMeanStd
from a2c_ppo_acktr.model import Policy
#####################################################################
import mlflow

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

def body_to_one_hot(body):
  empty = np.zeros((5,5,5))
  for i in range(5):
    empty[:,:, i] = body == i
  return empty 


def pretrained_encoder(path):
  encoder = AutoEncoder(latent_size=8)
  encoder.load_state_dict(torch.load(path, weights_only=False))
  encoder.eval()
  return encoder

def encode_body(encoder, body):
  body_encoded = body_to_one_hot(body)
  body_tensor = torch.tensor(body_encoded).unsqueeze(0).permute(0, 3, 1, 2).float()
  return encoder.encode(body_tensor).squeeze(0).detach().numpy()
  
class AutoEncoder(nn.Module):
  def __init__(self, latent_size):
    super(AutoEncoder, self).__init__()
    self.latent_size = latent_size

    self.encoder = nn.Sequential(
      nn.Conv2d(5, 8, 3, stride=1, padding=1),
      nn.ReLU(),
      nn.Conv2d(8, 16, 3, stride=1, padding=1),
      nn.ReLU(),
    )
    
    self.encoder_to_latent = nn.Sequential(
      nn.Flatten(),
      nn.Linear(16*25, 64),
      nn.ReLU(),
      nn.Dropout(0.3),
      nn.Linear(64, latent_size),
      nn.Tanh(),
    )
    
    self.latent_to_decoder = nn.Sequential(
      nn.Linear(latent_size, 64),
      nn.ReLU(),
      nn.Linear(64, 16*25),
      nn.ReLU(),
    )
    
    self.decoder = nn.Sequential(
      nn.Conv2d(16, 8, 3, stride=1, padding=1),
      nn.ReLU(),
      nn.Conv2d(8, 5, 3, stride=1, padding=1),
    )
    
  def encode(self, body):
    x = self.encoder(body)
    return self.encoder_to_latent(x)
  
  def decode(self, latent):
    x = self.latent_to_decoder(latent)
    x = x.view(-1, 16, 5, 5)
    return self.decoder(x)
  
  def forward(self, body):
    latent = self.encode(body)
    return self.decode(latent)

if __name__ == "__main__":
  # mlflow.set_tracking_uri("http://127.0.0.1:5010")  # portability: commented out so MLflow uses MLFLOW_TRACKING_URI if set, otherwise a local store
  mlflow.set_experiment("final_body_autoencoder")
  epochs = 1000
  lr = 0.001
  autoencoder = AutoEncoder(latent_size=8)
  
  with mlflow.start_run():
    mlflow.log_params({
      "epochs": epochs,
      "lr": lr,
      "latent_size": autoencoder.latent_size,
    })
    
    dataset = load_dataset("EvoGym/robots-with-policies")
    df = dataset["train"].to_pandas()

    walkers = df[df["env_name"] == "Walker-v0"].sort_values("reward", ascending=False)
    index = walkers.index[18]  # index into the original dataset
    robot_with_policy_list = [RobotWithPolicy.from_dict(robot_dict) for robot_dict in dataset["train"]]
    walkers = [r for r in robot_with_policy_list if r.env_name == "Walker-v0" and r.body.shape == (5, 5)]
    bodies = [r.body for r in walkers]
    bodies = np.array(bodies)
    print(bodies.shape)
    
    bodies_encoded = np.array([body_to_one_hot(body) for body in bodies])
    bodies_tensor = torch.tensor(bodies_encoded).permute(0, 3, 1, 2).float()
    train = torch.tensor(bodies_tensor[:120])
    test = torch.tensor(bodies_tensor[120:])
    train_targets = train.argmax(dim=1)
    test_targets = test.argmax(dim=1)
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
      decoded = autoencoder(train)
      loss = loss_fn(decoded, train_targets)
      loss.backward()
      optimizer.step()
      optimizer.zero_grad()
      
      if epoch % 10 == 0:
        with torch.no_grad():
          decoded_test = autoencoder(test)
          loss_test = loss_fn(decoded_test, test_targets)
          predicted = decoded_test.argmax(dim=1)
          accuracy = (predicted == test_targets).float().mean()
          mlflow.log_metrics({
            "loss": loss.item(),
            "loss_test": loss_test.item(),
            "accuracy_test": accuracy.item(),
          }, step=epoch)
        print(f"Epoch {epoch}, Loss {loss.item()}, Loss Test {loss_test.item()}, Accuracy Test {accuracy.item()}")
    torch.save(autoencoder.state_dict(), "body_autoencoder.pth")
    mlflow.pytorch.log_model(autoencoder, "body_autoencoder")
  