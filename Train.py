import os
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Normal
from collections import deque
from torch.utils.tensorboard import SummaryWriter
import random
import csv

# ------------------------------
# Hyperparameters
# ------------------------------
ENV_NAME = "Ant-v4"
GAMMA = 0.99
TAU = 0.005
LR = 3e-4
ALPHA = 0.2
BATCH_SIZE = 256
REPLAY_SIZE = 1_000_000
TOTAL_STEPS = 3_000_000
START_STEPS = 10000
UPDATE_AFTER = 1000
UPDATE_EVERY = 50
SAVE_PATH = "./sac_checkpoints"
CSV_FILE = "./sac_rewards.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------
# Replay Buffer
# ------------------------------
class ReplayBuffer:
    def __init__(self, state_dim, action_dim, size):
        self.state_buffer = np.zeros((size, state_dim), dtype=np.float32)
        self.action_buffer = np.zeros((size, action_dim), dtype=np.float32)
        self.reward_buffer = np.zeros(size, dtype=np.float32)
        self.next_state_buffer = np.zeros((size, state_dim), dtype=np.float32)
        self.done_buffer = np.zeros(size, dtype=np.float32)
        self.ptr, self.size, self.max_size = 0, 0, size

    def add(self, state, action, reward, next_state, done):
        self.state_buffer[self.ptr] = state
        self.action_buffer[self.ptr] = action
        self.reward_buffer[self.ptr] = reward
        self.next_state_buffer[self.ptr] = next_state
        self.done_buffer[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size):
        idxs = np.random.randint(0, self.size, size=batch_size)
        return dict(
            state=torch.FloatTensor(self.state_buffer[idxs]).to(device),
            action=torch.FloatTensor(self.action_buffer[idxs]).to(device),
            reward=torch.FloatTensor(self.reward_buffer[idxs]).unsqueeze(1).to(device),
            next_state=torch.FloatTensor(self.next_state_buffer[idxs]).to(device),
            done=torch.FloatTensor(self.done_buffer[idxs]).unsqueeze(1).to(device)
        )

# ------------------------------
# Actor and Critic Networks
# ------------------------------
def mlp(input_dim, output_dim, hidden_dims=(256, 256), activation=nn.ReLU):
    layers = []
    prev_dim = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev_dim, h))
        layers.append(activation())
        prev_dim = h
    layers.append(nn.Linear(prev_dim, output_dim))
    return nn.Sequential(*layers)

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, max_action):
        super().__init__()
        self.net = mlp(state_dim, 2*action_dim)
        self.action_dim = action_dim
        self.max_action = max_action

    def forward(self, state):
        mu_log_std = self.net(state)
        mu, log_std = mu_log_std[:, :self.action_dim], mu_log_std[:, self.action_dim:]
        log_std = torch.clamp(log_std, -20, 2)
        std = log_std.exp()
        dist = Normal(mu, std)
        return dist

    def sample(self, state):
        dist = self.forward(state)
        z = dist.rsample()
        action = torch.tanh(z) * self.max_action
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(1, keepdim=True)
        return action, log_prob

class Critic(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.q1 = mlp(state_dim + action_dim, 1)
        self.q2 = mlp(state_dim + action_dim, 1)

    def forward(self, state, action):
        sa = torch.cat([state, action], dim=1)
        return self.q1(sa), self.q2(sa)

# ------------------------------
# SAC Agent
# ------------------------------
class SACAgent:
    def __init__(self, state_dim, action_dim, max_action):
        self.actor = Actor(state_dim, action_dim, max_action).to(device)
        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = Critic(state_dim, action_dim).to(device)
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=LR)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=LR)

        self.max_action = max_action

    def select_action(self, state, evaluate=False):
        state = torch.FloatTensor(state).unsqueeze(0).to(device)
        if evaluate:
            with torch.no_grad():
                dist = self.actor(state)
                action = torch.tanh(dist.mean) * self.max_action
                return action.cpu().numpy()[0]
        else:
            action, _ = self.actor.sample(state)
            return action.cpu().detach().numpy()[0]

    def train(self, replay_buffer):
        batch = replay_buffer.sample(BATCH_SIZE)
        state, action, reward, next_state, done = batch['state'], batch['action'], batch['reward'], batch['next_state'], batch['done']

        # Critic update
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_state)
            q1_target, q2_target = self.critic_target(next_state, next_action)
            q_target = reward + GAMMA * (1 - done) * (torch.min(q1_target, q2_target) - ALPHA * next_log_prob)

        q1, q2 = self.critic(state, action)
        critic_loss = nn.MSELoss()(q1, q_target) + nn.MSELoss()(q2, q_target)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        # Actor update
        action_pi, log_pi = self.actor.sample(state)
        q1_pi, q2_pi = self.critic(state, action_pi)
        actor_loss = (ALPHA * log_pi - torch.min(q1_pi, q2_pi)).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

        # Soft update target networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(TAU * param.data + (1 - TAU) * target_param.data)

        return critic_loss.item(), actor_loss.item()

    def save(self, filename):
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_opt': self.actor_opt.state_dict(),
            'critic_opt': self.critic_opt.state_dict()
        }, filename)

    def load(self, filename):
        checkpoint = torch.load(filename)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_opt.load_state_dict(checkpoint['actor_opt'])
        self.critic_opt.load_state_dict(checkpoint['critic_opt'])

# ------------------------------
# Training Loop
# ------------------------------
# ------------------------------
# Training Loop with Progress Printing
# ------------------------------
def train():
    env = gym.make(ENV_NAME, render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    replay_buffer = ReplayBuffer(state_dim, action_dim, REPLAY_SIZE)
    agent = SACAgent(state_dim, action_dim, max_action)
    writer = SummaryWriter(log_dir="./tensorboard_sac")

    start_step = 0
    checkpoint_file = os.path.join(SAVE_PATH, "sac.pth")
    if os.path.exists(checkpoint_file):
        print("Loading checkpoint...")
        agent.load(checkpoint_file)
        print("Checkpoint loaded.")

    # CSV setup
    csv_exists = os.path.exists(CSV_FILE)
    csv_file = open(CSV_FILE, mode='a', newline='')
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["episode", "reward", "length"])

    state, _ = env.reset()
    episode_reward, episode_len = 0, 0
    episode = 0
    reward_history = deque(maxlen=50)  # For printing average reward

    for t in range(start_step, TOTAL_STEPS):
        if t < START_STEPS:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.add(state, action, reward, next_state, done)

        state = next_state
        episode_reward += reward
        episode_len += 1

        if done:
            reward_history.append(episode_reward)
            avg_reward = np.mean(reward_history)
            print(f"Step: {t+1}, Episode: {episode}, Reward: {episode_reward:.2f}, Length: {episode_len}, Avg Reward (50): {avg_reward:.2f}")

            writer.add_scalar("Reward/train", episode_reward, episode)
            csv_writer.writerow([episode, episode_reward, episode_len])
            csv_file.flush()

            state, _ = env.reset()
            episode_reward, episode_len = 0, 0
            episode += 1

        if t >= UPDATE_AFTER and t % UPDATE_EVERY == 0:
            for _ in range(UPDATE_EVERY):
                critic_loss, actor_loss = agent.train(replay_buffer)
            writer.add_scalar("Loss/critic", critic_loss, t)
            writer.add_scalar("Loss/actor", actor_loss, t)

        if (t + 1) % 5000 == 0:
            agent.save(checkpoint_file)
            print(f"Step {t+1}: checkpoint saved.")

    csv_file.close()
    env.close()
    agent.save(checkpoint_file)
    print("Training finished.")

    env = gym.make(ENV_NAME, render_mode=None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    replay_buffer = ReplayBuffer(state_dim, action_dim, REPLAY_SIZE)
    agent = SACAgent(state_dim, action_dim, max_action)
    writer = SummaryWriter(log_dir="./tensorboard_sac")

    start_step = 0
    checkpoint_file = os.path.join(SAVE_PATH, "sac.pth")
    if os.path.exists(checkpoint_file):
        print("Loading checkpoint...")
        agent.load(checkpoint_file)
        print("Checkpoint loaded.")

    # CSV setup
    csv_exists = os.path.exists(CSV_FILE)
    csv_file = open(CSV_FILE, mode='a', newline='')
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(["episode", "reward", "length"])

    state, _ = env.reset()
    episode_reward, episode_len = 0, 0
    episode = 0

    for t in range(start_step, TOTAL_STEPS):
        if t < START_STEPS:
            action = env.action_space.sample()
        else:
            action = agent.select_action(state)

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay_buffer.add(state, action, reward, next_state, done)

        state = next_state
        episode_reward += reward
        episode_len += 1

        if done:
            writer.add_scalar("Reward/train", episode_reward, episode)
            csv_writer.writerow([episode, episode_reward, episode_len])
            csv_file.flush()
            state, _ = env.reset()
            episode_reward, episode_len = 0, 0
            episode += 1

        if t >= UPDATE_AFTER and t % UPDATE_EVERY == 0:
            for _ in range(UPDATE_EVERY):
                critic_loss, actor_loss = agent.train(replay_buffer)
            writer.add_scalar("Loss/critic", critic_loss, t)
            writer.add_scalar("Loss/actor", actor_loss, t)

        if (t + 1) % 5000 == 0:
            agent.save(checkpoint_file)
            print(f"Step {t+1}: checkpoint saved.")

    csv_file.close()
    env.close()
    agent.save(checkpoint_file)
    print("Training finished.")

# ------------------------------
# Testing Loop
# ------------------------------
def test(episodes=5):
    env = gym.make(ENV_NAME, render_mode="human")
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    max_action = float(env.action_space.high[0])

    agent = SACAgent(state_dim, action_dim, max_action)
    agent.load(os.path.join(SAVE_PATH, "sac.pth"))
    print("Loaded trained agent.")

    for ep in range(episodes):
        state, _ = env.reset()
        done = False
        ep_reward = 0
        while not done:
            action = agent.select_action(state, evaluate=True)
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            ep_reward += reward
        print(f"Episode {ep+1}: Reward = {ep_reward}")
    env.close()

# ------------------------------
# Main
# ------------------------------
if __name__ == "__main__":
    mode = "train"  # change to "test" to evaluate
    if mode == "train":
        train()
    else:
        test()
