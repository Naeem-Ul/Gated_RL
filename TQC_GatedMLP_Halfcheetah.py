import gymnasium as gym
import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import os
import pickle
import random
import imageio
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

# =============================
# CONFIGS
# =============================
MUJOCO_CONFIGS = {
    "HalfCheetah-v4": dict(batch_size=256, start_steps=10_000, lr_actor=3e-4, lr_critic=3e-4,
                           n_quantiles=25, top_drop=5, num_critics=2, policy_delay=1,
                           grad_clip=None, total_steps=1_000_000, eval_every=50_000, target_entropy=None),
    "Hopper-v4": dict(batch_size=256, start_steps=10_000, lr_actor=3e-4, lr_critic=3e-4,
                      n_quantiles=25, top_drop=5, num_critics=2, policy_delay=1,
                      grad_clip=None, total_steps=1_000_000, eval_every=50_000, target_entropy=None),
    "Walker2d-v4": dict(batch_size=256, start_steps=10_000, lr_actor=3e-4, lr_critic=3e-4,
                        n_quantiles=25, top_drop=5, num_critics=2, policy_delay=1,
                        grad_clip=None, total_steps=1_000_000, eval_every=50_000, target_entropy=None),
    "Ant-v4": dict(batch_size=256, start_steps=20_000, lr_actor=3e-4, lr_critic=3e-4,
                   n_quantiles=25, top_drop=5, num_critics=2, policy_delay=2,
                   grad_clip=None, total_steps=3_000_000, eval_every=100_000, target_entropy=None),
    "Humanoid-v4": dict(batch_size=512, start_steps=50_000, lr_actor=3e-4, lr_critic=3e-4,
                        n_quantiles=25, top_drop=5, num_critics=2, policy_delay=2,
                        grad_clip=1.0, total_steps=5_000_000, eval_every=200_000, target_entropy=None),
    "Reacher-v4": dict(batch_size=256, start_steps=5_000, lr_actor=3e-4, lr_critic=3e-4,
                       n_quantiles=25, top_drop=2, num_critics=2, policy_delay=1,
                       grad_clip=None, total_steps=300_000, eval_every=20_000, target_entropy=None),
    "Pusher-v4": dict(batch_size=256, start_steps=10_000, lr_actor=3e-4, lr_critic=3e-4,
                      n_quantiles=25, top_drop=5, num_critics=2, policy_delay=1,
                      grad_clip=None, total_steps=1_000_000, eval_every=50_000, target_entropy=None),
    "Swimmer-v4": dict(batch_size=256, start_steps=5_000, lr_actor=3e-4, lr_critic=3e-4,
                       n_quantiles=25, top_drop=2, num_critics=2, policy_delay=1,
                       grad_clip=None, total_steps=300_000, eval_every=20_000, target_entropy=None)
}

# =============================
# USER SETTINGS
# =============================
ENV_NAME = "HalfCheetah-v4"      # choose environment
MODE = "test"              # "train" or "test"
DIS_LAMBDA = 0.01           # critic disagreement regularization
VIDEO_PATH = "eval_video.mp4"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================
# AUTO CREATE FOLDERS
# =============================
SAVE_DIR = f"./TQC_GatedMLP_{ENV_NAME}"
CKPT_DIR = os.path.join(SAVE_DIR, "checkpoints")
TB_DIR = os.path.join(SAVE_DIR, "tensorboard")
os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(TB_DIR, exist_ok=True)

cfg = MUJOCO_CONFIGS[ENV_NAME]

# =============================
# ENV INFO
# =============================
env = gym.make(ENV_NAME)
s_dim = env.observation_space.shape[0]
a_dim = env.action_space.shape[0]
MAX_ACTION = float(env.action_space.high[0])
env.close()

# =============================
# GATED MLP
# =============================
class GatedMLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden=256):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.gate1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.gate2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, output_dim)
        self.act = nn.ReLU()
    def forward(self, x):
        h = self.act(self.fc1(x)) * torch.sigmoid(self.gate1(x))
        h = self.act(self.fc2(h)) * torch.sigmoid(self.gate2(h))
        return self.out(h)

# =============================
# ACTOR
# =============================
class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = GatedMLP(s_dim, a_dim)
        self.log_std = nn.Parameter(torch.zeros(a_dim))
    def sample(self, s):
        mean = self.net(s)
        log_std = torch.clamp(self.log_std, -20, 2)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        z = dist.rsample()
        a = torch.tanh(z)
        logp = dist.log_prob(z) - torch.log(1 - a.pow(2) + 1e-6)
        return a * MAX_ACTION, logp.sum(-1, keepdim=True)

# =============================
# CRITIC
# =============================
class QuantileCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = GatedMLP(s_dim + a_dim, cfg["n_quantiles"])
    def forward(self, s, a):
        return self.net(torch.cat([s, a], dim=1))

# =============================
# REPLAY BUFFER
# =============================
class ReplayBuffer:
    def __init__(self):
        self.data = []
    def add(self, transition):
        if len(self.data) >= cfg["batch_size"] * 4000:
            self.data.pop(0)
        s, a, r, ns, d = transition
        if isinstance(s, torch.Tensor): s = s.cpu().numpy()
        if isinstance(ns, torch.Tensor): ns = ns.cpu().numpy()
        self.data.append((s, a, r, ns, d))
    def sample(self):
        batch = random.sample(self.data, cfg["batch_size"])
        s, a, r, ns, d = zip(*batch)
        return (torch.tensor(np.array(s), device=device, dtype=torch.float32),
                torch.tensor(np.array(a), device=device, dtype=torch.float32),
                torch.tensor(np.array(r), device=device, dtype=torch.float32).unsqueeze(1),
                torch.tensor(np.array(ns), device=device, dtype=torch.float32),
                torch.tensor(np.array(d), device=device, dtype=torch.float32).unsqueeze(1))
    def save(self):
        with open(os.path.join(CKPT_DIR, "buffer.pkl"), "wb") as f:
            pickle.dump(self.data, f)
    def load(self):
        if os.path.exists(os.path.join(CKPT_DIR, "buffer.pkl")):
            with open(os.path.join(CKPT_DIR, "buffer.pkl"), "rb") as f:
                self.data = pickle.load(f)

# =============================
# UTILS
# =============================
def soft_update(net, tgt, tau=0.005):
    for p, tp in zip(net.parameters(), tgt.parameters()):
        tp.data.copy_(tau * p.data + (1 - tau) * tp.data)

def quantile_loss(pred, target, taus):
    u = target.unsqueeze(1) - pred.unsqueeze(2)  # [batch, n_pred, n_target]
    huber = torch.where(u.abs() < 1, 0.5 * u.pow(2), u.abs() - 0.5)
    taus = taus.view(1, 1, -1)
    return (torch.abs(taus - (u < 0).float()) * huber).mean()

# =============================
# AUTO-ENTROPY
# =============================
target_entropy = cfg["target_entropy"] if cfg["target_entropy"] is not None else -a_dim
log_alpha = torch.zeros(1, requires_grad=True, device=device)
alpha_opt = torch.optim.Adam([log_alpha], lr=cfg["lr_actor"])
def get_alpha(): return log_alpha.exp()

# =============================
# SAVE / LOAD
# =============================
def save_checkpoint(step, episode, best_reward):
    ckpt = {
        "actor": actor.state_dict(),
        "actor_t": actor_t.state_dict(),
        "critics": [c.state_dict() for c in critics],
        "critics_t": [c.state_dict() for c in critics_t],
        "actor_opt": actor_opt.state_dict(),
        "critic_opts": [o.state_dict() for o in critic_opts],
        "log_alpha": log_alpha.detach(),
        "alpha_opt": alpha_opt.state_dict(),
        "step": step,
        "episode": episode,
        "best_reward": best_reward,
        "buffer": buffer.data
    }
    torch.save(ckpt, os.path.join(CKPT_DIR, "latest.pt"))
    buffer.save()
    print(f"💾 Checkpoint saved at step {step}")

def load_checkpoint():
    path = os.path.join(CKPT_DIR, "latest.pt")
    if os.path.exists(path):
        ckpt = torch.load(path, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        actor_t.load_state_dict(ckpt["actor_t"])
        for c, sd in zip(critics, ckpt["critics"]): c.load_state_dict(sd)
        for c, sd in zip(critics_t, ckpt["critics_t"]): c.load_state_dict(sd)
        actor_opt.load_state_dict(ckpt["actor_opt"])
        for o, sd in zip(critic_opts, ckpt["critic_opts"]): o.load_state_dict(sd)
        log_alpha.data.copy_(ckpt["log_alpha"])
        alpha_opt.load_state_dict(ckpt["alpha_opt"])
        buffer.data = ckpt["buffer"]
        print("✅ Auto-resume from latest checkpoint")
        return ckpt["step"], ckpt["episode"], ckpt.get("best_reward", -float("inf"))
    return 0, 0, -float("inf")

# =============================
# EVALUATION
# =============================
def evaluate(actor, episodes=3, save_video=True):
    env_eval = gym.make(ENV_NAME, render_mode="rgb_array")
    frames, rewards = [], []
    for ep in range(episodes):
        s,_ = env_eval.reset()
        done = False
        ep_reward = 0
        while not done:
            with torch.no_grad():
                s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                a, _ = actor.sample(s_t)
                a = a.cpu().numpy()[0]
            s, r, term, trunc, _ = env_eval.step(a)
            done = term or trunc
            ep_reward += r
            if save_video: frames.append(env_eval.render())
        rewards.append(ep_reward)
        print(f"Eval Episode {ep+1}: Reward {ep_reward:.1f}")
    env_eval.close()
    if save_video and frames:
        imageio.mimsave(os.path.join(SAVE_DIR, VIDEO_PATH), frames, fps=30)
    return np.mean(rewards)

# =============================
# MODEL INIT
# =============================
actor = Actor().to(device)
actor_t = Actor().to(device)
actor_t.load_state_dict(actor.state_dict())
critics = [QuantileCritic().to(device) for _ in range(cfg["num_critics"])]
critics_t = [QuantileCritic().to(device) for _ in range(cfg["num_critics"])]
for c, ct in zip(critics, critics_t): ct.load_state_dict(c.state_dict())
actor_opt = torch.optim.Adam(actor.parameters(), lr=cfg["lr_actor"])
critic_opts = [torch.optim.Adam(c.parameters(), lr=cfg["lr_critic"]) for c in critics]
buffer = ReplayBuffer()
taus = torch.linspace(0, 1, cfg["n_quantiles"] + 1)[1:].to(device)
writer = SummaryWriter(log_dir=TB_DIR)

# =============================
# TRAIN OR TEST
# =============================
if MODE == "train":
    step, episode, best_reward = load_checkpoint()
    env = gym.make(ENV_NAME)
    s,_ = env.reset()
    ep_reward = 0

    for t in range(step, cfg["total_steps"]):
        # --- Select action
        if t < cfg["start_steps"]:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                s_t = torch.tensor(s, dtype=torch.float32, device=device).unsqueeze(0)
                a, _ = actor.sample(s_t)
                a = a.cpu().numpy()[0]

        ns, r, term, trunc, _ = env.step(a)
        done = term or trunc
        buffer.add((s, a, r, ns, float(done)))
        s = ns
        ep_reward += r

        if done:
            print(f"Episode {episode} | Reward {ep_reward:.1f}")
            writer.add_scalar("Episode/Reward", ep_reward, episode)
            s,_ = env.reset()
            ep_reward = 0
            episode += 1

        # --- Update networks
        if len(buffer.data) > cfg["batch_size"]:
            s_b, a_b, r_b, ns_b, d_b = buffer.sample()
            # Compute target quantiles
            with torch.no_grad():
                na, _ = actor_t.sample(ns_b)
                qs_all = torch.cat([c_t(ns_b, na) for c_t in critics_t], dim=1)
                qs_all, _ = qs_all.sort(dim=1)
                qs_target = qs_all[:, :-cfg["top_drop"]]

            # Update critics
            for c, opt in zip(critics, critic_opts):
                q_pred = c(s_b, a_b)
                target_for_critic = r_b + 0.99*(1-d_b)*qs_target[:, :q_pred.shape[1]]
                taus_for_critic = taus[:q_pred.shape[1]]
                tqc_loss = quantile_loss(q_pred, target_for_critic, taus_for_critic)

                if len(critics) > 1:
                    other_qs = torch.stack([c_i(s_b, a_b) for c_i in critics if c_i!=c], dim=0)
                    critic_disagreement = torch.var(other_qs.detach(), dim=0).mean()
                else:
                    critic_disagreement = torch.zeros(1, device=device)

                loss = tqc_loss + DIS_LAMBDA * critic_disagreement
                opt.zero_grad()
                loss.backward()
                opt.step()

            # Update actor
            a_new, logp_new = actor.sample(s_b)
            q_val = torch.cat([c(s_b, a_new) for c in critics], dim=1).mean(1, keepdim=True)
            alpha = get_alpha()
            a_loss = (alpha * logp_new - q_val).mean()
            actor_opt.zero_grad()
            a_loss.backward()
            actor_opt.step()

            # Update alpha
            alpha_loss = -(log_alpha * (logp_new + target_entropy).detach()).mean()
            alpha_opt.zero_grad()
            alpha_loss.backward()
            alpha_opt.step()

            # Soft update targets
            soft_update(actor, actor_t)
            for c, ct in zip(critics, critics_t):
                soft_update(c, ct)

        # --- Evaluation
        if (t+1) % cfg["eval_every"] == 0:
            mean_reward = evaluate(actor, episodes=3, save_video=True)
            writer.add_scalar("Eval/MeanReward", mean_reward, t+1)
            is_best = mean_reward > best_reward
            if is_best: best_reward = mean_reward
            save_checkpoint(t+1, episode, best_reward)

    env.close()
    writer.close()

else:  # TEST MODE
    step, episode, best_reward = load_checkpoint()
    mean_reward = evaluate(actor, episodes=5, save_video=True)
    print(f"✅ Test Complete | Mean Reward: {mean_reward:.2f}")
