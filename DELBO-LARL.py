import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import random
from collections import deque
from CanalEnv import CanalEnv
from exportToExcel import export_to_excel

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    """Policy over the DELBO latent action space."""
    def __init__(self, state_dim, latent_action_dim, max_latent_action=2.0):
        super(Actor, self).__init__()

        self.hidden_size = (256, 256)

        self.l1 = nn.Linear(state_dim, self.hidden_size[0])
        self.l2 = nn.Linear(self.hidden_size[0], self.hidden_size[1])
        self.mean = nn.Linear(self.hidden_size[1], latent_action_dim)
        self.log_std = nn.Linear(self.hidden_size[1], latent_action_dim)

        self.max_latent_action = max_latent_action
        self.delbo_entropy_scale = 0.5

    def _build_entropy_weights(self, delbo_scores, batch_size, device):
        if delbo_scores is None:
            return None

        if not torch.is_tensor(delbo_scores):
            delbo_scores = torch.tensor(delbo_scores, dtype=torch.float32, device=device)
        else:
            delbo_scores = delbo_scores.to(device=device, dtype=torch.float32)

        if delbo_scores.dim() == 1:
            delbo_scores = delbo_scores.unsqueeze(0)
        if delbo_scores.size(0) == 1 and batch_size > 1:
            delbo_scores = delbo_scores.expand(batch_size, -1)

        norm_scores = torch.clamp(delbo_scores, min=0.0, max=1.0)
        min_weight = 0.3
        return min_weight + (1.0 - min_weight) * norm_scores

    def forward(self, state, decoder, evaluate=False, delbo_scores=None):
        a = F.relu(self.l1(state))
        a = F.relu(self.l2(a))

        mean = self.mean(a)
        log_std = self.log_std(a)
        log_std = torch.clamp(log_std, -20, 2)
        std = log_std.exp()

        if evaluate:
            latent_action = self.max_latent_action * torch.tanh(mean)
            log_prob = 0
        else:
            normal = torch.distributions.Normal(mean, std)
            u = normal.rsample()
            latent_action_raw = torch.tanh(u)
            latent_action = self.max_latent_action * latent_action_raw
            log_prob = normal.log_prob(u)
            log_prob = log_prob - torch.log(1 - latent_action_raw.pow(2) + 1e-6)

            entropy_weights = self._build_entropy_weights(delbo_scores, log_prob.shape[0], state.device)
            if entropy_weights is not None:
                log_prob = (log_prob * entropy_weights).sum(dim=-1, keepdim=True)
            else:
                log_prob = log_prob.sum(dim=-1, keepdim=True)

        action = decoder(state, latent_action)

        return action, log_prob


class Critic(nn.Module):
    """Twin critic network for DELBO-LARL."""
    def __init__(self, state_dim, action_dim):
        super(Critic, self).__init__()

        self.hidden_size = (256, 256)

        self.l1 = nn.Linear(state_dim + action_dim, self.hidden_size[0])
        self.l2 = nn.Linear(self.hidden_size[0], self.hidden_size[1])
        self.l3 = nn.Linear(self.hidden_size[1], 1)

        self.l4 = nn.Linear(state_dim + action_dim, self.hidden_size[0])
        self.l5 = nn.Linear(self.hidden_size[0], self.hidden_size[1])
        self.l6 = nn.Linear(self.hidden_size[1], 1)

    def forward(self, state, action):
        q1 = F.relu(self.l1(torch.cat([state, action], 1)))
        q1 = F.relu(self.l2(q1))
        q1 = self.l3(q1)

        q2 = F.relu(self.l4(torch.cat([state, action], 1)))
        q2 = F.relu(self.l5(q2))
        q2 = self.l6(q2)
        return q1, q2


class Encoder(nn.Module):
    """State-action encoder for the DELBO VAE."""
    def __init__(self, state_dim, action_dim, latent_dim, hidden_dim=512):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.mean = nn.Linear(hidden_dim, latent_dim)
        self.log_std = nn.Linear(hidden_dim, latent_dim)

    def forward(self, state, action):
        x = F.relu(self.fc1(torch.cat([state, action], dim=1)))
        x = F.relu(self.fc2(x))
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, -20, 2)
        return mean, log_std


class Decoder(nn.Module):
    """Latent-action decoder that reconstructs environment actions."""
    def __init__(
        self,
        state_dim,
        latent_dim,
        action_dim,
        max_action=1.0,
        hidden_dim=512,
    ):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

        self.max_action = max_action

    def forward(self, state, latent_action):
        x = F.relu(self.fc1(torch.cat([state, latent_action], dim=1)))
        x = F.relu(self.fc2(x))
        x = self.max_action * torch.tanh(self.fc3(x))
        return x


class DELBO_VAE(nn.Module):
    """Offline VAE with DELBO-guided latent-noise modulation."""
    def __init__(
        self,
        state_dim,
        action_dim,
        latent_action_dim,
        hidden_dim=512,
        max_action=1.0,
        max_latent_action=2.0,
        beta_rec=1.0,
        beta_kl=0.01,
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_action_dim = latent_action_dim
        self.max_action = max_action
        self.max_latent_action = max_latent_action

        self.score_lambda = 0.9
        self.raw_score_lambda = 0.9
        self.delbo_guidance_scale = 0.5
        self.score_freq = 30
        self.score_diag_window = 20
        self.score_diag_history = deque(maxlen=self.score_diag_window)

        self.encoder = Encoder(state_dim, action_dim, latent_action_dim, hidden_dim)
        self.decoder = Decoder(state_dim, latent_action_dim, action_dim, max_action, hidden_dim)

        self.register_buffer("score", torch.zeros(self.latent_action_dim, device=device))
        self.register_buffer("mse_score_ema", torch.zeros(self.latent_action_dim, device=device))
        self.register_buffer("kl_score_ema", torch.zeros(self.latent_action_dim, device=device))
        self.score_init = False
        self.raw_score_init = False

        self.beta_rec = beta_rec
        self.beta_kl = beta_kl

    def _minmax_normalize(self, scores):
        score_max = scores.max().detach()
        score_min = scores.min().detach()
        return (scores - score_min) / (score_max - score_min + 1e-8)

    def _update_raw_score_ema(self, mse_scores, kl_scores):
        mse_scores = mse_scores.detach()
        kl_scores = kl_scores.detach()

        if self.raw_score_init:
            self.mse_score_ema.mul_(self.raw_score_lambda).add_(mse_scores, alpha=1 - self.raw_score_lambda)
            self.kl_score_ema.mul_(self.raw_score_lambda).add_(kl_scores, alpha=1 - self.raw_score_lambda)
        else:
            self.mse_score_ema.copy_(mse_scores)
            self.kl_score_ema.copy_(kl_scores)
            self.raw_score_init = True

        return self.mse_score_ema, self.kl_score_ema

    def _score_correlation(self, x, y):
        x = x.float()
        y = y.float()
        x_centered = x - x.mean()
        y_centered = y - y.mean()
        denom = torch.sqrt(x_centered.pow(2).sum() * y_centered.pow(2).sum()) + 1e-8
        return ((x_centered * y_centered).sum() / denom).item()

    def _score_rank_correlation(self, x, y):
        x_rank = torch.argsort(torch.argsort(x)).float()
        y_rank = torch.argsort(torch.argsort(y)).float()
        return self._score_correlation(x_rank, y_rank)

    def _update_score_diagnostics(self):
        score_cpu = self.score.detach().float().cpu()
        self.score_diag_history.append(score_cpu.clone())

        diagnostics = {
            "mean": score_cpu.mean().item(),
            "std": score_cpu.std(unbiased=False).item(),
            "range": (score_cpu.max() - score_cpu.min()).item(),
            "history_size": len(self.score_diag_history),
        }

        if len(self.score_diag_history) >= 2:
            prev_score = self.score_diag_history[-2]
            diagnostics["pearson_prev"] = self._score_correlation(prev_score, score_cpu)
            diagnostics["spearman_prev"] = self._score_rank_correlation(prev_score, score_cpu)

        if len(self.score_diag_history) >= 3:
            pearson_values = []
            spearman_values = []
            history = list(self.score_diag_history)
            for prev_score, next_score in zip(history[:-1], history[1:]):
                pearson_values.append(self._score_correlation(prev_score, next_score))
                spearman_values.append(self._score_rank_correlation(prev_score, next_score))

            stacked_scores = torch.stack(history, dim=0)
            diagnostics["pearson_recent_mean"] = float(np.mean(pearson_values))
            diagnostics["spearman_recent_mean"] = float(np.mean(spearman_values))
            diagnostics["temporal_std_mean"] = stacked_scores.std(dim=0, unbiased=False).mean().item()

        return diagnostics

    def _format_score_diagnostics(self, diagnostics, prefix="score_diag"):
        ordered_keys = [
            "mean",
            "std",
            "range",
            "pearson_prev",
            "spearman_prev",
            "pearson_recent_mean",
            "spearman_recent_mean",
            "temporal_std_mean",
            "history_size",
        ]
        parts = []
        for key in ordered_keys:
            if key not in diagnostics:
                continue
            value = diagnostics[key]
            if isinstance(value, float):
                parts.append(f"{key}={value:.4f}")
            else:
                parts.append(f"{key}={value}")
        return prefix + ": " + ", ".join(parts)

    def reparameterize(self, mean, std):
        """Sample a latent action with the reparameterization trick."""
        eps = torch.randn_like(std)
        latent = torch.tanh(mean + eps * std) * self.max_latent_action

        return latent

    def encode(self, state, action):
        """Encode a state-action pair into a latent Gaussian."""
        return self.encoder(state, action)

    def decode(self, state, latent):
        """Decode a latent action back to the environment action space."""
        return self.decoder(state, latent)

    def get_latent_gate(self, min_gate=0.3):
        """Build a soft latent gate from DELBO scores for RL-time decoding."""
        if not self.score_init:
            return torch.ones_like(self.score)
        score = torch.clamp(self.score.detach(), min=0.0, max=1.0)
        return min_gate + (1.0 - min_gate) * score

    def decode_with_score(self, state, latent):
        """Decode latent actions after softly suppressing low-score dimensions."""
        gate = self.get_latent_gate().to(device=latent.device, dtype=latent.dtype)
        return self.decoder(state, latent * gate.unsqueeze(0))

    def forward(self, state, action):
        """Single stochastic reconstruction with DELBO-modulated latent noise."""
        mean, log_std = self.encode(state, action)
        std = torch.exp(log_std)
        control_score = self.score.detach()
        noise_scale = torch.clamp(1.0 - control_score, min=0.1, max=1.0)

        recon_action = torch.zeros_like(action, device=device)
        
        k=1 #5
        for _ in range(k):
            z = self.reparameterize(mean, std * noise_scale)
            recon_action += self.decode(state, z) / k

        return recon_action, mean, log_std

    def _update_delbo_scores(
        self,
        state,
        action,
        mean=None,
        log_std=None,
        std=None,
        latent=None,
        sample_weights=None,
        return_details=False,
    ):
        """Update the latent-dimension importance scores used by DELBO."""
        if latent is None:
            latent = self.reparameterize(mean, std)

        normalized_weights = None
        if sample_weights is not None:
            normalized_weights = torch.as_tensor(sample_weights, dtype=torch.float32, device=state.device).view(-1)
            if normalized_weights.numel() != state.shape[0]:
                raise ValueError(
                    f"sample_weights length must match batch size: {normalized_weights.numel()} vs {state.shape[0]}"
                )
            normalized_weights = torch.clamp(normalized_weights, min=0.0)
            normalized_weights = normalized_weights / (normalized_weights.sum() + 1e-8)

        kl_per_dim = 0.5 * (mean.pow(2) + std.pow(2) - 2 * log_std - 1)
        if normalized_weights is None:
            kl_scores = kl_per_dim.mean(dim=0)
        else:
            kl_scores = (kl_per_dim * normalized_weights.unsqueeze(1)).sum(dim=0)

        recon_action_full = self.decode(state, latent)
        if normalized_weights is None:
            mse_full = F.mse_loss(recon_action_full, action, reduction="mean")
            mse_full_per_sample = None
        else:
            mse_full_per_sample = F.mse_loss(recon_action_full, action, reduction="none").mean(dim=1)
            mse_full = (mse_full_per_sample * normalized_weights).sum()

        mse_scores = torch.zeros(self.latent_action_dim, device=state.device)
        for i in range(self.latent_action_dim):
            latent_i = latent.clone()
            latent_i[:, i] = 0.0
            recon_action_i = self.decode(state, latent_i)
            if normalized_weights is None:
                mse_i = F.mse_loss(recon_action_i, action, reduction="mean")
                mse_scores[i] = torch.relu(mse_i - mse_full)
            else:
                mse_i_per_sample = F.mse_loss(recon_action_i, action, reduction="none").mean(dim=1)
                mse_delta = ((mse_i_per_sample - mse_full_per_sample) * normalized_weights).sum()
                mse_scores[i] = torch.relu(mse_delta)

        ema_mse_scores, ema_kl_scores = self._update_raw_score_ema(mse_scores, kl_scores)
        norm_kl = self._minmax_normalize(ema_kl_scores)
        norm_mse = self._minmax_normalize(ema_mse_scores)
        instant_scores = 0.5 * norm_kl + 0.5 * norm_mse
        score_contrast = 2.0
        score_center = instant_scores.mean()
        instant_scores = torch.clamp(
            score_center + score_contrast * (instant_scores - score_center),
            min=0.0,
            max=1.0,
        )

        if self.score_init:
            self.score = self.score_lambda * self.score + (1 - self.score_lambda) * instant_scores
        else:
            self.score = instant_scores
            self.score_init = True

        score_diagnostics = self._update_score_diagnostics()

        if return_details:
            return self.score, {
                "instant_scores": instant_scores.detach(),
                "norm_mse": norm_mse.detach(),
                "norm_kl": norm_kl.detach(),
                "mse_scores": mse_scores.detach(),
                "kl_scores": kl_scores.detach(),
                "ema_mse_scores": ema_mse_scores.detach().clone(),
                "ema_kl_scores": ema_kl_scores.detach().clone(),
                "sample_weight_min": normalized_weights.min().detach() if normalized_weights is not None else None,
                "sample_weight_max": normalized_weights.max().detach() if normalized_weights is not None else None,
                "sample_weight_mean": normalized_weights.mean().detach() if normalized_weights is not None else None,
                "diagnostics": score_diagnostics,
            }

        return self.score

    def _compute_raw_importance(self, state, action):
        """Project latent importance scores back to raw action dimensions."""
        with torch.no_grad():
            mean, log_std = self.encode(state, action)
            std = torch.exp(log_std)
            z = self.reparameterize(mean, std)

        z = z.detach().clone()
        z.requires_grad = True
        recon_action = self.decode(state, z)
        sensitivity_matrix = torch.zeros(self.latent_action_dim, self.action_dim).to(device)

        for j in range(self.action_dim):
            grads = torch.autograd.grad(
                outputs=recon_action[:, j],
                inputs=z,
                grad_outputs=torch.ones_like(recon_action[:, j]),
                retain_graph=True,
                create_graph=False,
            )[0]
            sensitivity_matrix[:, j] = torch.abs(grads).mean(dim=0)

        if isinstance(self.score, np.ndarray):
            self.score = torch.FloatTensor(self.score).to(device)

        raw_scores = torch.matmul(self.score.unsqueeze(0), sensitivity_matrix).squeeze(0)

        return raw_scores, sensitivity_matrix

    def _compute_vae_loss(self, state, action, update=False):
        """Compute the DELBO-guided VAE loss."""
        recon_action, mean, log_std = self(state, action)
        std = torch.exp(log_std)
        loss_recon = F.mse_loss(recon_action, action)
        kl_per_dim = 0.5 * (mean.pow(2) + std.pow(2) - 2 * log_std - 1)

        if update:
            with torch.no_grad():
                latent = self.reparameterize(mean, std)
                delbo_scores, score_details = self._update_delbo_scores(
                    state, action, mean=mean, log_std=log_std, std=std, latent=latent, return_details=True
                )
            print("score_candidate: " + str(score_details["instant_scores"]))
            print("ema_delbo_scores: " + str(delbo_scores))
            print("delbo_scores: " + str(self.score.detach()))
            print("ema_norm_mse: " + str(score_details["norm_mse"]))
            print("ema_norm_kl: " + str(score_details["norm_kl"]))
            print(self._format_score_diagnostics(score_details["diagnostics"]))

        loss_kl = kl_per_dim.sum(dim=1).mean()

        vae_loss = self.beta_rec * loss_recon + self.beta_kl * loss_kl

        return vae_loss, loss_recon, loss_kl


class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        state, action, reward, next_state, done = zip(*random.sample(self.buffer, batch_size))
        return np.array(state), np.array(action), np.array(reward), np.array(next_state), np.array(done)

    def sequential_sample(self, batch_size):
        if batch_size > len(self.buffer):
            batch_size = len(self.buffer)
        samples = list(self.buffer)[-batch_size:]
        state, action, _, _, _ = zip(*samples)
        return np.array(state), np.array(action)

    def __len__(self):
        return len(self.buffer)

    def save_as_nps(self, save_path):
        if len(self.buffer) == 0:
            print("replay buffer is empty, skip saving")
            return
        states, actions, rewards, next_states, dones = zip(*self.buffer)
        states = np.array(states)
        actions = np.array(actions)
        rewards = np.array(rewards)
        next_states = np.array(next_states)
        dones = np.array(dones)

        np.savez(save_path, states=states, actions=actions, rewards=rewards, next_states=next_states, dones=dones)
        print(f"saved {len(self.buffer)} samples to {save_path}")

    def load_from_npz(self, load_path):
        try:
            data = np.load(load_path)
        except FileNotFoundError:
            print(f"file not found: {load_path}")
            return

        states = data["states"]
        actions = data["actions"]
        rewards = data["rewards"]
        next_states = data["next_states"]
        dones = data["dones"]

        if not (len(states) == len(actions) == len(rewards) == len(next_states) == len(dones)):
            print("data field lengths do not match, abort loading")
            return

        self.buffer.clear()
        for s, a, r, ns, d in zip(states, actions, rewards, next_states, dones):
            self.push(s, a, r, ns, d)
        print(f"loaded {len(states)} samples from {load_path}")


class WeightedOnlineScoreBuffer:
    """Replay buffer for online DELBO score updates with episode-quality weights."""
    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, score_weight, episode_return, episode_fail):
        self.buffer.append(
            (
                state,
                action,
                reward,
                next_state,
                done,
                float(score_weight),
                float(episode_return),
                bool(episode_fail),
            )
        )

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, score_weight, episode_return, episode_fail = zip(*batch)
        return (
            np.array(state),
            np.array(action),
            np.array(reward),
            np.array(next_state),
            np.array(done),
            np.array(score_weight, dtype=np.float32),
            np.array(episode_return, dtype=np.float32),
            np.array(episode_fail, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DELBOLARL(object):
    """DELBO-LARL agent with offline latent pretraining and online SAC-style control."""
    def __init__(
        self,
        state_dim,
        action_dim,
        latent_action_dim,
        max_action,
        max_latent_action=2.0,
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-4,
        gamma=0.99,
        tau=0.005,
        buffer_capacity=10000,
        batch_size=256,
    ):
        beta_rec = 1.0
        beta_kl = 0.01
        vae_hidden_dim = 512
        self.vae = DELBO_VAE(
            state_dim, action_dim, latent_action_dim, vae_hidden_dim, max_action, max_latent_action, beta_rec, beta_kl
        ).to(device)

        self.vae_optimizer = torch.optim.Adam(
            list(self.vae.encoder.parameters())
            + list(self.vae.decoder.parameters())
            , lr=vae_lr
        )

        self.actor = Actor(state_dim, latent_action_dim, max_latent_action).to(device)
        self.actor_optimizer = torch.optim.Adam(
            [
                {"params": self.actor.parameters(), "lr": actor_lr},
            ]
        )

        self.critic = Critic(state_dim, action_dim).to(device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.gamma = gamma
        self.tau = tau

        alpha = 0.2
        self.log_alpha = nn.Parameter(torch.tensor(np.log(alpha), dtype=torch.float32, device=device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=1e-4)
        self.target_entropy = -float(latent_action_dim)

        self.rl_replay_buffer = ReplayBuffer(buffer_capacity)
        self.online_score_replay_buffer = WeightedOnlineScoreBuffer(buffer_capacity)
        self.vae_replay_buffer = ReplayBuffer(buffer_capacity)
        self.batch_size = batch_size
        self.online_score_min_batch_size = batch_size
        self.online_score_return_ema = None
        self.online_score_return_ema_beta = 0.9
        self.online_score_weight_floor = 0.1
        self.online_score_fail_factor = 0.2
        self.online_score_temperature = 5.0

        self.pretrain_delbo_scores_history = []
        self.pretrain_raw_scores_history = []
        self.rl_delbo_scores_history = []
        self.rl_raw_scores_history = []
        self.online_score_quality_history = []

        self.total_iterations = 0

    def record_pretrain_importance(self, state, action):
        """Record DELBO latent scores and projected raw-action importance during offline pretraining."""
        raw_scores, _ = self.vae._compute_raw_importance(state, action)
        delbo_scores_np = self.vae.score.detach().cpu().numpy().copy()
        raw_scores_np = raw_scores.detach().cpu().numpy().copy()
        self.pretrain_delbo_scores_history.append(delbo_scores_np)
        self.pretrain_raw_scores_history.append(raw_scores_np)
        print("raw_importance: " + str(raw_scores_np))
        return delbo_scores_np, raw_scores_np

    def select_action(self, state, evaluate=False):
        with torch.no_grad():
            state = torch.FloatTensor(state.reshape(1, -1)).to(device)
            action, _ = self.actor(
                state,
                self.vae.decode_with_score,
                evaluate=evaluate,
                delbo_scores=self.vae.score.detach() if self.vae.score_init else None,
            )

        return action.cpu().data.numpy().flatten()

    def _compute_online_score_weight(self, episode_return, episode_fail):
        baseline = episode_return if self.online_score_return_ema is None else self.online_score_return_ema
        scaled_return_gap = np.clip(
            (episode_return - baseline) / max(self.online_score_temperature, 1e-6),
            -60.0,
            60.0,
        )
        quality = 1.0 / (1.0 + np.exp(-scaled_return_gap))
        fail_factor = self.online_score_fail_factor if episode_fail else 1.0
        score_weight = self.online_score_weight_floor + (1.0 - self.online_score_weight_floor) * quality * fail_factor

        if self.online_score_return_ema is None:
            self.online_score_return_ema = float(episode_return)
        else:
            self.online_score_return_ema = (
                self.online_score_return_ema_beta * self.online_score_return_ema
                + (1.0 - self.online_score_return_ema_beta) * float(episode_return)
            )

        return float(score_weight), float(quality), float(baseline), float(self.online_score_return_ema)

    def store_online_score_episode(self, episode_transitions, episode_return, episode_fail):
        if not episode_transitions:
            return None

        score_weight, quality, baseline, updated_baseline = self._compute_online_score_weight(
            float(episode_return),
            bool(episode_fail),
        )
        for transition in episode_transitions:
            self.online_score_replay_buffer.push(
                *transition,
                score_weight=score_weight,
                episode_return=episode_return,
                episode_fail=episode_fail,
            )

        self.online_score_quality_history.append(
            np.array(
                [
                    float(episode_return),
                    float(episode_fail),
                    score_weight,
                    quality,
                    baseline,
                    updated_baseline,
                ],
                dtype=np.float32,
            )
        )
        print(
            f"online_score_episode_weight: return={episode_return:.2f}, fail={episode_fail}, "
            f"quality={quality:.3f}, weight={score_weight:.3f}, baseline={baseline:.2f}, "
            f"updated_baseline={updated_baseline:.2f}"
        )
        return score_weight

    def update_online_delbo_score(self):
        if len(self.online_score_replay_buffer) < self.online_score_min_batch_size:
            return None

        sample_size = min(self.batch_size, len(self.online_score_replay_buffer))
        states, actions, _, _, _, score_weights, episode_returns, episode_fails = self.online_score_replay_buffer.sample(sample_size)
        s_batch = torch.FloatTensor(states).to(device)
        a_batch = torch.FloatTensor(actions).to(device)
        weight_batch = torch.FloatTensor(score_weights).to(device)

        with torch.no_grad():
            mean, log_std = self.vae.encode(s_batch, a_batch)
            std = torch.exp(log_std)
            latent = self.vae.reparameterize(mean, std)
            updated_score, score_details = self.vae._update_delbo_scores(
                s_batch,
                a_batch,
                mean=mean,
                log_std=log_std,
                std=std,
                latent=latent,
                sample_weights=weight_batch,
                return_details=True,
            )
            print("online_score_candidate: " + str(score_details["instant_scores"]))
            print("online_ema_delbo_scores: " + str(updated_score))
            print("online_delbo_scores: " + str(self.vae.score.detach()))
            print("online_ema_norm_mse: " + str(score_details["norm_mse"]))
            print("online_ema_norm_kl: " + str(score_details["norm_kl"]))
            print(
                "online_score_sample_weights: "
                f"raw_mean={float(np.mean(score_weights)):.4f}, "
                f"raw_min={float(np.min(score_weights)):.4f}, "
                f"raw_max={float(np.max(score_weights)):.4f}, "
                f"return_mean={float(np.mean(episode_returns)):.4f}, "
                f"fail_rate={float(np.mean(episode_fails)):.4f}"
            )
            print(self.vae._format_score_diagnostics(score_details["diagnostics"], prefix="online_score_diag"))

        raw_scores, _ = self.vae._compute_raw_importance(s_batch, a_batch)
        updated_score_np = updated_score.detach().cpu().numpy().copy()
        raw_scores_np = raw_scores.detach().cpu().numpy().copy()
        self.rl_delbo_scores_history.append(updated_score_np)
        self.rl_raw_scores_history.append(raw_scores_np)
        print("online_raw_importance: " + str(raw_scores_np))
        return updated_score

    def compute_target_entropy(self, delbo_scores, batch_size, device):
        if delbo_scores is None:
            return torch.full((batch_size, 1), self.target_entropy, device=device)

        gate = self.vae.get_latent_gate().to(device=device, dtype=torch.float32)
        if gate.dim() == 1:
            gate = gate.unsqueeze(0)
        if gate.size(0) == 1 and batch_size > 1:
            gate = gate.expand(batch_size, -1)
        return -gate.sum(dim=-1, keepdim=True).detach()

    def freeze_vae(self):
        self.vae.encoder.eval()
        self.vae.decoder.eval()
        for param in self.vae.encoder.parameters():
            param.requires_grad = False
        for param in self.vae.decoder.parameters():
            param.requires_grad = False

    def train(self):
        if self.rl_replay_buffer.__len__() < self.batch_size:
            return 0, 0, 0

        state, action, reward, next_state, done = self.rl_replay_buffer.sample(self.batch_size)
        state = torch.FloatTensor(state).to(device)
        next_state = torch.FloatTensor(next_state).to(device)
        action = torch.FloatTensor(action).to(device)
        reward = torch.FloatTensor(reward).to(device).unsqueeze(1)
        done = torch.FloatTensor(done).to(device).unsqueeze(1)
        delbo_scores = self.vae.score.detach() if self.vae.score_init else None
        vae_loss = 0.0

        # Critic Training
        with torch.no_grad():
            next_action, next_log_prob = self.actor(
                next_state, self.vae.decode_with_score, delbo_scores=delbo_scores
            )
            target_Q1, target_Q2 = self.critic_target(next_state, next_action)
            min_target_Q = torch.min(target_Q1, target_Q2)
            target_Q = reward + (1 - done) * self.gamma * (min_target_Q - torch.exp(self.log_alpha) * next_log_prob)

        current_Q1, current_Q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_Q1, target_Q) + F.mse_loss(current_Q2, target_Q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # Actor Training
        sampled_action, log_prob = self.actor(
            state, self.vae.decode_with_score, delbo_scores=delbo_scores
        )
        q1, q2 = self.critic(state, sampled_action)
        q_min = torch.min(q1, q2)
        actor_loss = (torch.exp(self.log_alpha) * log_prob - q_min).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        target_entropy = self.compute_target_entropy(delbo_scores, log_prob.shape[0], state.device)
        alpha_loss = -(self.log_alpha * (log_prob + target_entropy).detach()).mean()

        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        self.total_iterations += 1

        # Update Target Networks
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)

        return critic_loss.item(), actor_loss.item(), vae_loss

    def save(self, filepath):
        # 获取当前脚本所在目录的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 基于当前脚本目录构建 saved_models 的路径
        output_dir = os.path.join(current_dir, "saved_models")
        # 规范化路径（处理多余的 ../ 等）
        output_dir = os.path.normpath(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        model_name = os.path.basename(os.path.normpath(str(filepath)))
        output_path = os.path.join(output_dir, model_name + ".pth")

        torch.save(
            {
                "vae_state_dict": self.vae.state_dict(),
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "critic_target_state_dict": self.critic_target.state_dict(),
                "vae_optimizer_state_dict": self.vae_optimizer.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "alpha_optimizer_state_dict": self.alpha_optimizer.state_dict(),
                "vae_score_init": self.vae.score_init,
                "total_iterations": self.total_iterations,
                "online_score_return_ema": self.online_score_return_ema,
            },
            output_path,
        )
        print(f"model parameters saved to {output_path}")

    def load(self, filepath):
        # 获取当前脚本所在目录的绝对路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        # 基于当前脚本目录构建 saved_models 的路径
        input_dir = os.path.join(current_dir, "saved_models")
        # 规范化路径（处理多余的 ../ 等）
        input_dir = os.path.normpath(input_dir)
        model_name = os.path.basename(os.path.normpath(str(filepath)))
        input_path = os.path.join(input_dir, model_name + ".pth")
        print(f"正在从 {input_path} 加载模型参数...")
        checkpoint = torch.load(input_path, map_location=device)

        self.vae.load_state_dict(checkpoint["vae_state_dict"], strict=False)
        self.actor.load_state_dict(checkpoint["actor_state_dict"])
        self.critic.load_state_dict(checkpoint["critic_state_dict"])
        self.critic_target.load_state_dict(checkpoint["critic_target_state_dict"])
        self.vae_optimizer.load_state_dict(checkpoint["vae_optimizer_state_dict"])
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer_state_dict"])
        if "log_alpha" in checkpoint:
            self.log_alpha.data.copy_(checkpoint["log_alpha"].to(device))
        if "alpha_optimizer_state_dict" in checkpoint:
            self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer_state_dict"])
        self.vae.score_init = checkpoint.get("vae_score_init", False)
        self.total_iterations = checkpoint["total_iterations"]
        self.online_score_return_ema = checkpoint.get("online_score_return_ema", None)


def progress_bar(iteration, total, prefix="", suffix="", decimals=1, length=50, fill="#", print_end="\r"):
    """Render a compact text progress bar."""
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(total)))
    filled_length = int(length * iteration // total)
    bar = fill * filled_length + "-" * (length - filled_length)
    sys.stdout.write(f"\r{prefix} |{bar}| {percent}% {suffix}")
    sys.stdout.flush()
    if iteration == total:
        print()


def set_all_seeds(seed):
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _project_path(*parts):
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts))

def _sac_pretrain_tag(condition, model_index, seed, episodes, stochastic_policy):
    policy_tag = "stochastic" if stochastic_policy else "eval"
    return f"{condition}_SAC-{model_index}_{policy_tag}_seed{seed}_ep{episodes}"

def _random_pretrain_tag(condition, seed, episodes):
    return f"{condition}_random_seed{seed}_ep{episodes}"

def _append_npz_transitions(buffer, load_path, indices=None, label="pretrain"):
    if not os.path.exists(load_path):
        print(f"{label} data not found: {load_path}")
        return 0

    data = np.load(load_path)
    states = data["states"]
    actions = data["actions"]
    rewards = data["rewards"]
    next_states = data["next_states"]
    dones = data["dones"]

    if not (len(states) == len(actions) == len(rewards) == len(next_states) == len(dones)):
        raise ValueError(f"{label} data field lengths do not match: {load_path}")

    if indices is None:
        indices = np.arange(len(states))

    for idx in indices:
        buffer.push(states[idx], actions[idx], rewards[idx], next_states[idx], dones[idx])

    print(f"Loaded {len(indices)} {label} transitions from {load_path}")
    return len(indices)

def train_delbolarl(
    env,
    base_seed,
    i,
    episodes=100,
    max_steps=30,
):
    """Train DELBO-LARL with offline latent pretraining and online RL fine-tuning."""
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    latent_action_dim = int(action_dim / 2)
    max_action = float(env.action_space.high[0])
    max_latent_action = 2.0
    print(f"environment info: state_dim={state_dim}, action_dim={action_dim}, max_action={max_action}")

    agent = DELBOLARL(
        state_dim,
        action_dim,
        latent_action_dim,
        max_action,
        max_latent_action,
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-4,
    )

    data_dir = _project_path("datas")
    os.makedirs(data_dir, exist_ok=True)
    sac_pretrain_model_index=0
    sac_pretrain_seed=base_seed+sac_pretrain_model_index
    sac_seed = base_seed if sac_pretrain_seed is None else sac_pretrain_seed
    sac_pretrain_dir=os.path.join("datas", "sac_pretrain")
    sac_data_dir = sac_pretrain_dir if os.path.isabs(sac_pretrain_dir) else _project_path(sac_pretrain_dir)
    sac_pretrain_episodes=200
    sac_pretrain_stochastic_policy=False
    random_pretrain_episodes=800
    random_pretrain_seed=None
    random_pretrain_dir=os.path.join("datas", "random_pretrain")
    sac_pretrain_fraction=0.5
    random_seed = sac_seed if random_pretrain_seed is None else random_pretrain_seed
    random_data_dir = random_pretrain_dir if os.path.isabs(random_pretrain_dir) else _project_path(random_pretrain_dir)
    
    sac_tag = _sac_pretrain_tag(
        env.condition,
        sac_pretrain_model_index,
        sac_seed,
        sac_pretrain_episodes,
        sac_pretrain_stochastic_policy,
    )
    sac_filename = os.path.join(sac_data_dir, f"laser_pretrain_transitions_{sac_tag}.npz")
    random_tag = _random_pretrain_tag(env.condition, random_seed, random_pretrain_episodes)
    random_filename = os.path.join(random_data_dir, f"laser_pretrain_transitions_{random_tag}.npz")

    agent.vae_replay_buffer.buffer.clear()
    if not os.path.exists(sac_filename):
        raise FileNotFoundError(f"SAC pretrain data not found: {sac_filename}")
    if not os.path.exists(random_filename):
        raise FileNotFoundError(
            f"Random pretrain data not found: {random_filename}. "
            f"Expected the {random_pretrain_episodes}-episode random dataset."
        )

    with np.load(sac_filename) as sac_data:
        sac_count = len(sac_data["states"])
    sac_selected_count = int(sac_count * sac_pretrain_fraction)
    if sac_selected_count <= 0:
        raise ValueError(f"SAC selected transition count must be positive, got {sac_selected_count}")

    with np.load(random_filename) as random_data:
        random_total_count = len(random_data["states"])
    if random_total_count < sac_selected_count:
        raise ValueError(
            f"Random pretrain data has {random_total_count} transitions, "
            f"but {sac_selected_count} are required to match the selected SAC data."
        )

    sac_indices = np.random.choice(sac_count, sac_selected_count, replace=False)
    random_indices = np.random.choice(random_total_count, sac_selected_count, replace=False)
    sac_selected_count = _append_npz_transitions(
        agent.vae_replay_buffer,
        sac_filename,
        indices=sac_indices,
        label=f"SAC pretrain ({sac_pretrain_fraction:.0%})",
    )
    random_count = _append_npz_transitions(
        agent.vae_replay_buffer,
        random_filename,
        indices=random_indices,
        label=f"random pretrain matched to SAC ({random_pretrain_episodes} episodes)",
    )

    print(
        f"Mixed DELBO-LARL pretrain data loaded: random={random_count}, "
        f"sac={sac_selected_count}, "
        f"total={agent.vae_replay_buffer.__len__()}"
    )

    if agent.vae_replay_buffer.__len__() == 0:
        raise RuntimeError("No LASER VAE pretrain transitions were loaded or collected.")

    print("Using mixed random + SAC data for offline DELBO pretraining...")
    all_states, all_actions, _, _, _ = agent.vae_replay_buffer.sample(
        agent.vae_replay_buffer.__len__()
    )
    pretrain_states = torch.FloatTensor(all_states).to(device)
    pretrain_actions = torch.FloatTensor(all_actions).to(device)

    batch_size = 256
    num_pretrain_data = len(all_states)
    num_pretrain_epochs = 10000

    for epoch in range(num_pretrain_epochs):
        idx = np.random.choice(num_pretrain_data, batch_size)
        s_batch = pretrain_states[idx]
        a_batch = pretrain_actions[idx]

        should_update_scores = (epoch % agent.vae.score_freq == 0)
        if should_update_scores:
            vae_loss, _, _ = agent.vae._compute_vae_loss(s_batch, a_batch, True)
        else:
            vae_loss, _, _ = agent.vae._compute_vae_loss(s_batch, a_batch)
        agent.vae_optimizer.zero_grad()
        vae_loss.backward()
        agent.vae_optimizer.step()
        if should_update_scores:
            agent.record_pretrain_importance(s_batch, a_batch)

    print("Offline DELBO pretraining finished.")
    agent.freeze_vae()
    episode_rewards = []
    actions = []
    total_env_steps = 0
    next_online_score_update_step = agent.vae.score_freq
    print("start training with DELBO-aware exploration...")

    for episode in range(episodes):
        state = env.reset()
        episode_reward = 0.0
        episode_critic_loss = 0
        episode_actor_loss = 0
        episode_score_transitions = []

        for step in range(max_steps):
            action = agent.select_action(state)
            actions.append(action)

            next_state, reward, done, info = env.step(action)

            agent.rl_replay_buffer.push(state, action, reward, next_state, done)
            episode_score_transitions.append((state, action, reward, next_state, done))
            total_env_steps += 1

            critic_loss, actor_loss, _ = agent.train()
            episode_critic_loss += critic_loss
            episode_actor_loss += actor_loss

            state = next_state
            episode_reward += reward

            if done:
                break

        episode_rewards.append(episode_reward)
        episode_fail = bool(info.get("fail", False))
        agent.store_online_score_episode(episode_score_transitions, episode_reward, episode_fail)
        while total_env_steps >= next_online_score_update_step:
            agent.update_online_delbo_score()
            next_online_score_update_step += agent.vae.score_freq

        progress_bar(episode, episodes, prefix="Training", suffix=f"Complete", length=50)
        print(
            f" Episode {episode+1}: Steps = {step+1}, Reward = {episode_reward:.2f}, Critic Loss = {episode_critic_loss/(step+1):.4f}, Actor Loss = {episode_actor_loss/(step+1):.4f}, Fail? = {episode_fail}"
        )

    export_to_excel(
        np.array([episode_rewards]),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_train_episode_rewards-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    actions = np.vstack(actions)
    export_to_excel(
        actions,
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_train_actions-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    export_to_excel(
        np.array(agent.pretrain_delbo_scores_history),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_pretrain_delbo_scores_history-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    export_to_excel(
        np.array(agent.pretrain_raw_scores_history),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_pretrain_raw_scores_history-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    export_to_excel(
        np.array(agent.rl_delbo_scores_history),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_rl_delbo_scores_history-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    export_to_excel(
        np.array(agent.rl_raw_scores_history),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_rl_raw_scores_history-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    export_to_excel(
        np.array(agent.online_score_quality_history),
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL_online_score_quality_history-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
        + ".csv",
    )
    agent.save(
        "Water_"
        + str(env.condition)
        + "_DELBO-LARL-"
        + str(int(env.reward_lambda * 10))
        + "-"
        + str(10 - int(env.reward_lambda * 10))
        + "-"
        + str(i)
    )
    env.close()
    print("training finished!")

if __name__ == "__main__":
    for condition in ["C1", "C2", "C3", "C4", "C5", "C6"]:
        for i in range(0, 5):
            base_seed = 7
            set_all_seeds(base_seed + i)

            env = CanalEnv(condition)
            env.seed(base_seed + i)
            print("Seed: " + str(base_seed + i))

            train_delbolarl(env, base_seed, i, episodes=200, max_steps=30)

