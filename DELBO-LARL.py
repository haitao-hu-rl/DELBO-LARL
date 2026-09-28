import argparse
import copy
import math
import os
import random
import warnings
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from CanalEnv import CanalEnv
from exportToExcel import export_to_excel
from benchmark_observation_normalization import make_normalized_env


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALGORITHM_NAME = "DELBO-LARL"
DEFAULT_QUALITY_SAMPLING_FRACTION = 0.7
BENCHMARK_CONFIGS = {
    "Ant-v5": {
        "total_steps": 1000000,
        "max_steps": 1000,
        "buffer_capacity": 300000,
        "batch_size": 256,
        "learning_starts": 10000,
        "pretrain_data_size": 100000,
        "pretrain_epochs": 20000,
        "validation_interval": 200,
    },
    "HalfCheetah-v5": {
        "total_steps": 1000000,
        "max_steps": 1000,
        "buffer_capacity": 300000,
        "batch_size": 256,
        "learning_starts": 10000,
        "pretrain_data_size": 100000,
        "pretrain_epochs": 20000,
        "validation_interval": 200,
    },
    "Humanoid-v5": {
        "total_steps": 2000000,
        "max_steps": 1000,
        "buffer_capacity": 300000,
        "batch_size": 256,
        "learning_starts": 10000,
        "pretrain_data_size": 200000,
        "pretrain_epochs": 40000,
        "validation_interval": 400,
    },
}

def step_failed(info):
    return bool(
        info.get("fail", False)
        or info.get("current_fail", False)
        or info.get("engineering_fail", False)
        or info.get("hard_simulation_fail", False)
    )

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def _project_path(*parts: str) -> str:
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *parts))

def reset_env(env, seed=None):
    result = env.reset(seed=seed) if seed is not None else env.reset()
    return result[0] if isinstance(result, tuple) else result

def step_env(env, action):
    result = env.step(action)
    if len(result) == 5:
        next_state, reward, terminated, truncated, info = result
        return next_state, reward, bool(terminated), bool(truncated), info
    next_state, reward, done, info = result
    return next_state, reward, bool(done), False, info

def make_benchmark_env(env_id, seed):
    import gymnasium as gym

    env = gym.make(env_id)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env

def _build_experiment_name(
    use_delbo: bool,
    use_quality_sampling: bool,
    use_soft_mask: bool,
    use_kl_weighting: bool,
    latent_action_dim: Optional[int] = None,
) -> str:
    dim_suffix = f"Z{int(latent_action_dim)}" if latent_action_dim is not None else None
    if not use_delbo:
        suffixes = ["NoDELBO"]
        if dim_suffix:
            suffixes.append(dim_suffix)
        return f"{ALGORITHM_NAME}-{'-'.join(suffixes)}"

    suffixes = []
    if not use_quality_sampling:
        suffixes.append("NoQW")
    if not use_soft_mask:
        suffixes.append("NoSoftMask")
    if not use_kl_weighting:
        suffixes.append("NoKLWeight")
    if dim_suffix:
        suffixes.append(dim_suffix)

    return ALGORITHM_NAME if not suffixes else f"{ALGORITHM_NAME}-{'-'.join(suffixes)}"

def _load_pretrain_dataset(
    load_path: str,
    expected_condition: str,
    expected_state_dim: int,
    expected_action_dim: int,
) -> Dict[str, np.ndarray]:
    """Load mixed transition data for DELBO pretraining."""
    if not os.path.exists(load_path):
        raise FileNotFoundError(
            f"DELBO-LARL mixed pretrain data not found: {load_path}. "
            "Run pretrain_data_collection.py for this condition first."
        )

    required_fields = ("states", "actions", "next_states", "split_ids")
    with np.load(load_path, allow_pickle=False) as data:
        missing = [field for field in required_fields if field not in data.files]
        if missing:
            raise ValueError(f"Missing fields {missing} in DELBO-LARL pretrain data: {load_path}")

        states = np.asarray(data["states"], dtype=np.float32)
        actions = np.asarray(data["actions"], dtype=np.float32)
        next_states = np.asarray(data["next_states"], dtype=np.float32)
        split_ids = np.asarray(data["split_ids"], dtype=np.int8).reshape(-1)
        condition = str(data["condition"].item()) if "condition" in data.files else None
        source_ids = (
            np.asarray(data["source_ids"], dtype=np.int8).reshape(-1)
            if "source_ids" in data.files
            else None
        )
        source_names = (
            [str(name) for name in np.asarray(data["source_names"]).tolist()]
            if "source_names" in data.files
            else None
        )
        observations_normalized = bool(
            data["observations_normalized"].item()
        ) if "observations_normalized" in data.files else False
        observation_normalization = None
        fixed_normalization_fields = ("observation_low", "observation_high")
        legacy_normalization_fields = (
            "observation_mean",
            "observation_var",
            "observation_count",
            "observation_epsilon",
        )
        if all(field in data.files for field in fixed_normalization_fields):
            observation_normalization = {
                "low": np.asarray(data["observation_low"], dtype=np.float32),
                "high": np.asarray(data["observation_high"], dtype=np.float32),
                "clip_low": float(data["observation_clip_low"].item())
                if "observation_clip_low" in data.files
                else -1.0,
                "clip_high": float(data["observation_clip_high"].item())
                if "observation_clip_high" in data.files
                else 1.0,
            }
        elif all(field in data.files for field in legacy_normalization_fields):
            observation_normalization = {
                "mean": np.asarray(data["observation_mean"], dtype=np.float32),
                "var": np.asarray(data["observation_var"], dtype=np.float32),
                "count": float(data["observation_count"].item()),
                "epsilon": float(data["observation_epsilon"].item()),
            }

    count = len(states)
    if not (len(actions) == len(next_states) == len(split_ids) == count):
        raise ValueError(f"Inconsistent DELBO-LARL pretrain field lengths in {load_path}")
    if states.ndim != 2 or states.shape[1] != expected_state_dim:
        raise ValueError(
            f"DELBO-LARL states must have shape [N, {expected_state_dim}], got {states.shape}"
        )
    if next_states.shape != states.shape:
        raise ValueError(
            f"DELBO-LARL next_states must have shape {states.shape}, got {next_states.shape}"
        )
    if actions.ndim != 2 or actions.shape != (count, expected_action_dim):
        raise ValueError(
            f"DELBO-LARL actions must have shape [{count}, {expected_action_dim}], got {actions.shape}"
        )
    if condition is not None and condition != expected_condition:
        raise ValueError(
            f"DELBO-LARL pretrain condition mismatch: expected {expected_condition}, got {condition}"
        )
    if not np.isin(split_ids, (0, 1)).all():
        raise ValueError("DELBO-LARL split_ids may contain only 0 (train) and 1 (validation).")
    if not (
        np.isfinite(states).all()
        and np.isfinite(actions).all()
        and np.isfinite(next_states).all()
    ):
        raise ValueError(f"DELBO-LARL pretrain data contains NaN or Inf: {load_path}")
    if observations_normalized and observation_normalization is None:
        raise ValueError(
            f"Normalized DELBO-LARL dataset is missing normalization metadata: {load_path}"
        )

    train_mask = split_ids == 0
    validation_mask = split_ids == 1
    if not train_mask.any():
        raise ValueError("DELBO-LARL pretrain dataset has no split_ids == 0 training samples.")
    if not validation_mask.any():
        raise ValueError("DELBO-LARL pretrain dataset has no split_ids == 1 validation samples.")

    if source_ids is not None and source_names is not None and len(source_ids) == count:
        source_summary = ", ".join(
            f"{name}={int(np.sum(source_ids == source_id))}"
            for source_id, name in enumerate(source_names)
        )
        print(f"DELBO-LARL mixed source counts: {source_summary}")
    print(
        f"Loaded DELBO-LARL mixed pretrain data: path={load_path}, total={count}, "
        f"train={int(train_mask.sum())}, validation={int(validation_mask.sum())}"
    )
    return {
        "train_states": states[train_mask],
        "train_actions": actions[train_mask],
        "train_next_states": next_states[train_mask],
        "validation_states": states[validation_mask],
        "validation_actions": actions[validation_mask],
        "validation_next_states": next_states[validation_mask],
        "observation_normalization": observation_normalization,
    }

def progress_bar(iteration, total, prefix="", suffix="", decimals=1, length=50, fill="#", print_end="\r"):
    percent = ("{0:." + str(decimals) + "f}").format(100 * (iteration / float(max(total, 1))))
    filled_length = int(length * iteration // max(total, 1))
    bar = fill * filled_length + "-" * (length - filled_length)
    print(f"\r{prefix} |{bar}| {percent}% {suffix}", end=print_end)
    if iteration == total:
        print()

class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        normalized_state,
        action,
        reward,
        next_normalized_state,
        done,
    ):
        self.buffer.append(
            (
                np.asarray(normalized_state, dtype=np.float32),
                np.asarray(action, dtype=np.float32),
                float(reward),
                np.asarray(next_normalized_state, dtype=np.float32),
                bool(done),
            )
        )

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        (
            normalized_state,
            action,
            reward,
            next_normalized_state,
            done,
        ) = zip(*batch)
        return (
            np.array(normalized_state, dtype=np.float32),
            np.array(action, dtype=np.float32),
            np.array(reward, dtype=np.float32),
            np.array(next_normalized_state, dtype=np.float32),
            np.array(done, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

class WeightedOnlineScoreBuffer:
    """Replay buffer used only for online DELBO score updates."""

    def __init__(
        self,
        capacity: int,
        weighted_sampling: bool = False,
        weighted_sample_fraction: float = 1.0,
    ):
        self.buffer = deque(maxlen=capacity)
        self.weighted_sampling = bool(weighted_sampling)
        self.weighted_sample_fraction = float(np.clip(weighted_sample_fraction, 0.0, 1.0))

    def push(
        self,
        normalized_state,
        action,
        reward,
        next_normalized_state,
        done,
        score_weight: float,
        episode_return: float,
        episode_fail: bool,
    ) -> None:
        self.buffer.append(
            (
                normalized_state,
                action,
                reward,
                next_normalized_state,
                done,
                float(score_weight),
                float(episode_return),
                bool(episode_fail),
            )
        )

    def sample(self, batch_size: int):
        if self.weighted_sampling and self.weighted_sample_fraction >= 1.0:
            # Draw transitions with probability proportional to their QW score_weight,
            # so online score updates are dominated by high-quality episodes' data.
            weights = [t[5] for t in self.buffer]  # score_weight is index 5
            batch = random.choices(self.buffer, weights=weights, k=batch_size)
        elif self.weighted_sampling and self.weighted_sample_fraction > 0.0:
            weights = [t[5] for t in self.buffer]  # score_weight is index 5
            weighted_count = int(round(batch_size * self.weighted_sample_fraction))
            uniform_count = int(batch_size) - weighted_count
            batch = []
            if weighted_count:
                batch.extend(random.choices(self.buffer, weights=weights, k=weighted_count))
            if uniform_count:
                batch.extend(random.choices(list(self.buffer), k=uniform_count))
            random.shuffle(batch)
        else:
            batch = random.sample(self.buffer, batch_size)
        (
            normalized_state,
            action,
            reward,
            next_normalized_state,
            done,
            score_weight,
            episode_return,
            episode_fail,
        ) = zip(*batch)
        return (
            np.array(normalized_state, dtype=np.float32),
            np.array(action, dtype=np.float32),
            np.array(reward, dtype=np.float32),
            np.array(next_normalized_state, dtype=np.float32),
            np.array(done, dtype=np.float32),
            np.array(score_weight, dtype=np.float32),
            np.array(episode_return, dtype=np.float32),
            np.array(episode_fail, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)

class Actor(nn.Module):
    def __init__(
        self,
        control_state_dim: int,
        latent_action_dim: int,
        max_latent_action: float = 2.0,
        log_std_min: float = -20.0,
        log_std_max: float = 2.0,
    ):
        super().__init__()
        self.l1 = nn.Linear(control_state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.mean = nn.Linear(256, latent_action_dim)
        self.log_std = nn.Linear(256, latent_action_dim)
        self.max_latent_action = max_latent_action
        self.log_std_min = float(log_std_min)
        self.log_std_max = float(log_std_max)
        if self.log_std_min > self.log_std_max:
            raise ValueError(
                f"Actor log_std_min must be <= log_std_max, got "
                f"{self.log_std_min} > {self.log_std_max}"
            )

    def forward(
        self,
        control_state: torch.Tensor,
        evaluate: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = control_state
        x = F.relu(self.l1(x))
        x = F.relu(self.l2(x))
        mean = self.mean(x)
        log_std = torch.clamp(
            self.log_std(x),
            self.log_std_min,
            self.log_std_max,
        )
        std = log_std.exp()

        if evaluate:
            latent_action = self.max_latent_action * torch.tanh(mean)
            log_prob = torch.zeros((control_state.shape[0], 1), device=control_state.device)
        else:
            normal = torch.distributions.Normal(mean, std)
            u = normal.rsample()

            latent_action_raw = torch.tanh(u)
            latent_action = self.max_latent_action * latent_action_raw

            log_prob = normal.log_prob(u)
            log_prob -= torch.log(1 - latent_action_raw.pow(2) + 1e-6)

            action_scale = torch.as_tensor(self.max_latent_action, device=control_state.device, dtype=control_state.dtype)
            log_prob -= torch.log(action_scale)
            log_prob = log_prob.sum(dim=-1, keepdim=True)

        return latent_action, log_prob

class Critic(nn.Module):
    def __init__(self, control_state_dim: int, action_dim: int):
        super().__init__()
        input_dim = control_state_dim + action_dim
        self.q1_l1 = nn.Linear(input_dim, 256)
        self.q1_l2 = nn.Linear(256, 256)
        self.q1_l3 = nn.Linear(256, 1)

        self.q2_l1 = nn.Linear(input_dim, 256)
        self.q2_l2 = nn.Linear(256, 256)
        self.q2_l3 = nn.Linear(256, 1)

    def forward(self, control_state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([control_state, action], dim=-1)

        q1 = F.relu(self.q1_l1(x))
        q1 = F.relu(self.q1_l2(q1))
        q1 = self.q1_l3(q1)

        q2 = F.relu(self.q2_l1(x))
        q2 = F.relu(self.q2_l2(q2))
        q2 = self.q2_l3(q2)
        return q1, q2

class ActionEncoder(nn.Module):
    def __init__(self, condition_dim: int, action_dim: int, action_latent_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim + action_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
        )
        self.mean = nn.Linear(512, action_latent_dim)
        self.log_std = nn.Linear(512, action_latent_dim)

    def forward(self, condition_state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.net(torch.cat([condition_state, action], dim=-1))
        mean = self.mean(x)
        log_std = torch.clamp(self.log_std(x), -20, 2)
        return mean, log_std

class ActionDecoder(nn.Module):
    def __init__(
        self,
        condition_dim: int,
        action_latent_dim: int,
        action_dim: int,
        max_action: float = 1.0,
    ):
        super().__init__()
        input_dim = condition_dim + action_latent_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, action_dim),
        )
        self.max_action = float(max_action)

    def forward(
        self,
        condition_state: torch.Tensor,
        action_latent: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([condition_state, action_latent], dim=-1)
        return self.max_action * torch.tanh(self.net(x))

class ActionAutoEncoder(nn.Module):
    def __init__(
        self,
        condition_dim: int,
        action_latent_dim: int,
        action_dim: int,
        max_latent_action: float = 2.0,
        max_action: float = 1.0,
        use_soft_mask: bool = True,
        soft_mask_min_gate: float = 0.3,
        delbo_action_score_weight: float = 0.5,
        delbo_kl_score_weight: float = 0.5,
        kl_prior_min_weight: float = 0.25,
        score_contrast: float = 2.0,
        online_score_lambda: float = 0.9,
    ):
        super().__init__()
        self.max_latent_action = float(max_latent_action)
        self.condition_dim = int(condition_dim)
        self.action_dim = int(action_dim)
        self.action_latent_dim = int(action_latent_dim)
        self.use_soft_mask = bool(use_soft_mask)
        self.soft_mask_min_gate = float(soft_mask_min_gate)
        self.score_lambda = 0.9
        self.raw_score_lambda = 0.9
        self.score_freq = 30
        self.action_encoder = ActionEncoder(condition_dim, action_dim, action_latent_dim)
        self.action_decoder = ActionDecoder(
            condition_dim,
            action_latent_dim,
            action_dim,
            max_action=max_action,
        )
        self.register_buffer("score", torch.zeros(self.action_latent_dim, dtype=torch.float32))
        self.register_buffer("mse_score_ema", torch.zeros(self.action_latent_dim, dtype=torch.float32))
        self.register_buffer("kl_score_ema", torch.zeros(self.action_latent_dim, dtype=torch.float32))
        self.score_init = False
        self.raw_score_init = False
        self.delbo_action_score_weight = float(delbo_action_score_weight)
        self.delbo_kl_score_weight = float(delbo_kl_score_weight)
        self.kl_prior_min_weight = float(kl_prior_min_weight)
        self.score_contrast = float(score_contrast)
        self.online_score_lambda = float(online_score_lambda)

    @staticmethod
    def _minmax_normalize(scores: torch.Tensor) -> torch.Tensor:
        score_max = scores.max().detach()
        score_min = scores.min().detach()
        return (scores - score_min) / (score_max - score_min + 1e-8)

    def _update_raw_score_ema(
        self,
        mse_scores: torch.Tensor,
        kl_scores: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mse_scores = mse_scores.detach()
        kl_scores = kl_scores.detach()
        if self.raw_score_init:
            self.mse_score_ema.mul_(self.raw_score_lambda).add_(
                mse_scores,
                alpha=1.0 - self.raw_score_lambda,
            )
            self.kl_score_ema.mul_(self.raw_score_lambda).add_(
                kl_scores,
                alpha=1.0 - self.raw_score_lambda,
            )
        else:
            self.mse_score_ema.copy_(mse_scores)
            self.kl_score_ema.copy_(kl_scores)
            self.raw_score_init = True
        return self.mse_score_ema, self.kl_score_ema

    def reparameterize(
        self,
        mean: torch.Tensor,
        log_std: torch.Tensor,
    ) -> torch.Tensor:
        std = log_std.exp()
        eps = torch.randn_like(std)
        return self.max_latent_action * torch.tanh(mean + eps * std)

    def encode_action(self, condition_state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.action_encoder(condition_state, action)

    def decode_action(
        self,
        condition_state: torch.Tensor,
        action_latent: torch.Tensor,
    ) -> torch.Tensor:
        return self.action_decoder(condition_state, action_latent)

    def get_latent_gate(self, min_gate: float = 0.3) -> torch.Tensor:
        if not self.score_init:
            return torch.ones_like(self.score)
        score = torch.clamp(self.score.detach(), min=0.0, max=1.0)
        return float(min_gate) + (1.0 - float(min_gate)) * score

    def get_kl_prior_weights(self) -> torch.Tensor:
        if not self.score_init:
            return torch.ones_like(self.score)
        score = torch.clamp(self.score.detach(), min=0.0, max=1.0)
        return float(self.kl_prior_min_weight) + (
            1.0 - float(self.kl_prior_min_weight)
        ) * (1.0 - score)

    def decode_action_with_score(
        self,
        condition_state: torch.Tensor,
        action_latent: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_soft_mask and self.score_init:
            latent_gate = self.get_latent_gate(self.soft_mask_min_gate).to(
                device=action_latent.device,
                dtype=action_latent.dtype,
            )
            action_latent = action_latent * latent_gate.unsqueeze(0)
        return self.decode_action(condition_state, action_latent)

    def update_delbo_scores(
        self,
        condition_state: torch.Tensor,
        action: torch.Tensor,
        mean: Optional[torch.Tensor] = None,
        log_std: Optional[torch.Tensor] = None,
        latent: Optional[torch.Tensor] = None,
        online: bool = False,
    ) -> torch.Tensor:
        if mean is None or log_std is None:
            mean, log_std = self.encode_action(condition_state, action)
        std = log_std.exp()
        if latent is None:
            latent = self.reparameterize(mean, log_std)

        kl_per_dim = 0.5 * (mean.pow(2) + std.pow(2) - 2.0 * log_std - 1.0)
        kl_scores = kl_per_dim.mean(dim=0)

        recon_action_full = self.decode_action(condition_state, latent)
        mse_full = F.mse_loss(recon_action_full, action)

        mse_scores = torch.zeros(self.action_latent_dim, device=condition_state.device)
        for latent_idx in range(self.action_latent_dim):
            latent_masked = latent.clone()
            latent_masked[:, latent_idx] = 0.0
            recon_action_masked = self.decode_action(condition_state, latent_masked)
            mse_masked = F.mse_loss(recon_action_masked, action)
            mse_scores[latent_idx] = torch.relu(mse_masked - mse_full)

        ema_mse_scores, ema_kl_scores = self._update_raw_score_ema(
            mse_scores,
            kl_scores,
        )
        norm_mse = self._minmax_normalize(ema_mse_scores)
        norm_kl = self._minmax_normalize(ema_kl_scores)

        instant_scores = (
            self.delbo_action_score_weight * norm_mse
            + self.delbo_kl_score_weight * norm_kl
        )

        score_center = instant_scores.mean()
        instant_scores = torch.clamp(
            score_center + self.score_contrast * (instant_scores - score_center),
            min=0.0,
            max=1.0,
        )

        lambda_ = self.online_score_lambda if online else self.score_lambda
        if self.score_init:
            updated_score = lambda_ * self.score + (1.0 - lambda_) * instant_scores
            self.score.copy_(updated_score.detach())
        else:
            self.score.copy_(instant_scores.detach())
            self.score_init = True

        return self.score

    def compute_raw_importance(
        self,
        condition_state: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            mean, log_std = self.encode_action(condition_state, action)
            latent = self.reparameterize(mean, log_std)

        latent = latent.detach().clone()
        latent.requires_grad_(True)
        recon_action = self.decode_action(condition_state, latent)
        sensitivity_matrix = torch.zeros(
            self.action_latent_dim,
            self.action_dim,
            device=condition_state.device,
        )
        for action_idx in range(self.action_dim):
            grads = torch.autograd.grad(
                outputs=recon_action[:, action_idx],
                inputs=latent,
                grad_outputs=torch.ones_like(recon_action[:, action_idx]),
                retain_graph=True,
                create_graph=False,
            )[0]
            sensitivity_matrix[:, action_idx] = grads.abs().mean(dim=0)

        raw_scores = torch.matmul(self.score.unsqueeze(0), sensitivity_matrix).squeeze(0)
        return raw_scores, sensitivity_matrix

class DELBOLARL:
    def __init__(
        self,
        env: CanalEnv,
        latent_action_dim: int,
        actor_lr: float = 1e-4,
        critic_lr: float = 1e-3,
        pi_lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        buffer_capacity: int = 50000,
        batch_size: int = 256,
        learning_starts: int = 3000,
        max_latent_action: float = 2.0,
        raw_action_recon_weight: float = 1.0,
        policy_update_interval: int = 1,
        alpha_min: float = 0.0,
        actor_log_std_min: float = -20.0,
        actor_log_std_max: float = 2.0,
        use_delbo: bool = True,
        use_quality_sampling: bool = True,
        quality_sampling_fraction: float = DEFAULT_QUALITY_SAMPLING_FRACTION,
        use_soft_mask: bool = True,
        use_kl_weighting: bool = True,
        soft_mask_min_gate: float = 0.3,
        delbo_action_score_weight: float = 0.5,
        delbo_kl_score_weight: float = 0.5,
        kl_prior_min_weight: float = 0.25,
        qw_temperature: float = 0.35,
        score_contrast: float = 2.0,
        online_score_lambda: float = 0.9,
        online_score_weight_floor: float = 0.1,
        online_score_fail_factor: float = 0.2,
    ):
        self.env = env
        self.action_dim = env.action_space.shape[0]
        self.max_action = float(env.action_space.high[0])
        self.latent_action_dim = int(latent_action_dim)
        self.batch_size = int(batch_size)
        self.learning_starts = max(int(learning_starts), self.batch_size)
        self.gamma = float(gamma)
        self.tau = float(tau)
        self.max_latent_action = float(max_latent_action)
        self.raw_action_recon_weight = float(raw_action_recon_weight)
        self.policy_update_interval = max(1, int(policy_update_interval))
        self.alpha_min = max(float(alpha_min), 0.0)
        self.actor_log_std_min = float(actor_log_std_min)
        self.actor_log_std_max = float(actor_log_std_max)
        if self.actor_log_std_min > self.actor_log_std_max:
            raise ValueError(
                f"actor_log_std_min must be <= actor_log_std_max, got "
                f"{self.actor_log_std_min} > {self.actor_log_std_max}"
            )
        self.use_delbo = bool(use_delbo)
        self.use_quality_sampling = self.use_delbo and bool(use_quality_sampling)
        self.quality_sampling_fraction = float(np.clip(quality_sampling_fraction, 0.0, 1.0))
        self.use_soft_mask = self.use_delbo and bool(use_soft_mask)
        self.use_kl_weighting = self.use_delbo and bool(use_kl_weighting)
        self.soft_mask_min_gate = float(soft_mask_min_gate)
        self.qw_temperature = float(qw_temperature)
        self.online_score_weight_floor = float(online_score_weight_floor)
        self.online_score_fail_factor = float(online_score_fail_factor)
        self.online_score_return_ema: Optional[float] = None
        self.online_score_return_var: Optional[float] = None
        self.online_score_return_ema_beta = 0.9
        self.online_score_return_var_beta = 0.9
        self.current_episode = 0
        self.observation_normalization = None

        self.normalized_state_dim = env.observation_space.shape[0]
        self.control_state_dim = self.normalized_state_dim
        self.allow_legacy_state_padding = hasattr(env, "condition")
        self.action_autoencoder = ActionAutoEncoder(
            condition_dim=self.control_state_dim,
            action_latent_dim=self.latent_action_dim,
            action_dim=self.action_dim,
            max_latent_action=self.max_latent_action,
            max_action=self.max_action,
            use_soft_mask=self.use_soft_mask,
            soft_mask_min_gate=self.soft_mask_min_gate,
            delbo_action_score_weight=delbo_action_score_weight,
            delbo_kl_score_weight=delbo_kl_score_weight,
            kl_prior_min_weight=kl_prior_min_weight,
            score_contrast=score_contrast,
            online_score_lambda=online_score_lambda,
        ).to(device)
        self.action_autoencoder_optimizer = torch.optim.Adam(
            self.action_autoencoder.parameters(),
            lr=pi_lr,
        )

        self.actor = Actor(
            self.control_state_dim,
            self.latent_action_dim,
            max_latent_action=self.max_latent_action,
            log_std_min=self.actor_log_std_min,
            log_std_max=self.actor_log_std_max,
        ).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.raw_critic = Critic(self.control_state_dim, self.action_dim).to(device)
        self.raw_critic_target = copy.deepcopy(self.raw_critic)
        self.critic_optimizer = torch.optim.Adam(self.raw_critic.parameters(), lr=critic_lr)

        alpha = 0.2
        self.log_alpha = nn.Parameter(torch.tensor(np.log(alpha), dtype=torch.float32, device=device))
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=1e-4)
        self.target_entropy = -float(self.latent_action_dim)
        self.total_critic_updates = 0

        self.replay_buffer = ReplayBuffer(buffer_capacity)
        self.online_score_replay_buffer = WeightedOnlineScoreBuffer(
            buffer_capacity,
            weighted_sampling=self.use_quality_sampling,
            weighted_sample_fraction=self.quality_sampling_fraction,
        )
        self.online_score_min_batch_size = self.learning_starts
        self.pretrain_delbo_scores_history: List[np.ndarray] = []
        self.pretrain_raw_scores_history: List[np.ndarray] = []
        self.rl_delbo_scores_history: List[np.ndarray] = []
        self.rl_raw_scores_history: List[np.ndarray] = []

    def _adapt_transition_state_array(self, values: np.ndarray, name: str) -> np.ndarray:
        expected = int(self.normalized_state_dim)
        if values.ndim != 2:
            raise ValueError(f"{name} must be a 2D array, got shape {values.shape}")
        if values.shape[1] == expected:
            return values
        legacy_dim = expected - 9
        if self.allow_legacy_state_padding and values.shape[1] == legacy_dim:
            warnings.warn(
                f"{name} uses legacy {legacy_dim}-feature observations; "
                f"zero-padding to CanalEnv5 dimension {expected}.",
                RuntimeWarning,
            )
            padded = np.zeros((values.shape[0], expected), dtype=np.float32)
            padded[:, :legacy_dim] = values
            return padded
        raise ValueError(
            f"Invalid {name} feature dimension: expected {expected}, "
            f"got {values.shape[1]}"
        )

    def _current_alpha_tensor(self, detach: bool = False) -> torch.Tensor:
        alpha = torch.exp(self.log_alpha)
        if detach:
            alpha = alpha.detach()
        if self.alpha_min > 0.0:
            alpha = torch.clamp(alpha, min=self.alpha_min)
        return alpha

    def _compute_action_autoencoder_losses(
        self,
        decoded_action: torch.Tensor,
        target_action: torch.Tensor,
        action_mean: torch.Tensor,
        action_log_std: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        raw_action_recon_loss = F.mse_loss(decoded_action, target_action)
        kl_per_dim = 0.5 * (
            action_mean.pow(2)
            + torch.exp(2.0 * action_log_std)
            - 1.0
            - 2.0 * action_log_std
        )
        if self.use_delbo and self.use_kl_weighting:
            kl_weights = self.action_autoencoder.get_kl_prior_weights().to(
                device=action_mean.device,
                dtype=action_mean.dtype,
            )
        else:
            kl_weights = torch.ones(
                self.latent_action_dim,
                device=action_mean.device,
                dtype=action_mean.dtype,
            )
        kl_action = (kl_per_dim * kl_weights.unsqueeze(0)).mean()
        return {
            "action": self.raw_action_recon_weight * raw_action_recon_loss,
            "raw_action_recon": raw_action_recon_loss,
            "kl_action": kl_action,
            "kl_prior_weight_mean": kl_weights.mean(),
        }

    def pretrain(
        self,
        pretrain_epochs: int = 10000,
        batch_size: int = 256,
        current_actions: Optional[np.ndarray] = None,
        normalized_states: Optional[np.ndarray] = None,
        validation_actions: Optional[np.ndarray] = None,
        validation_states: Optional[np.ndarray] = None,
        validation_interval: int = 100,
        collected_interactions: Optional[int] = None,
    ) -> None:
        if current_actions is None or normalized_states is None:
            raise ValueError("DELBO-LARL pretraining requires actions and states.")

        current_actions = np.asarray(current_actions, dtype=np.float32)
        normalized_states = self._adapt_transition_state_array(
            np.asarray(normalized_states, dtype=np.float32),
            "normalized_states",
        )
        if current_actions.ndim != 2 or current_actions.shape[1] != self.action_dim:
            raise ValueError("Invalid in-memory DELBO-LARL action dataset shape.")
        if normalized_states.shape[0] != current_actions.shape[0]:
            raise ValueError("DELBO-LARL states/actions have inconsistent lengths.")

        if validation_actions is None or validation_states is None:
            raise ValueError("DELBO-LARL pretraining requires validation actions and states.")
        validation_actions = np.asarray(validation_actions, dtype=np.float32)
        validation_states = self._adapt_transition_state_array(
            np.asarray(validation_states, dtype=np.float32),
            "validation_states",
        )
        if validation_actions.ndim != 2 or validation_actions.shape[1] != self.action_dim:
            raise ValueError("Invalid DELBO-LARL validation action dataset shape.")
        if validation_states.shape[0] != validation_actions.shape[0]:
            raise ValueError("DELBO-LARL validation states/actions have inconsistent lengths.")
        if len(validation_actions) == 0:
            raise ValueError("DELBO-LARL validation dataset must not be empty.")

        if collected_interactions is None:
            collected_interactions = len(current_actions)
        print(
            f"DELBO pretrain data: interactions={collected_interactions}, "
            f"train_samples={len(current_actions)}, validation_samples={len(validation_actions)}, "
            f"condition_dim={self.control_state_dim}, latent_action_dim={self.latent_action_dim}"
        )

        current_actions_t = torch.tensor(current_actions, dtype=torch.float32, device=device)
        normalized_states_t = torch.tensor(normalized_states, dtype=torch.float32, device=device)
        validation_actions_t = torch.tensor(validation_actions, dtype=torch.float32, device=device)
        validation_states_t = torch.tensor(validation_states, dtype=torch.float32, device=device)

        for epoch in range(int(pretrain_epochs)):
            idx = np.random.choice(len(current_actions), size=min(batch_size, len(current_actions)), replace=False)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=device)
            action_batch = current_actions_t[idx_t]
            state_batch = normalized_states_t[idx_t]

            control_state = self._build_control_state(state_batch)
            action_mean, action_log_std = self.action_autoencoder.encode_action(control_state, action_batch)
            action_latent = self.action_autoencoder.reparameterize(action_mean, action_log_std)
            decoded_action = self.action_autoencoder.decode_action(control_state, action_latent)
            losses = self._compute_action_autoencoder_losses(
                decoded_action,
                action_batch,
                action_mean,
                action_log_std,
            )
            total_loss = losses["action"] + 0.01 * losses["kl_action"]

            self.action_autoencoder_optimizer.zero_grad()
            total_loss.backward()
            self.action_autoencoder_optimizer.step()

            if (
                self.use_delbo
                and epoch % max(1, int(self.action_autoencoder.score_freq)) == 0
            ):
                with torch.no_grad():
                    score_latent = self.action_autoencoder.reparameterize(
                        action_mean.detach(),
                        action_log_std.detach(),
                    )
                    updated_score = self.action_autoencoder.update_delbo_scores(
                        control_state.detach(),
                        action_batch.detach(),
                        mean=action_mean.detach(),
                        log_std=action_log_std.detach(),
                        latent=score_latent,
                    )
                raw_scores, _ = self.action_autoencoder.compute_raw_importance(control_state, action_batch)
                self.pretrain_delbo_scores_history.append(updated_score.detach().cpu().numpy().copy())
                self.pretrain_raw_scores_history.append(raw_scores.detach().cpu().numpy().copy())

            if epoch % max(1, int(validation_interval)) == 0 or epoch == int(pretrain_epochs) - 1:
                self.action_autoencoder.eval()
                with torch.no_grad():
                    validation_control_state = self._build_control_state(validation_states_t)
                    validation_mean, validation_log_std = self.action_autoencoder.encode_action(
                        validation_control_state,
                        validation_actions_t,
                    )
                    validation_latent = self.max_latent_action * torch.tanh(validation_mean)
                    validation_decoded_action = self.action_autoencoder.decode_action_with_score(
                        validation_control_state,
                        validation_latent,
                    )
                    validation_losses = self._compute_action_autoencoder_losses(
                        validation_decoded_action,
                        validation_actions_t,
                        validation_mean,
                        validation_log_std,
                    )
                    validation_total = validation_losses["action"] + 0.01 * validation_losses["kl_action"]
                self.action_autoencoder.train()
                print(
                    f"DELBO VAE update {epoch + 1}/{int(pretrain_epochs)} | "
                    f"train_total={total_loss.item():.4f}, "
                    f"train_action={losses['action'].item():.4f}, "
                    f"train_raw_action={losses['raw_action_recon'].item():.4f}, "
                    f"train_kl_action={losses['kl_action'].item():.4f}, "
                    f"train_kl_w={losses['kl_prior_weight_mean'].item():.4f} | "
                    f"val_total={validation_total.item():.4f}, "
                    f"val_action={validation_losses['action'].item():.4f}, "
                    f"val_kl_action={validation_losses['kl_action'].item():.4f}, "
                    f"val_kl_w={validation_losses['kl_prior_weight_mean'].item():.4f}"
                )

    def _update_online_return_stats(self, episode_return: float) -> None:
        if self.online_score_return_ema is None:
            self.online_score_return_ema = float(episode_return)
            self.online_score_return_var = 0.0
            return

        previous_mean = float(self.online_score_return_ema)
        beta = float(self.online_score_return_ema_beta)
        self.online_score_return_ema = beta * previous_mean + (1.0 - beta) * float(episode_return)
        squared_gap = (float(episode_return) - previous_mean) ** 2
        previous_var = 0.0 if self.online_score_return_var is None else float(self.online_score_return_var)
        var_beta = float(self.online_score_return_var_beta)
        self.online_score_return_var = var_beta * previous_var + (1.0 - var_beta) * squared_gap

    def _compute_online_score_weight(
        self,
        episode_return: float,
        episode_fail: bool,
    ) -> Tuple[float, float, float, float]:
        baseline = (
            float(episode_return)
            if self.online_score_return_ema is None
            else float(self.online_score_return_ema)
        )
        self._update_online_return_stats(episode_return)
        updated_baseline = float(self.online_score_return_ema)

        if not self.use_quality_sampling:
            return 1.0, 1.0, baseline, updated_baseline

        scale = 1.0
        if self.online_score_return_var is not None and self.online_score_return_var > 1e-8:
            scale = max(math.sqrt(self.online_score_return_var), 1e-6)
        scaled_return_gap = (float(episode_return) - baseline) / scale
        scaled_return_gap = float(np.clip(scaled_return_gap / max(self.qw_temperature, 1e-6), -20.0, 20.0))
        quality = 1.0 / (1.0 + np.exp(-scaled_return_gap))
        fail_factor = self.online_score_fail_factor if episode_fail else 1.0
        score_weight = (
            self.online_score_weight_floor
            + (1.0 - self.online_score_weight_floor) * quality * fail_factor
        )
        return float(score_weight), float(quality), baseline, updated_baseline

    def store_online_score_episode(
        self,
        episode_transitions: List[Tuple[np.ndarray, np.ndarray, float, np.ndarray, bool]],
        episode_return: float,
        episode_fail: bool,
    ) -> Optional[float]:
        if not self.use_delbo:
            return None
        if not episode_transitions:
            return None
        score_weight, _, _, _ = self._compute_online_score_weight(episode_return, episode_fail)
        for transition in episode_transitions:
            self.online_score_replay_buffer.push(
                *transition,
                score_weight=score_weight,
                episode_return=episode_return,
                episode_fail=episode_fail,
            )
        return score_weight

    def update_online_delbo_score(self) -> Optional[torch.Tensor]:
        if not self.use_delbo:
            return None
        if len(self.replay_buffer) < self.learning_starts:
            return None
        if len(self.online_score_replay_buffer) < self.online_score_min_batch_size:
            return None

        sample_size = min(self.batch_size, len(self.online_score_replay_buffer))
        (
            normalized_states,
            actions,
            _rewards,
            _next_normalized_states,
            _dones,
            _score_weights,
            _episode_returns,
            _episode_fails,
        ) = self.online_score_replay_buffer.sample(sample_size)
        state_batch = torch.tensor(normalized_states, dtype=torch.float32, device=device)
        action_batch = torch.tensor(actions, dtype=torch.float32, device=device)
        control_state = self._build_control_state(state_batch)

        with torch.no_grad():
            action_mean, action_log_std = self.action_autoencoder.encode_action(control_state, action_batch)
            action_latent = self.action_autoencoder.reparameterize(action_mean, action_log_std)
            updated_score = self.action_autoencoder.update_delbo_scores(
                control_state,
                action_batch,
                mean=action_mean,
                log_std=action_log_std,
                latent=action_latent,
                online=True,
            )
        raw_scores, _ = self.action_autoencoder.compute_raw_importance(control_state, action_batch)
        self.rl_delbo_scores_history.append(updated_score.detach().cpu().numpy().copy())
        self.rl_raw_scores_history.append(raw_scores.detach().cpu().numpy().copy())
        return updated_score

    def freeze_representation(self) -> None:
        self.action_autoencoder.eval()
        for param in self.action_autoencoder.parameters():
            param.requires_grad_(False)

    def _build_control_state(self, normalized_state: torch.Tensor) -> torch.Tensor:
        if normalized_state.dim() == 1:
            normalized_state = normalized_state.unsqueeze(0)
        if normalized_state.shape[-1] != self.normalized_state_dim:
            raise ValueError(
                f"Expected normalized_state dim {self.normalized_state_dim}, "
                f"got {normalized_state.shape[-1]}"
            )
        normalized_state = normalized_state.to(device=device, dtype=torch.float32)
        return normalized_state

    def _decode_action_tensor(
        self,
        action_condition_state: torch.Tensor,
        latent_action: torch.Tensor,
    ) -> torch.Tensor:
        return self.action_autoencoder.decode_action_with_score(
            action_condition_state,
            latent_action,
        )

    def select_action(
        self,
        normalized_state: np.ndarray,
        evaluate: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        with torch.no_grad():
            normalized_state_tensor = torch.tensor(
                np.asarray(normalized_state, dtype=np.float32).reshape(1, -1),
                dtype=torch.float32,
                device=device,
            )
            control_state = self._build_control_state(normalized_state_tensor)
            latent_action, _ = self.actor(control_state, evaluate=evaluate)
            action = self._decode_action_tensor(control_state, latent_action)
            latent_action_np = latent_action.cpu().numpy().flatten()
            action_np = action.squeeze(0).cpu().numpy().astype(np.float32)
        return action_np, latent_action_np.astype(np.float32)

    def train_step(self) -> Optional[Dict[str, float]]:
        if len(self.replay_buffer) < self.learning_starts:
            return None

        (
            normalized_state,
            action,
            reward,
            next_normalized_state,
            done,
        ) = self.replay_buffer.sample(self.batch_size)
        normalized_state = torch.tensor(normalized_state, dtype=torch.float32, device=device)
        action = torch.tensor(action, dtype=torch.float32, device=device)
        next_normalized_state = torch.tensor(next_normalized_state, dtype=torch.float32, device=device)
        reward = torch.tensor(reward, dtype=torch.float32, device=device).unsqueeze(1)
        done = torch.tensor(done, dtype=torch.float32, device=device).unsqueeze(1)

        control_state = self._build_control_state(normalized_state)
        next_control_state = self._build_control_state(next_normalized_state)
        with torch.no_grad():
            next_latent_action, next_log_prob = self.actor(next_control_state, evaluate=False)
            next_action = self._decode_action_tensor(next_control_state, next_latent_action)
            target_raw_q1, target_raw_q2 = self.raw_critic_target(next_control_state, next_action)
            alpha = self._current_alpha_tensor(detach=True)
            target_raw_q = reward + (1.0 - done) * self.gamma * (
                torch.min(target_raw_q1, target_raw_q2) - alpha * next_log_prob
            )

        current_raw_q1, current_raw_q2 = self.raw_critic(control_state, action)
        critic_loss = F.mse_loss(current_raw_q1, target_raw_q) + F.mse_loss(current_raw_q2, target_raw_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.raw_critic.parameters(), max_norm=100.0)
        self.critic_optimizer.step()

        self.total_critic_updates += 1
        actor_updated = 0.0
        actor_loss_value = float("nan")
        alpha_value = float(self._current_alpha_tensor(detach=True).item())

        if self.total_critic_updates % self.policy_update_interval == 0:
            sampled_latent_action, log_prob = self.actor(control_state)
            sampled_action = self._decode_action_tensor(control_state, sampled_latent_action)
            raw_q1_pi, raw_q2_pi = self.raw_critic(control_state, sampled_action)
            actor_loss = (self._current_alpha_tensor(detach=True) * log_prob - torch.min(raw_q1_pi, raw_q2_pi)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            self.actor_optimizer.step()

            target_entropy = torch.full((log_prob.shape[0], 1), self.target_entropy, device=control_state.device)
            alpha_loss = -(self.log_alpha * (log_prob + target_entropy).detach()).mean()
            self.alpha_optimizer.zero_grad()
            alpha_loss.backward()
            self.alpha_optimizer.step()

            actor_updated = 1.0
            actor_loss_value = float(actor_loss.item())
            alpha_value = float(self._current_alpha_tensor(detach=True).item())

        for param, target_param in zip(self.raw_critic.parameters(), self.raw_critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_updated": actor_updated,
            "actor_loss": actor_loss_value,
            "alpha": alpha_value,
        }

    def save(self, filepath: str) -> None:
        save_dir = _project_path("saved_models")
        model_name = os.path.basename(os.path.normpath(str(filepath)))
        save_path = os.path.join(save_dir, model_name + ".pth")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        checkpoint = {
            "control_state_dim": self.control_state_dim,
            "latent_action_dim": self.latent_action_dim,
            "raw_action_recon_weight": self.raw_action_recon_weight,
            "policy_update_interval": self.policy_update_interval,
            "alpha_min": self.alpha_min,
            "actor_log_std_min": self.actor_log_std_min,
            "actor_log_std_max": self.actor_log_std_max,
            "use_delbo": self.use_delbo,
            "use_quality_sampling": self.use_quality_sampling,
            "quality_sampling_fraction": self.quality_sampling_fraction,
            "use_soft_mask": self.use_soft_mask,
            "use_kl_weighting": self.use_kl_weighting,
            "soft_mask_min_gate": self.soft_mask_min_gate,
            "qw_temperature": self.qw_temperature,
            "delbo_action_score_weight": self.action_autoencoder.delbo_action_score_weight,
            "delbo_kl_score_weight": self.action_autoencoder.delbo_kl_score_weight,
            "kl_prior_min_weight": self.action_autoencoder.kl_prior_min_weight,
            "score_contrast": self.action_autoencoder.score_contrast,
            "online_score_lambda": self.action_autoencoder.online_score_lambda,
            "online_score_weight_floor": self.online_score_weight_floor,
            "online_score_fail_factor": self.online_score_fail_factor,
            "online_score_return_ema": self.online_score_return_ema,
            "online_score_return_var": self.online_score_return_var,
            "action_autoencoder": self.action_autoencoder.state_dict(),
            "action_autoencoder_optimizer": self.action_autoencoder_optimizer.state_dict(),
            "action_autoencoder_score_init": self.action_autoencoder.score_init,
            "action_autoencoder_raw_score_init": self.action_autoencoder.raw_score_init,
            "actor": self.actor.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "raw_critic": self.raw_critic.state_dict(),
            "raw_critic_target": self.raw_critic_target.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "total_critic_updates": self.total_critic_updates,
            "learning_starts": self.learning_starts,
            "observation_normalization": self.observation_normalization,
        }
        torch.save(checkpoint, save_path)
        print(f"Model saved to {save_path}")

    def load(self, filepath: str) -> None:
        load_dir = _project_path("saved_models")
        model_name = os.path.basename(os.path.normpath(str(filepath)))
        load_path = os.path.join(load_dir, model_name + ".pth")
        checkpoint = torch.load(load_path, map_location=device)

        for name in (
            "raw_action_recon_weight",
            "policy_update_interval",
            "alpha_min",
            "actor_log_std_min",
            "actor_log_std_max",
            "use_delbo",
            "use_soft_mask",
            "use_kl_weighting",
            "quality_sampling_fraction",
            "soft_mask_min_gate",
            "qw_temperature",
            "online_score_weight_floor",
            "online_score_fail_factor",
            "online_score_return_ema",
            "online_score_return_var",
            "total_critic_updates",
            "learning_starts",
        ):
            if name in checkpoint:
                setattr(self, name, checkpoint[name])
        self.use_delbo = bool(checkpoint.get("use_delbo", self.use_delbo))
        self.use_quality_sampling = self.use_delbo and bool(
            checkpoint.get(
                "use_quality_sampling",
                self.use_quality_sampling,
            )
        )
        self.use_soft_mask = self.use_delbo and bool(self.use_soft_mask)
        self.use_kl_weighting = self.use_delbo and bool(self.use_kl_weighting)
        self.online_score_replay_buffer.weighted_sampling = self.use_quality_sampling
        self.online_score_replay_buffer.weighted_sample_fraction = float(
            np.clip(self.quality_sampling_fraction, 0.0, 1.0)
        )

        self.action_autoencoder.load_state_dict(checkpoint["action_autoencoder"], strict=False)
        self.action_autoencoder.score_init = bool(checkpoint.get("action_autoencoder_score_init", False))
        self.action_autoencoder.raw_score_init = bool(checkpoint.get("action_autoencoder_raw_score_init", False))
        if "action_autoencoder_optimizer" in checkpoint:
            self.action_autoencoder_optimizer.load_state_dict(checkpoint["action_autoencoder_optimizer"])
        self.action_autoencoder.delbo_action_score_weight = float(
            checkpoint.get("delbo_action_score_weight", self.action_autoencoder.delbo_action_score_weight)
        )
        self.action_autoencoder.delbo_kl_score_weight = float(
            checkpoint.get("delbo_kl_score_weight", self.action_autoencoder.delbo_kl_score_weight)
        )
        self.action_autoencoder.kl_prior_min_weight = float(
            checkpoint.get("kl_prior_min_weight", self.action_autoencoder.kl_prior_min_weight)
        )
        self.action_autoencoder.score_contrast = float(
            checkpoint.get("score_contrast", self.action_autoencoder.score_contrast)
        )
        self.action_autoencoder.online_score_lambda = float(
            checkpoint.get("online_score_lambda", self.action_autoencoder.online_score_lambda)
        )
        self.action_autoencoder.use_soft_mask = bool(self.use_soft_mask)
        self.action_autoencoder.soft_mask_min_gate = float(self.soft_mask_min_gate)

        self.actor.load_state_dict(checkpoint["actor"])
        self.actor.log_std_min = float(self.actor_log_std_min)
        self.actor.log_std_max = float(self.actor_log_std_max)
        self.actor_optimizer.load_state_dict(checkpoint["actor_optimizer"])
        self.raw_critic.load_state_dict(checkpoint["raw_critic"])
        self.raw_critic_target.load_state_dict(checkpoint["raw_critic_target"])
        self.critic_optimizer.load_state_dict(checkpoint["critic_optimizer"])
        self.log_alpha.data.copy_(checkpoint["log_alpha"].to(device))
        self.alpha_optimizer.load_state_dict(checkpoint["alpha_optimizer"])
        self.online_score_min_batch_size = int(self.learning_starts)
        self.freeze_representation()

class DELBOLARLAgent(DELBOLARL):
    """Compatibility wrapper for older experiment/evaluation scripts."""
    pass


def train_delbo_larl(
    env: CanalEnv,
    base_seed: int,
    run_idx: int,
    episodes: int = 200,
    max_steps: int = 30,
    latent_action_dim: Optional[int] = None,
    pretrain_epochs: int = 10000,
    max_latent_action_scale: float = 2.0,
    pretrain_data_seed: Optional[int] = None,
    pretrain_data_size: int = 20000,
    pretrain_mix_tag: str = "mixed20",
    pretrain_data_dir: str = os.path.join("datas", "canalenv_pretrain"),
    validation_interval: int = 100,
    delbo_score_update_interval: int = 10,
    use_delbo: bool = True,
    use_quality_sampling: bool = True,
    quality_sampling_fraction: float = DEFAULT_QUALITY_SAMPLING_FRACTION,
    use_soft_mask: bool = True,
    use_kl_weighting: bool = True,
    tag_latent_action_dim: bool = False,
    pretrain_prefix: str = "laser_pretrain_transitions",
    buffer_capacity: int = 50000,
    batch_size: int = 256,
    learning_starts: int = 3000,
    seed: Optional[int] = None,
    output_prefix: Optional[str] = None,
    dataset_condition: Optional[str] = None,
    max_env_steps: Optional[int] = None,
) -> DELBOLARL:
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    latent_action_dim = latent_action_dim or (action_dim // 2)
    max_action = float(env.action_space.high[0])
    # max_latent_action = max_latent_action_scale * max_action
    max_latent_action = 2.0
    dataset_condition = dataset_condition or getattr(env, "condition", None)
    if dataset_condition is None:
        raise ValueError("dataset_condition is required for environments without condition.")
    output_prefix = output_prefix or f"Water_{dataset_condition}"
    is_benchmark = not hasattr(env, "condition")
    if episodes is None and max_env_steps is None:
        raise ValueError("Set episodes or max_env_steps before training.")
    use_delbo = bool(use_delbo)
    use_quality_sampling = use_delbo and bool(use_quality_sampling)
    use_soft_mask = use_delbo and bool(use_soft_mask)
    use_kl_weighting = use_delbo and bool(use_kl_weighting)
    quality_sampling_fraction = float(np.clip(quality_sampling_fraction, 0.0, 1.0))
    experiment_name = _build_experiment_name(
        use_delbo=use_delbo,
        use_quality_sampling=use_quality_sampling,
        use_soft_mask=use_soft_mask,
        use_kl_weighting=use_kl_weighting,
        latent_action_dim=latent_action_dim if tag_latent_action_dim else None,
    )

    print(
        f"Environment: {dataset_condition}, state_dim={state_dim}, action_dim={action_dim}, "
        f"latent_action_dim={latent_action_dim}, "
        f"mode={'DELBO without physics guidance' if use_delbo else 'base VAE-LARL'}, "
        f"max_latent_action={max_latent_action:.2f}, "
        f"use_delbo={bool(use_delbo)}, "
        f"use_quality_sampling={bool(use_quality_sampling)}, "
        f"quality_sampling_fraction={float(quality_sampling_fraction):.2f}, "
        f"use_soft_mask={bool(use_soft_mask)}, use_kl_weighting={bool(use_kl_weighting)}"
    )

    agent = DELBOLARL(
        env=env,
        latent_action_dim=latent_action_dim,
        max_latent_action=max_latent_action,
        use_delbo=use_delbo,
        use_quality_sampling=use_quality_sampling,
        quality_sampling_fraction=quality_sampling_fraction,
        use_soft_mask=use_soft_mask,
        use_kl_weighting=use_kl_weighting,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        learning_starts=learning_starts,
    )

    dataset_seed = base_seed if pretrain_data_seed is None else int(pretrain_data_seed)
    resolved_pretrain_dir = (
        pretrain_data_dir
        if os.path.isabs(pretrain_data_dir)
        else _project_path(pretrain_data_dir)
    )
    pretrain_filename = os.path.join(
        resolved_pretrain_dir,
        f"{pretrain_prefix}_{dataset_condition}_{pretrain_mix_tag}_"
        f"seed{dataset_seed}_n{int(pretrain_data_size)}.npz",
    )
    dataset = _load_pretrain_dataset(
        pretrain_filename,
        expected_condition=dataset_condition,
        expected_state_dim=state_dim,
        expected_action_dim=action_dim,
    )
    if dataset["observation_normalization"] is not None:
        env = make_normalized_env(
            env,
            state=dataset["observation_normalization"],
            frozen=True,
        )
        agent.env = env
        agent.observation_normalization = dataset["observation_normalization"]
        print("DELBO-LARL online observations use frozen dataset normalization")
    collected_interactions = len(dataset["train_actions"]) + len(dataset["validation_actions"])

    agent.pretrain(
        pretrain_epochs=pretrain_epochs,
        batch_size=batch_size,
        current_actions=dataset["train_actions"],
        normalized_states=dataset["train_states"],
        validation_actions=dataset["validation_actions"],
        validation_states=dataset["validation_states"],
        validation_interval=validation_interval,
        collected_interactions=collected_interactions,
    )
    agent.freeze_representation()

    episode_rewards: List[float] = []
    episode_critic_losses: List[float] = []
    episode_actor_losses: List[float] = []
    episode_alpha_values: List[float] = []
    env_steps = 0

    print(f"Start {experiment_name} training...")
    episode = 0
    while episodes is None or episode < int(episodes):
        if max_env_steps is not None and env_steps >= int(max_env_steps):
            break
        agent.current_episode = episode
        current_state = np.asarray(
            reset_env(env, seed=seed if episode == 0 else None),
            dtype=np.float32,
        )
        info = {"fail": False}
        episode_reward = 0.0
        critic_loss_total = 0.0
        actor_loss_total = 0.0
        alpha_total = 0.0
        critic_updates = 0
        actor_updates = 0
        episode_transitions = []
        step_count = 0
        episode_terminated = False

        for step in range(int(max_steps)):
            step_count = step + 1
            action, _ = agent.select_action(current_state, evaluate=False)
            next_state, reward, terminated, truncated, info = step_env(env, action)
            next_state = np.asarray(next_state, dtype=np.float32)
            training_done = bool(terminated or info.get("hard_simulation_fail", False))
            episode_done = bool(training_done or truncated)
            episode_terminated = episode_terminated or bool(terminated)
            env_steps += 1
            transition = (
                current_state.copy(),
                action.copy(),
                float(reward),
                next_state.copy(),
                training_done,
            )
            agent.replay_buffer.push(*transition)
            episode_transitions.append(transition)

            losses = agent.train_step()
            if losses is not None:
                critic_loss_total += float(losses["critic_loss"])
                critic_updates += 1
                if losses.get("actor_updated", False):
                    actor_loss_total += float(losses["actor_loss"])
                    alpha_total += float(losses["alpha"])
                    actor_updates += 1

            episode_reward += float(reward)
            current_state = next_state
            if episode_done or (
                max_env_steps is not None and env_steps >= int(max_env_steps)
            ):
                break

        episode_fail = step_failed(info) or (is_benchmark and episode_terminated)
        if use_delbo:
            agent.store_online_score_episode(episode_transitions, episode_reward, episode_fail)
            if (episode + 1) % max(1, int(delbo_score_update_interval)) == 0:
                agent.update_online_delbo_score()

        critic_loss_mean = critic_loss_total / critic_updates if critic_updates else np.nan
        actor_loss_mean = actor_loss_total / actor_updates if actor_updates else np.nan
        alpha_mean = alpha_total / actor_updates if actor_updates else np.nan

        episode_rewards.append(float(episode_reward))
        episode_critic_losses.append(float(critic_loss_mean))
        episode_actor_losses.append(float(actor_loss_mean))
        episode_alpha_values.append(float(alpha_mean))
        episode += 1
        if max_env_steps is None:
            progress_bar(episode, int(episodes), prefix=experiment_name, suffix="Complete", length=40)
        else:
            progress_bar(
                min(env_steps, int(max_env_steps)),
                int(max_env_steps),
                prefix=f"{experiment_name} steps",
                suffix="Complete",
                length=40,
            )
        print(
            f" Episode {episode}: Reward = {episode_reward:.2f}, Steps = {step_count}, "
            f"Env Steps = {env_steps}, "
            f"Critic Loss = {critic_loss_mean:.4f}, Actor Loss = {actor_loss_mean:.4f}, "
            f"Alpha = {alpha_mean:.4f}, Fail = {episode_fail}"
        )

    training_histories = {
        "episode_rewards": episode_rewards,
        "critic_losses": episode_critic_losses,
        "actor_losses": episode_actor_losses,
        "alpha_values": episode_alpha_values,
    }
    for metric_name, metric_values in training_histories.items():
        export_to_excel(
            np.array([metric_values], dtype=np.float32),
            f"{output_prefix}_{experiment_name}_train_{metric_name}-{run_idx}.csv",
        )

    delbo_histories = {
        "pretrain_delbo_scores": agent.pretrain_delbo_scores_history,
        "pretrain_raw_scores": agent.pretrain_raw_scores_history,
        "rl_delbo_scores": agent.rl_delbo_scores_history,
        "rl_raw_scores": agent.rl_raw_scores_history,
    }
    for metric_name, metric_values in delbo_histories.items():
        if metric_values:
            export_to_excel(
                np.vstack(metric_values).astype(np.float32),
                f"{output_prefix}_{experiment_name}_train_{metric_name}-{run_idx}.csv",
            )

    agent.save(f"{output_prefix}_{experiment_name}-{run_idx}")
    return agent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DELBO-LARLNew with physics guidance disabled."
    )
    parser.add_argument("--conditions", nargs="+", default=["C1"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--run-start", type=int, default=0)
    parser.add_argument("--base-seed", type=int, default=9)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--pretrain-mix-tag", default="mixed20")
    parser.add_argument("--pretrain-prefix", default="laser_pretrain_transitions")
    parser.add_argument("--output-prefix", default=None)
    parser.add_argument("--pretrain-epochs", type=int, default=None)
    parser.add_argument("--validation-interval", type=int, default=None)
    parser.add_argument(
        "--latent-action-dims",
        nargs="+",
        type=int,
        default=[1, 9, 28, 38],
        help="Latent action dimensions to run for sensitivity analysis.",
    )
    parser.add_argument(
        "--disable-delbo",
        action="store_true",
        help="Disable DELBO scoring and all score-dependent mechanisms.",
    )
    parser.add_argument(
        "--disable-quality-sampling",
        action="store_true",
        help="Disable score_weight-biased sampling for online DELBO score updates.",
    )
    parser.add_argument(
        "--disable-soft-mask",
        action="store_true",
        help="Disable DELBO score-derived soft masking before action decoding.",
    )
    parser.add_argument(
        "--disable-kl-weighting",
        action="store_true",
        help="Use an unweighted unit Gaussian KL prior in the action VAE.",
    )
    parser.add_argument("--ant", action="store_true")
    parser.add_argument("--halfcheetah", action="store_true")
    parser.add_argument("--humanoid", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    latent_action_dims = [int(dim) for dim in args.latent_action_dims]
    if any(dim <= 0 for dim in latent_action_dims):
        raise ValueError(f"--latent-action-dims must be positive, got {latent_action_dims}")
    benchmark_envs = []
    if args.ant:
        benchmark_envs.append("Ant-v5")
    if args.halfcheetah:
        benchmark_envs.append("HalfCheetah-v5")
    if args.humanoid:
        benchmark_envs.append("Humanoid-v5")

    for env_id in benchmark_envs:
        config = BENCHMARK_CONFIGS[env_id]
        for run_idx in range(int(args.run_start), int(args.run_start) + int(args.runs)):
            seed = int(args.base_seed) + run_idx
            set_all_seeds(seed)
            env = make_benchmark_env(env_id, seed)
            latent_action_dim = max(1, int(env.action_space.shape[0]) // 2)
            print(f"Benchmark: {env_id}")
            print(f"Seed: {seed}, latent_action_dim={latent_action_dim}")
            train_delbo_larl(
                env,
                base_seed=int(args.base_seed),
                run_idx=run_idx,
                episodes=args.episodes,
                max_steps=config["max_steps"] if args.max_steps is None else args.max_steps,
                latent_action_dim=latent_action_dim,
                pretrain_mix_tag=args.pretrain_mix_tag,
                pretrain_epochs=(
                    config["pretrain_epochs"]
                    if args.pretrain_epochs is None
                    else args.pretrain_epochs
                ),
                pretrain_data_size=config["pretrain_data_size"],
                pretrain_data_dir="datas",
                validation_interval=(
                    config["validation_interval"]
                    if args.validation_interval is None
                    else args.validation_interval
                ),
                use_delbo=not args.disable_delbo,
                use_quality_sampling=not args.disable_quality_sampling,
                use_soft_mask=not args.disable_soft_mask,
                use_kl_weighting=not args.disable_kl_weighting,
                pretrain_prefix=args.pretrain_prefix,
                buffer_capacity=config["buffer_capacity"],
                batch_size=config["batch_size"],
                learning_starts=config["learning_starts"],
                seed=seed,
                output_prefix=args.output_prefix or env_id,
                dataset_condition=env_id,
                max_env_steps=None if args.episodes is not None else config["total_steps"],
            )
            env.close()

    if not benchmark_envs:
        print(f"Latent action dimensions: {latent_action_dims}")
        episodes = 10000 if args.episodes is None else args.episodes
        max_steps = 30 if args.max_steps is None else args.max_steps
        pretrain_epochs = 10000 if args.pretrain_epochs is None else args.pretrain_epochs
        validation_interval = 100 if args.validation_interval is None else args.validation_interval
        for condition in args.conditions:
            for latent_action_dim in latent_action_dims:
                for run_idx in range(int(args.run_start), int(args.run_start) + int(args.runs)):
                    seed = int(args.base_seed) + run_idx
                    set_all_seeds(seed)
                    env = CanalEnv(condition)
                    env.seed(seed)
                    print(f"Seed: {seed}, latent_action_dim={latent_action_dim}")
                    train_delbo_larl(
                        env,
                        base_seed=int(args.base_seed),
                        run_idx=run_idx,
                        episodes=episodes,
                        max_steps=max_steps,
                        latent_action_dim=latent_action_dim,
                        pretrain_mix_tag=args.pretrain_mix_tag,
                        pretrain_epochs=pretrain_epochs,
                        validation_interval=validation_interval,
                        use_delbo=not args.disable_delbo,
                        use_quality_sampling=not args.disable_quality_sampling,
                        use_soft_mask=not args.disable_soft_mask,
                        use_kl_weighting=not args.disable_kl_weighting,
                        tag_latent_action_dim=True,
                    )
                    env.close()


if __name__ == "__main__":
    main()
