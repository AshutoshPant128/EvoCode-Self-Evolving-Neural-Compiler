"""
Intrinsic curiosity and exploration bonuses for EvoCode.

Implements:
1. Count-based exploration: bonus for visiting novel (state_hash, action) pairs
2. State novelty detector: embedding-based novelty using running statistics
3. Entropy scheduling: dynamic entropy coefficient that decays over training
"""

import math
import hashlib
from collections import defaultdict

import torch
import torch.nn as nn
import numpy as np
from torch.distributions import Categorical


class CountBasedExploration:
    """
    Count-based exploration bonus: encourages trying novel (state, action) combos.

    bonus(s, a) = beta / sqrt(N(hash(s), a) + 1)

    The state is hashed from the graph embedding to keep the count table small.
    """

    def __init__(self, n_actions, beta=0.1, hash_buckets=4096):
        self.n_actions = n_actions
        self.beta = beta
        self.hash_buckets = hash_buckets
        self.counts = defaultdict(int)  # (state_bucket, action) → count
        self.total_visits = 0

    def _hash_state(self, embedding):
        """Hash a graph embedding into a bucket index."""
        if isinstance(embedding, torch.Tensor):
            embedding = embedding.detach().cpu().numpy()
        # Quantize to reduce noise
        quantized = (embedding * 10).astype(int)
        h = hashlib.md5(quantized.tobytes()).hexdigest()
        return int(h, 16) % self.hash_buckets

    def compute_bonus(self, embedding, action):
        """Compute exploration bonus for a (state, action) pair."""
        bucket = self._hash_state(embedding)
        count = self.counts[(bucket, action)]
        bonus = self.beta / math.sqrt(count + 1)
        return bonus

    def update(self, embedding, action):
        """Record a visit to (state, action) and return the bonus."""
        bucket = self._hash_state(embedding)
        self.counts[(bucket, action)] += 1
        self.total_visits += 1
        return self.compute_bonus(embedding, action)

    def get_stats(self):
        """Return exploration statistics."""
        if not self.counts:
            return {"total_visits": 0, "unique_pairs": 0, "coverage": 0}
        return {
            "total_visits": self.total_visits,
            "unique_pairs": len(self.counts),
            "coverage": len(self.counts) / (self.hash_buckets * self.n_actions),
            "avg_count": np.mean(list(self.counts.values())),
            "max_count": max(self.counts.values()),
        }


class EmbeddingNoveltyDetector:
    """
    Detects novel states by comparing the current embedding to a running
    distribution of previously seen embeddings.

    novelty(e) = ||e - mean|| / (std + eps)

    High novelty → the agent hasn't seen a similar program structure before.
    """

    def __init__(self, embedding_dim=32, novelty_bonus=0.05):
        self.embedding_dim = embedding_dim
        self.novelty_bonus = novelty_bonus
        self.running_mean = torch.zeros(embedding_dim)
        self.running_var = torch.ones(embedding_dim)
        self.count = 0
        self.momentum = 0.01

    def update(self, embedding):
        """Update running stats and return novelty score."""
        if isinstance(embedding, torch.Tensor):
            e = embedding.detach().squeeze()
        else:
            e = torch.tensor(embedding).squeeze()

        if e.shape[0] != self.embedding_dim:
            return 0.0

        self.count += 1

        # Welford's online algorithm for running mean/var
        delta = e - self.running_mean
        self.running_mean += self.momentum * delta
        delta2 = e - self.running_mean
        self.running_var = (1 - self.momentum) * self.running_var + self.momentum * delta * delta2

        # Novelty = normalized distance from mean
        std = torch.sqrt(self.running_var + 1e-8)
        z_score = torch.abs(delta) / std
        novelty = z_score.mean().item()

        return novelty * self.novelty_bonus

    def get_novelty(self, embedding):
        """Get novelty score without updating stats."""
        if isinstance(embedding, torch.Tensor):
            e = embedding.detach().squeeze()
        else:
            e = torch.tensor(embedding).squeeze()

        if self.count < 2:
            return 0.0

        delta = e - self.running_mean
        std = torch.sqrt(self.running_var + 1e-8)
        z_score = torch.abs(delta) / std
        return z_score.mean().item() * self.novelty_bonus


class EntropyScheduler:
    """
    Dynamic entropy coefficient that encourages exploration early
    and focuses exploitation later.

    entropy_coef(t) = base * max(min_ratio, decay^t)
    """

    def __init__(self, base_entropy_coef=0.05, min_ratio=0.1,
                 decay_rate=0.995, warmup_steps=100):
        self.base = base_entropy_coef
        self.min_ratio = min_ratio
        self.decay_rate = decay_rate
        self.warmup_steps = warmup_steps
        self.step = 0

    def get_coef(self):
        """Get current entropy coefficient."""
        self.step += 1

        if self.step < self.warmup_steps:
            # During warmup, use high entropy (maximum exploration)
            return self.base

        decay_steps = self.step - self.warmup_steps
        ratio = max(self.min_ratio, self.decay_rate ** decay_steps)
        return self.base * ratio

    def reset(self):
        self.step = 0


class CuriosityDrivenPPO:
    """
    Wrapper that adds intrinsic curiosity rewards to a PPO agent's rollout buffer.

    Combines:
    - Count-based exploration bonus
    - Embedding novelty detection
    - Entropy scheduling
    """

    def __init__(self, agent, n_actions, embedding_dim=32,
                 count_beta=0.1, novelty_bonus=0.05,
                 curiosity_decay=0.999, base_entropy=0.05):
        self.agent = agent
        self.count_explorer = CountBasedExploration(n_actions, beta=count_beta)
        self.novelty_detector = EmbeddingNoveltyDetector(
            embedding_dim=embedding_dim, novelty_bonus=novelty_bonus
        )
        self.entropy_scheduler = EntropyScheduler(
            base_entropy_coef=base_entropy
        )
        self.curiosity_decay = curiosity_decay
        self.episode_step = 0
        self.total_intrinsic_reward = 0.0
        self.total_extrinsic_reward = 0.0

    def select_action_with_curiosity(self, graph_data):
        """
        Select action and compute curiosity bonus.
        Returns: (action, log_prob, value, embedding, intrinsic_reward)
        """
        with torch.no_grad():
            logits, value, embedding = self.agent.policy_net(graph_data)

        dist = Categorical(logits=logits.squeeze(0))
        action = dist.sample()
        log_prob = dist.log_prob(action)
        action_idx = action.item()

        # Compute intrinsic rewards
        count_bonus = self.count_explorer.update(embedding, action_idx)
        novelty_bonus = self.novelty_detector.update(embedding)

        # Decay curiosity over episode steps
        decay = self.curiosity_decay ** self.episode_step
        intrinsic_reward = (count_bonus + novelty_bonus) * decay
        self.episode_step += 1

        self.total_intrinsic_reward += intrinsic_reward

        return action_idx, log_prob.item(), value.squeeze().item(), embedding, intrinsic_reward

    def augment_reward(self, extrinsic_reward, intrinsic_reward):
        """Combine extrinsic and intrinsic rewards."""
        self.total_extrinsic_reward += extrinsic_reward
        return extrinsic_reward + intrinsic_reward

    def reset_episode(self):
        """Reset episode-level state."""
        self.episode_step = 0

    def update_entropy_coef(self):
        """Update the agent's entropy coefficient."""
        new_coef = self.entropy_scheduler.get_coef()
        self.agent.entropy_coef = new_coef
        return new_coef

    def get_exploration_stats(self):
        """Get current exploration statistics."""
        return {
            "count_stats": self.count_explorer.get_stats(),
            "total_intrinsic_reward": self.total_intrinsic_reward,
            "total_extrinsic_reward": self.total_extrinsic_reward,
            "entropy_coef": self.entropy_scheduler.get_coef(),
        }


