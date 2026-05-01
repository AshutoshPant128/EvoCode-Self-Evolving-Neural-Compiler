import math
import os
import random
from collections import deque

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from torch_geometric.data import Batch

from neuralc.models.policy_network import PolicyNetwork


# Legacy flag-level actions (backward compat)
ACTIONS = ["-O0", "-O1", "-O2", "-O3"]

# Pass-level actions (new multi-step mode)
from neuralc.rl.multistep_env import PASS_ACTIONS, N_ACTIONS as N_PASS_ACTIONS


# =========================================================
# PPO Agent (primary)
# =========================================================

class RolloutBuffer:
    """Stores rollout data for PPO updates."""

    def __init__(self):
        self.graph_data = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.values = []
        self.dones = []

    def push(self, graph_data, action, log_prob, value, reward, done):
        self.graph_data.append(graph_data)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)

    def compute_returns_and_advantages(self, gamma=0.99, gae_lambda=0.95):
        """Compute returns and GAE advantages."""
        n = len(self.rewards)
        advantages = torch.zeros(n)
        returns = torch.zeros(n)

        values = torch.tensor(self.values + [0.0], dtype=torch.float)
        rewards = torch.tensor(self.rewards, dtype=torch.float)
        dones = torch.tensor(self.dones, dtype=torch.float)

        gae = 0.0
        for t in reversed(range(n)):
            delta = rewards[t] + gamma * values[t + 1] * (1 - dones[t]) - values[t]
            gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        # Normalize advantages
        if n > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return returns, advantages

    def get_batches(self, batch_size):
        """Yield mini-batches from the rollout."""
        n = len(self.rewards)
        indices = list(range(n))
        random.shuffle(indices)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch_idx = indices[start:end]
            yield batch_idx

    def clear(self):
        self.graph_data.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()

    def __len__(self):
        return len(self.rewards)


class PPOAgent:
    """
    Proximal Policy Optimization agent with actor-critic architecture.
    Uses a shared GNN backbone to encode program CFGs.
    """

    def __init__(self, input_dim=21, n_actions=4, lr=3e-4,
                 gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2,
                 entropy_coef=0.05, value_coef=0.5,
                 n_update_epochs=4, batch_size=16, max_grad_norm=0.5):
        self.n_actions = n_actions
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.n_update_epochs = n_update_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.steps_done = 0

        self.policy_net = PolicyNetwork(
            input_dim=input_dim, n_actions=n_actions
        )

        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.rollout_buffer = RolloutBuffer()

    def select_action(self, graph_data):
        """
        Select action using the policy network.
        Returns: (action_idx, log_prob, value)
        """
        self.steps_done += 1

        with torch.no_grad():
            action_logits, state_value, _ = self.policy_net(graph_data)
            dist = Categorical(logits=action_logits.squeeze(0))
            action = dist.sample()
            log_prob = dist.log_prob(action)

        return action.item(), log_prob.item(), state_value.squeeze().item()

    def select_action_greedy(self, graph_data):
        """Select the best action greedily (for evaluation)."""
        with torch.no_grad():
            action_logits, state_value, _ = self.policy_net(graph_data)
            action = action_logits.argmax(dim=1)
        return action.item()

    def update(self):
        """Perform PPO update using collected rollouts."""
        if len(self.rollout_buffer) == 0:
            return {}

        returns, advantages = self.rollout_buffer.compute_returns_and_advantages(
            self.gamma, self.gae_lambda
        )

        old_log_probs = torch.tensor(self.rollout_buffer.log_probs, dtype=torch.float)

        total_policy_loss = 0.0
        total_value_loss = 0.0
        total_entropy = 0.0
        n_updates = 0

        for epoch in range(self.n_update_epochs):
            for batch_idx in self.rollout_buffer.get_batches(self.batch_size):
                batch_advantages = advantages[batch_idx]
                batch_returns = returns[batch_idx]
                batch_old_log_probs = old_log_probs[batch_idx]
                batch_actions = torch.tensor(
                    [self.rollout_buffer.actions[i] for i in batch_idx], dtype=torch.long
                )

                # Forward pass: batch all graphs together for efficiency
                batch_graph = Batch.from_data_list(
                    [self.rollout_buffer.graph_data[i] for i in batch_idx]
                )
                batch_logits, batch_values, _ = self.policy_net(batch_graph)
                batch_values = batch_values.squeeze(-1)

                # Compute new log probs and entropy
                dist = Categorical(logits=batch_logits)
                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # PPO clipped surrogate objective
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss
                value_loss = nn.functional.mse_loss(batch_values, batch_returns)

                # Total loss
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.item()
                n_updates += 1

        self.rollout_buffer.clear()

        if n_updates == 0:
            return {}

        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy": total_entropy / n_updates,
            "total_loss": (total_policy_loss + total_value_loss) / n_updates,
        }

    def save(self, path="models/ppo_agent.pth"):
        """Save agent checkpoint."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
        }, path)

    def load(self, path="models/ppo_agent.pth"):
        """Load agent checkpoint."""
        checkpoint = torch.load(path, weights_only=False)
        self.policy_net.load_state_dict(checkpoint["policy_net"])
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint.get("steps_done", 0)


# =========================================================
# Legacy DQN Agent (for backward compat)
# =========================================================

class _LegacyDQNAgent:
    """Legacy DQN agent for loading old checkpoints."""

    def __init__(self, input_dim=9, n_actions=4):
        from neuralc.models.gnn import ProgramGNN
        self.n_actions = n_actions
        # Minimal structure to load old checkpoints
        self.steps_done = 0

    def select_action(self, graph_data):
        return random.randrange(self.n_actions)


# =========================================================
# Public interface
# =========================================================

def choose_optimization(graph_data=None, agent=None):
    """
    Unified interface for optimization selection (legacy flag mode).
    Works with both PPOAgent and legacy agents.
    """
    if agent is not None and graph_data is not None:
        if isinstance(agent, PPOAgent):
            action_idx = agent.select_action_greedy(graph_data)
        else:
            action_idx = agent.select_action(graph_data)
            if isinstance(action_idx, tuple):
                action_idx = action_idx[0]
        if action_idx < len(ACTIONS):
            return ACTIONS[action_idx]
        return ACTIONS[-1]  # fallback

    return random.choice(ACTIONS)


def choose_pass_sequence(env, agent, max_steps=15):
    """
    Run the agent in multi-step mode to produce a pass sequence.
    Returns: (applied_passes, final_info)
    """
    graph_data = env.current_graph_data
    done = False
    total_reward = 0.0

    while not done:
        action = agent.select_action_greedy(graph_data)
        graph_data, reward, done, info = env.step(action)
        total_reward += reward

    return info.get("applied_passes", []), info


