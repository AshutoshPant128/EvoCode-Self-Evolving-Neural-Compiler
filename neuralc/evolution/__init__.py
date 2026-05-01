"""
Self-evolving feedback loop for EvoCode.

Handles:
1. Experience logging: records every deployment decision + outcome to disk
2. Online fine-tuning: periodically retrains on accumulated deployment data
3. Confidence-based fallback: uses policy entropy to decide when to trust the agent
4. Experience replay buffer: persisted to disk for continual learning
"""

import os
import csv
import json
import time
import math
from collections import defaultdict
from datetime import datetime

import torch
import numpy as np
from torch.distributions import Categorical

from neuralc.utils.logger import logger


# =========================================================
# Deployment Experience Logger
# =========================================================

class ExperienceLogger:
    """
    Logs every optimization decision and its outcome to a CSV file.
    Enables post-hoc analysis and continual learning from deployment data.
    """

    def __init__(self, log_path="logs/deployment_log.csv"):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

        self._fieldnames = [
            "timestamp", "program", "program_hash", "mode",
            "passes_applied", "n_passes", "ir_reduction_pct",
            "baseline_time", "optimized_time", "speedup",
            "policy_entropy", "confidence", "used_fallback",
            "best_known_flag", "best_known_time",
        ]

        # Create header if file doesn't exist
        if not os.path.exists(log_path):
            with open(log_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self._fieldnames)
                writer.writeheader()

    def log(self, **kwargs):
        """Append a deployment record."""
        record = {k: kwargs.get(k, None) for k in self._fieldnames}
        record["timestamp"] = datetime.now().isoformat()

        with open(self.log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._fieldnames)
            writer.writerow(record)

    def load_all(self):
        """Load all logged experiences as list of dicts."""
        if not os.path.exists(self.log_path):
            return []
        import pandas as pd
        df = pd.read_csv(self.log_path)
        return df.to_dict("records")

    def summary(self):
        """Print summary statistics of logged experiences."""
        records = self.load_all()
        if not records:
            return "No deployment experiences logged yet."

        import pandas as pd
        df = pd.DataFrame(records)
        n = len(df)
        avg_speedup = df["speedup"].mean() if "speedup" in df else 0
        fallback_rate = df["used_fallback"].mean() if "used_fallback" in df else 0
        avg_entropy = df["policy_entropy"].mean() if "policy_entropy" in df else 0

        return (
            f"Deployment experiences: {n}\n"
            f"Average speedup: {avg_speedup:.3f}x\n"
            f"Fallback rate: {fallback_rate*100:.1f}%\n"
            f"Average policy entropy: {avg_entropy:.3f}"
        )


# =========================================================
# Confidence Estimator
# =========================================================

class ConfidenceEstimator:
    """
    Estimates agent confidence using policy entropy.
    Falls back to a safe default when the agent is uncertain.

    Low entropy → high confidence (concentrated distribution)
    High entropy → low confidence (uniform/uncertain distribution)
    """

    def __init__(self, n_actions, entropy_threshold=None, fallback_action="O2"):
        self.n_actions = n_actions
        self.fallback_action = fallback_action

        # Max entropy for uniform distribution over n_actions
        self.max_entropy = math.log(n_actions)

        # Threshold: default to 70% of max entropy
        if entropy_threshold is None:
            self.entropy_threshold = 0.7 * self.max_entropy
        else:
            self.entropy_threshold = entropy_threshold

    def compute_entropy(self, logits):
        """Compute entropy from action logits."""
        dist = Categorical(logits=logits.squeeze(0))
        return dist.entropy().item()

    def compute_confidence(self, logits):
        """Confidence score in [0, 1]. 1 = fully confident, 0 = maximally uncertain."""
        entropy = self.compute_entropy(logits)
        confidence = 1.0 - (entropy / self.max_entropy)
        return max(0.0, min(1.0, confidence))

    def should_fallback(self, logits):
        """Return True if the agent is too uncertain and should use fallback."""
        entropy = self.compute_entropy(logits)
        return entropy > self.entropy_threshold

    def get_action_with_fallback(self, agent, graph_data, fallback_idx=None):
        """
        Select action with confidence-based fallback.
        Returns: (action_idx, confidence, used_fallback, entropy)
        """
        with torch.no_grad():
            logits, value, embedding = agent.policy_net(graph_data)

        entropy = self.compute_entropy(logits)
        confidence = self.compute_confidence(logits)

        if self.should_fallback(logits):
            # Use fallback (e.g., stop immediately or a known-good sequence)
            action = fallback_idx if fallback_idx is not None else (self.n_actions - 1)  # stop
            return action, confidence, True, entropy
        else:
            dist = Categorical(logits=logits.squeeze(0))
            action = dist.sample().item()
            return action, confidence, False, entropy


# =========================================================
# Persistent Experience Replay Buffer
# =========================================================

class PersistentReplayBuffer:
    """
    Experience replay buffer that persists to disk.
    Stores (program_path, pass_sequence, reward, speedup) tuples
    for continual learning from deployment data.
    """

    def __init__(self, buffer_path="logs/replay_buffer.json", max_size=10000):
        self.buffer_path = buffer_path
        self.max_size = max_size
        os.makedirs(os.path.dirname(buffer_path), exist_ok=True)
        self.buffer = self._load()

    def _load(self):
        """Load buffer from disk."""
        if os.path.exists(self.buffer_path):
            try:
                with open(self.buffer_path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                return []
        return []

    def _save(self):
        """Persist buffer to disk."""
        with open(self.buffer_path, "w") as f:
            json.dump(self.buffer[-self.max_size:], f, indent=1)

    def add(self, program, passes, reward, speedup, ir_reduction_pct=0):
        """Add an experience to the buffer."""
        self.buffer.append({
            "program": program,
            "passes": passes,
            "reward": float(reward),
            "speedup": float(speedup),
            "ir_reduction_pct": float(ir_reduction_pct),
            "timestamp": datetime.now().isoformat(),
        })
        # Trim to max size
        if len(self.buffer) > self.max_size:
            self.buffer = self.buffer[-self.max_size:]
        self._save()

    def sample(self, n):
        """Sample n experiences (prioritized by reward)."""
        if not self.buffer:
            return []
        # Prioritized sampling: higher reward → higher prob
        rewards = np.array([e["reward"] for e in self.buffer])
        # Shift to positive, add small epsilon
        weights = rewards - rewards.min() + 0.1
        weights = weights / weights.sum()
        indices = np.random.choice(len(self.buffer), size=min(n, len(self.buffer)),
                                   replace=False, p=weights)
        return [self.buffer[i] for i in indices]

    def get_best_sequences(self, n=10):
        """Get top-n sequences by reward."""
        sorted_buf = sorted(self.buffer, key=lambda e: e["reward"], reverse=True)
        return sorted_buf[:n]

    def get_program_history(self, program_name):
        """Get all experiences for a specific program."""
        return [e for e in self.buffer if os.path.basename(e["program"]) == program_name]

    def __len__(self):
        return len(self.buffer)


# =========================================================
# Online Fine-tuner
# =========================================================

class OnlineFineTuner:
    """
    Periodically fine-tunes the agent on accumulated deployment data.
    Uses the persistent replay buffer + the multi-step environment
    to replay past experiences and update the agent.
    """

    def __init__(self, agent, env, replay_buffer,
                 finetune_interval=50,  # fine-tune every N deployments
                 finetune_epochs=3,     # epochs per fine-tune
                 finetune_programs=10): # programs to replay per fine-tune
        self.agent = agent
        self.env = env
        self.replay_buffer = replay_buffer
        self.finetune_interval = finetune_interval
        self.finetune_epochs = finetune_epochs
        self.finetune_programs = finetune_programs
        self.deployment_count = 0
        self.finetune_count = 0

    def record_deployment(self, program, passes, reward, speedup, ir_reduction_pct=0):
        """Record a deployment and trigger fine-tuning if needed."""
        self.replay_buffer.add(program, passes, reward, speedup, ir_reduction_pct)
        self.deployment_count += 1

        if self.deployment_count % self.finetune_interval == 0:
            self.finetune()

    def finetune(self):
        """Run a fine-tuning cycle using the best experiences from the replay buffer."""
        if len(self.replay_buffer) < self.finetune_programs:
            logger.info("Not enough experiences for fine-tuning yet")
            return

        best = self.replay_buffer.get_best_sequences(self.finetune_programs)
        logger.info(f"Fine-tuning on {len(best)} best experiences "
                     f"(avg reward: {np.mean([e['reward'] for e in best]):.3f})")

        for epoch in range(self.finetune_epochs):
            for exp in best:
                program = exp["program"]
                target_passes = exp["passes"]

                if not os.path.exists(program):
                    continue

                try:
                    graph_data = self.env.reset(program_path=program)
                except Exception:
                    continue

                # Replay the recorded pass sequence
                done = False
                for pass_name in target_passes:
                    if done:
                        break
                    from neuralc.rl.multistep_env import PASS_ACTIONS
                    if pass_name in PASS_ACTIONS:
                        action_idx = PASS_ACTIONS.index(pass_name)
                    else:
                        continue

                    action, log_prob, value = self.agent.select_action(graph_data)

                    # Use the recorded action, not the agent's choice
                    next_graph, reward, done, info = self.env.step(action_idx)
                    self.agent.rollout_buffer.push(
                        graph_data, action_idx, log_prob, value, reward, done
                    )
                    graph_data = next_graph

                # Apply stop if not already done
                if not done:
                    from neuralc.rl.multistep_env import PASS_ACTIONS
                    stop_idx = PASS_ACTIONS.index("stop")
                    action, log_prob, value = self.agent.select_action(graph_data)
                    _, reward, done, info = self.env.step(stop_idx)
                    self.agent.rollout_buffer.push(
                        graph_data, stop_idx, log_prob, value, reward, done
                    )

            # PPO update after replaying
            if len(self.agent.rollout_buffer) > 0:
                losses = self.agent.update()
                if losses:
                    logger.info(f"Fine-tune epoch {epoch+1}: "
                                f"loss={losses.get('total_loss', 0):.4f}")

        self.finetune_count += 1
        logger.info(f"Fine-tuning cycle {self.finetune_count} complete "
                     f"(total deployments: {self.deployment_count})")


# =========================================================
# Pass Sequence Knowledge Base
# =========================================================

class PassSequenceKB:
    """
    Maintains a knowledge base of known-good pass sequences per program category.
    Used as warm-start data and for fallback when the agent is uncertain.
    """

    # Curated canonical sequences for common patterns
    CANONICAL_SEQUENCES = {
        "loop_heavy": ["mem2reg", "simplifycfg", "licm", "loop-rotate",
                       "indvars", "loop-unroll", "instcombine", "gvn"],
        "function_heavy": ["mem2reg", "inline", "simplifycfg", "instcombine",
                           "sroa", "gvn", "dce"],
        "memory_heavy": ["mem2reg", "sroa", "instcombine", "gvn",
                         "dse", "memcpyopt", "simplifycfg"],
        "branch_heavy": ["mem2reg", "simplifycfg", "jump-threading",
                         "correlated-propagation", "instcombine", "adce"],
        "general": ["mem2reg", "simplifycfg", "instcombine", "reassociate",
                    "gvn", "dce", "licm", "loop-unroll"],
    }

    def __init__(self, kb_path="logs/pass_sequences_kb.json"):
        self.kb_path = kb_path
        os.makedirs(os.path.dirname(kb_path), exist_ok=True)
        self.kb = self._load()

    def _load(self):
        if os.path.exists(self.kb_path):
            try:
                with open(self.kb_path) as f:
                    return json.load(f)
            except (json.JSONDecodeError, IOError):
                pass
        return {"programs": {}, "categories": dict(self.CANONICAL_SEQUENCES)}

    def _save(self):
        with open(self.kb_path, "w") as f:
            json.dump(self.kb, f, indent=2)

    def record(self, program_name, passes, speedup, ir_reduction_pct):
        """Record a successful pass sequence for a program."""
        if program_name not in self.kb["programs"]:
            self.kb["programs"][program_name] = []

        self.kb["programs"][program_name].append({
            "passes": passes,
            "speedup": float(speedup),
            "ir_reduction_pct": float(ir_reduction_pct),
        })

        # Keep only top 5 per program
        self.kb["programs"][program_name].sort(
            key=lambda e: e["speedup"], reverse=True
        )
        self.kb["programs"][program_name] = self.kb["programs"][program_name][:5]
        self._save()

    def get_best_for_program(self, program_name):
        """Get the best known pass sequence for a program."""
        entries = self.kb["programs"].get(program_name, [])
        if entries:
            return entries[0]["passes"]
        return self.CANONICAL_SEQUENCES["general"]

    def get_canonical(self, category="general"):
        """Get a canonical pass sequence by category."""
        return self.kb["categories"].get(category, self.CANONICAL_SEQUENCES["general"])

    def classify_program(self, features):
        """Classify a program into a category based on its graph features."""
        if features.get("loop_depth", 0) > 1 or features.get("is_loop_header", 0):
            return "loop_heavy"
        if features.get("n_calls", 0) > 3:
            return "function_heavy"
        if features.get("n_memory", 0) > features.get("n_arithmetic", 0) * 2:
            return "memory_heavy"
        if features.get("n_branches", 0) > 3:
            return "branch_heavy"
        return "general"

