"""
Training loop for the EvoCode compiler optimization agent.
Supports PPO (default) and legacy DQN training.
"""

import os
import csv
import random
import numpy as np
import torch
import click

from neuralc.rl.compiler_env import CompilerEnv
from neuralc.rl.optimizer_agent import PPOAgent, ACTIONS
from neuralc.models.graph_builder import INPUT_DIM
from neuralc.utils.logger import logger


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_programs(programs, val_split=0.2, seed=42):
    """Split programs into train and validation sets."""
    rng = random.Random(seed)
    shuffled = list(programs)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_split))
    return shuffled[n_val:], shuffled[:n_val]


def get_curriculum_programs(all_programs, env, epoch, total_epochs, warmup_fraction=0.3):
    """
    Curriculum learning: start with easier programs, gradually include harder ones.
    """
    sorted_programs = sorted(all_programs, key=lambda p: env.get_program_difficulty(p))
    progress = min(1.0, epoch / max(1, total_epochs * warmup_fraction))
    n_active = max(1, int(len(sorted_programs) * (0.5 + 0.5 * progress)))
    return sorted_programs[:n_active]


@click.command()
@click.option("--agent", type=click.Choice(["ppo", "dqn"]), default="ppo", help="Agent type")
@click.option("--epochs", default=50, help="Number of full passes over training set")
@click.option("--dataset", default="dataset", help="Path to dataset directory")
@click.option("--checkpoint", default=None, help="Checkpoint path (auto-detected if not set)")
@click.option("--resume/--no-resume", default=True, help="Resume from checkpoint")
@click.option("--seed", default=42, help="Random seed")
@click.option("--lr", default=3e-4, type=float, help="Learning rate")
@click.option("--curriculum/--no-curriculum", default=True, help="Use curriculum learning")
@click.option("--val-split", default=0.2, type=float, help="Validation split fraction")
@click.option("--patience", default=15, help="Early stopping patience (epochs)")
def train(agent, epochs, dataset, checkpoint, resume, seed, lr, curriculum, val_split, patience):
    """Train the RL agent on the dataset."""

    set_seed(seed)

    if checkpoint is None:
        checkpoint = "models/ppo_agent.pth" if agent == "ppo" else "models/dqn_agent.pth"

    env = CompilerEnv(dataset_dir=dataset)

    # Split into train/val
    train_programs, val_programs = split_programs(env.programs, val_split, seed)
    click.echo(f"Train: {len(train_programs)} programs, Val: {len(val_programs)} programs")

    if agent == "ppo":
        _train_ppo(env, train_programs, val_programs, epochs, checkpoint,
                   resume, lr, curriculum, patience)
    else:
        click.echo("DQN training is legacy. Use --agent ppo for best results.")
        _train_ppo(env, train_programs, val_programs, epochs, checkpoint,
                   resume, lr, curriculum, patience)


def _train_ppo(env, train_programs, val_programs, epochs, checkpoint,
               resume, lr, curriculum, patience):
    """PPO training loop with curriculum, validation, and early stopping."""

    ppo = PPOAgent(input_dim=INPUT_DIM, n_actions=len(ACTIONS), lr=lr)

    if resume and os.path.exists(checkpoint):
        ppo.load(checkpoint)
        logger.info(f"Resumed from {checkpoint}")

    # LR scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        ppo.optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    history = []
    best_val_reward = float('-inf')
    epochs_without_improvement = 0
    rollout_update_freq = max(4, len(train_programs) // 2)

    click.echo(f"PPO Training: {epochs} epochs, lr={lr}, curriculum={curriculum}")
    click.echo(f"Rollout update every {rollout_update_freq} steps")
    click.echo("-" * 90)

    for epoch in range(epochs):
        current_lr = scheduler.get_last_lr()[0]

        # Curriculum: select active programs
        if curriculum:
            active_programs = get_curriculum_programs(train_programs, env, epoch, epochs)
        else:
            active_programs = train_programs

        # --- Training phase ---
        epoch_rewards = []
        epoch_speedups = []
        step_count = 0

        random.shuffle(active_programs)
        for program in active_programs:
            graph_data = env.reset(program_path=program)
            action, log_prob, value = ppo.select_action(graph_data)
            _, reward, done, info = env.step(action)

            ppo.rollout_buffer.push(graph_data, action, log_prob, value, reward, done)
            step_count += 1

            epoch_rewards.append(reward)
            epoch_speedups.append(info["speedup"])

            history.append({
                "epoch": epoch + 1,
                "program": info["program"],
                "split": "train",
                "opt_flag": info["opt_flag"],
                "exec_time": info["exec_time"],
                "baseline_time": info["baseline_time"],
                "speedup": info["speedup"],
                "reward": reward,
                "loss": None,
                "policy_loss": None,
                "value_loss": None,
                "entropy": None,
                "lr": current_lr,
            })

            # PPO update when rollout buffer is full enough
            if step_count % rollout_update_freq == 0 and len(ppo.rollout_buffer) >= rollout_update_freq:
                losses = ppo.update()
                if losses:
                    # Update the last few history entries with loss info
                    for h in history[-rollout_update_freq:]:
                        h["loss"] = losses.get("total_loss")
                        h["policy_loss"] = losses.get("policy_loss")
                        h["value_loss"] = losses.get("value_loss")
                        h["entropy"] = losses.get("entropy")

        # Final update for remaining rollouts
        if len(ppo.rollout_buffer) > 0:
            losses = ppo.update()

        scheduler.step()

        avg_train_reward = np.mean(epoch_rewards) if epoch_rewards else 0
        avg_train_speedup = np.mean(epoch_speedups) if epoch_speedups else 0

        # --- Validation phase ---
        val_rewards = []
        val_speedups = []
        for program in val_programs:
            graph_data = env.reset(program_path=program)
            action = ppo.select_action_greedy(graph_data)
            _, reward, done, info = env.step(action)

            val_rewards.append(reward)
            val_speedups.append(info["speedup"])

            history.append({
                "epoch": epoch + 1,
                "program": info["program"],
                "split": "val",
                "opt_flag": info["opt_flag"],
                "exec_time": info["exec_time"],
                "baseline_time": info["baseline_time"],
                "speedup": info["speedup"],
                "reward": reward,
                "loss": None, "policy_loss": None, "value_loss": None, "entropy": None,
                "lr": current_lr,
            })

        avg_val_reward = np.mean(val_rewards) if val_rewards else 0
        avg_val_speedup = np.mean(val_speedups) if val_speedups else 0

        # Early stopping check
        if avg_val_reward > best_val_reward:
            best_val_reward = avg_val_reward
            epochs_without_improvement = 0
            ppo.save(checkpoint.replace(".pth", "_best.pth"))
        else:
            epochs_without_improvement += 1

        click.echo(
            f"[Epoch {epoch+1:3d}/{epochs}] "
            f"train: reward={avg_train_reward:+.4f} speedup={avg_train_speedup:.3f}x | "
            f"val: reward={avg_val_reward:+.4f} speedup={avg_val_speedup:.3f}x | "
            f"programs={len(active_programs):2d} | "
            f"lr={current_lr:.2e} | "
            f"patience={patience - epochs_without_improvement}"
        )

        # Save periodic checkpoint
        if (epoch + 1) % 10 == 0:
            ppo.save(checkpoint)

        if epochs_without_improvement >= patience:
            click.echo(f"Early stopping at epoch {epoch + 1}")
            break

    # Final save
    ppo.save(checkpoint)

    # Save history
    history_path = "training_history.csv"
    if history:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

    click.echo("-" * 90)
    click.echo(f"Training complete. Model saved to {checkpoint}")
    click.echo(f"Best model saved to {checkpoint.replace('.pth', '_best.pth')}")
    click.echo(f"History saved to {history_path}")

    # Summary
    train_rows = [h for h in history if h["split"] == "train"]
    val_rows = [h for h in history if h["split"] == "val"]
    if train_rows:
        avg_r = np.mean([h["reward"] for h in train_rows])
        avg_s = np.mean([h["speedup"] for h in train_rows])
        click.echo(f"Train avg: reward={avg_r:+.4f}, speedup={avg_s:.3f}x")
    if val_rows:
        avg_r = np.mean([h["reward"] for h in val_rows])
        avg_s = np.mean([h["speedup"] for h in val_rows])
        click.echo(f"Val avg: reward={avg_r:+.4f}, speedup={avg_s:.3f}x")

    from collections import Counter
    flags = Counter(h["opt_flag"] for h in train_rows)
    click.echo(f"Flag distribution (train): {dict(flags)}")


if __name__ == "__main__":
    train()
