"""
Multi-step training loop for the EvoCode compiler pass-sequence optimizer.

The agent learns to select sequences of individual LLVM opt passes,
receiving per-step IR reduction shaping rewards and a terminal runtime
speedup bonus.
"""

import os
import csv
import random
import numpy as np
import torch
import click

from neuralc.rl.multistep_env import MultiStepCompilerEnv, PASS_ACTIONS, N_ACTIONS
from neuralc.rl.optimizer_agent import PPOAgent
from neuralc.models.graph_builder import INPUT_DIM
from neuralc.utils.logger import logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def split_programs(programs, val_split=0.2, seed=42):
    rng = random.Random(seed)
    shuffled = list(programs)
    rng.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_split))
    return shuffled[n_val:], shuffled[:n_val]


def get_curriculum_programs(all_programs, env, epoch, total_epochs, warmup_fraction=0.3):
    sorted_programs = sorted(all_programs, key=lambda p: env.get_program_difficulty(p))
    progress = min(1.0, epoch / max(1, total_epochs * warmup_fraction))
    n_active = max(1, int(len(sorted_programs) * (0.5 + 0.5 * progress)))
    return sorted_programs[:n_active]


@click.command()
@click.option("--epochs", default=100, help="Number of training epochs")
@click.option("--dataset", default="dataset", help="Dataset directory")
@click.option("--checkpoint", default="models/ppo_multistep.pth", help="Model save path")
@click.option("--resume/--no-resume", default=True, help="Resume from checkpoint")
@click.option("--seed", default=42, help="Random seed")
@click.option("--lr", default=3e-4, type=float, help="Learning rate")
@click.option("--max-steps", default=15, help="Max passes per episode")
@click.option("--curriculum/--no-curriculum", default=True, help="Curriculum learning")
@click.option("--val-split", default=0.2, type=float, help="Validation split")
@click.option("--patience", default=20, help="Early stopping patience")
@click.option("--shaping-weight", default=0.3, type=float, help="IR reduction reward weight")
@click.option("--terminal-weight", default=1.0, type=float, help="Runtime speedup reward weight")
@click.option("--curiosity/--no-curiosity", default=False, help="Enable curiosity-driven exploration")
@click.option("--curiosity-beta", default=0.1, type=float, help="Curiosity count bonus scale")
def train_multistep(epochs, dataset, checkpoint, resume, seed, lr, max_steps,
                    curriculum, val_split, patience, shaping_weight, terminal_weight,
                    curiosity, curiosity_beta):
    """Train the multi-step pass-sequence optimizer."""

    set_seed(seed)

    env = MultiStepCompilerEnv(
        dataset_dir=dataset,
        max_steps=max_steps,
        shaping_weight=shaping_weight,
        terminal_weight=terminal_weight,
    )

    train_programs, val_programs = split_programs(env.programs, val_split, seed)
    click.echo(f"Train: {len(train_programs)} programs, Val: {len(val_programs)} programs")
    click.echo(f"Action space: {N_ACTIONS} actions ({N_ACTIONS - 1} passes + stop)")
    click.echo(f"Max steps per episode: {max_steps}")

    # Create agent with expanded action space
    ppo = PPOAgent(input_dim=INPUT_DIM, n_actions=N_ACTIONS, lr=lr)

    if resume and os.path.exists(checkpoint):
        try:
            ppo.load(checkpoint)
            logger.info(f"Resumed from {checkpoint}")
        except Exception as e:
            logger.warning(f"Could not resume from {checkpoint}: {e}")

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        ppo.optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    history = []
    best_val_reward = float('-inf')
    epochs_without_improvement = 0

    # Update PPO after accumulating this many transitions
    rollout_update_freq = max(32, len(train_programs) * 3)

    click.echo(f"\nMulti-Step PPO Training: {epochs} epochs, lr={lr}")
    click.echo(f"Shaping weight={shaping_weight}, Terminal weight={terminal_weight}")
    click.echo(f"Rollout update every {rollout_update_freq} transitions")
    if curiosity:
        click.echo(f"Curiosity: ON (beta={curiosity_beta})")
    click.echo("=" * 100)

    # Initialize curiosity module
    curiosity_ppo = None
    if curiosity:
        from neuralc.evolution.curiosity import CuriosityDrivenPPO
        curiosity_ppo = CuriosityDrivenPPO(
            ppo, N_ACTIONS, embedding_dim=32, count_beta=curiosity_beta
        )

    for epoch in range(epochs):
        current_lr = scheduler.get_last_lr()[0]

        if curriculum:
            active_programs = get_curriculum_programs(train_programs, env, epoch, epochs)
        else:
            active_programs = train_programs

        # --- Training phase ---
        epoch_rewards = []
        epoch_speedups = []
        epoch_n_passes = []
        epoch_ir_reductions = []
        transition_count = 0

        random.shuffle(active_programs)
        for program in active_programs:
            graph_data = env.reset(program_path=program)
            episode_reward = 0.0
            done = False

            if curiosity_ppo:
                curiosity_ppo.reset_episode()

            while not done:
                if curiosity_ppo:
                    action, log_prob, value, emb, intrinsic = curiosity_ppo.select_action_with_curiosity(graph_data)
                else:
                    action, log_prob, value = ppo.select_action(graph_data)
                    intrinsic = 0.0

                next_graph, reward, done, info = env.step(action)

                # Augment reward with curiosity bonus
                augmented_reward = reward + intrinsic

                ppo.rollout_buffer.push(graph_data, action, log_prob, value, augmented_reward, done)
                transition_count += 1
                episode_reward += reward  # track extrinsic only
                graph_data = next_graph

                # PPO update when buffer is full enough
                if transition_count % rollout_update_freq == 0 and len(ppo.rollout_buffer) >= rollout_update_freq:
                    losses = ppo.update()

            # Episode finished
            epoch_rewards.append(episode_reward)
            epoch_speedups.append(info.get("speedup", 1.0))
            epoch_n_passes.append(info.get("n_passes", 0))
            epoch_ir_reductions.append(info.get("ir_reduction_pct", 0))

            history.append({
                "epoch": epoch + 1,
                "program": info["program"],
                "split": "train",
                "n_passes": info.get("n_passes", 0),
                "passes": ",".join(info.get("applied_passes", [])),
                "ir_reduction_pct": info.get("ir_reduction_pct", 0),
                "speedup": info.get("speedup", 1.0),
                "reward": episode_reward,
                "exec_time": info.get("exec_time"),
                "baseline_time": info.get("baseline_time"),
                "done_reason": info.get("done_reason", ""),
                "lr": current_lr,
            })

        # Update remaining buffer
        if len(ppo.rollout_buffer) > 0:
            ppo.update()

        scheduler.step()

        avg_train_reward = np.mean(epoch_rewards) if epoch_rewards else 0
        avg_train_speedup = np.mean(epoch_speedups) if epoch_speedups else 1.0
        avg_n_passes = np.mean(epoch_n_passes) if epoch_n_passes else 0
        avg_ir_red = np.mean(epoch_ir_reductions) if epoch_ir_reductions else 0

        # --- Validation phase (greedy) ---
        val_rewards = []
        val_speedups = []
        val_n_passes = []
        val_ir_reductions = []

        for program in val_programs:
            graph_data = env.reset(program_path=program)
            episode_reward = 0.0
            done = False

            while not done:
                action = ppo.select_action_greedy(graph_data)
                graph_data, reward, done, info = env.step(action)
                episode_reward += reward

            val_rewards.append(episode_reward)
            val_speedups.append(info.get("speedup", 1.0))
            val_n_passes.append(info.get("n_passes", 0))
            val_ir_reductions.append(info.get("ir_reduction_pct", 0))

            history.append({
                "epoch": epoch + 1,
                "program": info["program"],
                "split": "val",
                "n_passes": info.get("n_passes", 0),
                "passes": ",".join(info.get("applied_passes", [])),
                "ir_reduction_pct": info.get("ir_reduction_pct", 0),
                "speedup": info.get("speedup", 1.0),
                "reward": episode_reward,
                "exec_time": info.get("exec_time"),
                "baseline_time": info.get("baseline_time"),
                "done_reason": info.get("done_reason", ""),
                "lr": current_lr,
            })

        avg_val_reward = np.mean(val_rewards) if val_rewards else 0
        avg_val_speedup = np.mean(val_speedups) if val_speedups else 1.0
        avg_val_passes = np.mean(val_n_passes) if val_n_passes else 0

        # Early stopping
        if avg_val_reward > best_val_reward:
            best_val_reward = avg_val_reward
            epochs_without_improvement = 0
            ppo.save(checkpoint.replace(".pth", "_best.pth"))
        else:
            epochs_without_improvement += 1

        click.echo(
            f"[Epoch {epoch+1:3d}/{epochs}] "
            f"train: R={avg_train_reward:+.3f} spd={avg_train_speedup:.2f}x "
            f"IR↓={avg_ir_red:.1f}% passes={avg_n_passes:.1f} | "
            f"val: R={avg_val_reward:+.3f} spd={avg_val_speedup:.2f}x "
            f"passes={avg_val_passes:.1f} | "
            f"progs={len(active_programs):2d} lr={current_lr:.1e} "
            f"pat={patience - epochs_without_improvement}"
        )

        if (epoch + 1) % 10 == 0:
            ppo.save(checkpoint)

        if epochs_without_improvement >= patience:
            click.echo(f"Early stopping at epoch {epoch + 1}")
            break

    # Final save
    ppo.save(checkpoint)

    # Save history
    history_path = "training_history_multistep.csv"
    if history:
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)

    click.echo("=" * 100)
    click.echo(f"Training complete. Model: {checkpoint}")
    click.echo(f"Best model: {checkpoint.replace('.pth', '_best.pth')}")
    click.echo(f"History: {history_path}")

    # Summary
    train_rows = [h for h in history if h["split"] == "train"]
    val_rows = [h for h in history if h["split"] == "val"]

    if train_rows:
        avg_r = np.mean([h["reward"] for h in train_rows])
        avg_s = np.mean([h["speedup"] for h in train_rows])
        avg_ir = np.mean([h["ir_reduction_pct"] for h in train_rows])
        avg_p = np.mean([h["n_passes"] for h in train_rows])
        click.echo(f"Train: reward={avg_r:+.3f}, speedup={avg_s:.2f}x, "
                    f"IR↓={avg_ir:.1f}%, passes={avg_p:.1f}")
    if val_rows:
        avg_r = np.mean([h["reward"] for h in val_rows])
        avg_s = np.mean([h["speedup"] for h in val_rows])
        avg_ir = np.mean([h["ir_reduction_pct"] for h in val_rows])
        click.echo(f"Val:   reward={avg_r:+.3f}, speedup={avg_s:.2f}x, IR↓={avg_ir:.1f}%")

    # Most common pass sequences
    from collections import Counter
    pass_seqs = Counter(h["passes"] for h in train_rows if h["passes"])
    click.echo(f"\nTop pass sequences:")
    for seq, count in pass_seqs.most_common(5):
        click.echo(f"  [{count:3d}x] {seq}")

    env.close()


if __name__ == "__main__":
    train_multistep()



