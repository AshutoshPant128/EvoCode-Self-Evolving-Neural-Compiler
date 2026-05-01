"""
Deploy-and-learn pipeline: the self-evolving entry point.

When the agent optimizes a new program:
1. Check confidence → fallback to canonical sequence if uncertain
2. Apply the chosen pass sequence
3. Benchmark the result
4. Log the experience
5. Trigger online fine-tuning if enough new data accumulated

Usage:
    python deploy_and_learn.py program.c
    python deploy_and_learn.py --batch dataset/
    python deploy_and_learn.py --stats
    python deploy_and_learn.py --finetune
"""

import os
import sys
import glob
import click

import torch
import numpy as np

from neuralc.compiler.llvm_driver import compile_c, compile_ir_to_binary
from neuralc.benchmark.metrics import measure_execution_time
from neuralc.models.graph_builder import INPUT_DIM
from neuralc.rl.multistep_env import MultiStepCompilerEnv, PASS_ACTIONS, N_ACTIONS
from neuralc.rl.optimizer_agent import PPOAgent
from neuralc.evolution import (
    ExperienceLogger,
    ConfidenceEstimator,
    PersistentReplayBuffer,
    OnlineFineTuner,
    PassSequenceKB,
)
from neuralc.evolution.curiosity import CuriosityDrivenPPO
from neuralc.utils.logger import logger


MULTISTEP_BEST = "models/ppo_multistep_best.pth"
MULTISTEP_MODEL = "models/ppo_multistep.pth"


def _load_agent():
    """Load the best available multi-step agent."""
    for path in [MULTISTEP_BEST, MULTISTEP_MODEL]:
        if os.path.exists(path):
            agent = PPOAgent(input_dim=INPUT_DIM, n_actions=N_ACTIONS)
            try:
                agent.load(path)
                logger.info(f"Loaded model: {path}")
                return agent, path
            except Exception as e:
                logger.warning(f"Failed to load {path}: {e}")
    return None, None


def deploy_optimize(source_path, agent, env, experience_logger,
                    confidence_estimator, kb, curiosity_ppo=None,
                    verbose=True):
    """
    Optimize a single C program with the self-evolving pipeline.
    Returns: dict with results
    """
    program_name = os.path.basename(source_path)

    # Reset env
    try:
        graph_data = env.reset(program_path=source_path)
    except Exception as e:
        if verbose:
            click.echo(f"  Error processing {program_name}: {e}")
        return None

    # Check confidence on initial state
    with torch.no_grad():
        logits, _, embedding = agent.policy_net(graph_data)

    entropy = confidence_estimator.compute_entropy(logits)
    confidence = confidence_estimator.compute_confidence(logits)
    use_fallback = confidence_estimator.should_fallback(logits)

    if verbose:
        click.echo(f"  Confidence: {confidence:.2f} (entropy: {entropy:.3f})")

    applied_passes = []
    done = False
    total_reward = 0.0

    if use_fallback:
        # Use knowledge base canonical sequence
        canonical = kb.get_best_for_program(program_name)
        if verbose:
            click.echo(f"  Low confidence → using KB sequence: {', '.join(canonical[:5])}...")

        for pass_name in canonical:
            if done:
                break
            if pass_name in PASS_ACTIONS:
                action_idx = PASS_ACTIONS.index(pass_name)
                graph_data, reward, done, info = env.step(action_idx)
                total_reward += reward

        # Stop
        if not done:
            stop_idx = PASS_ACTIONS.index("stop")
            graph_data, reward, done, info = env.step(stop_idx)
            total_reward += reward
    else:
        # Use the agent's policy
        if verbose:
            click.echo(f"  Using agent policy...")

        if curiosity_ppo:
            curiosity_ppo.reset_episode()

        step = 0
        while not done:
            if curiosity_ppo:
                action, log_prob, value, emb, intrinsic = curiosity_ppo.select_action_with_curiosity(graph_data)
            else:
                action = agent.select_action_greedy(graph_data)

            graph_data, reward, done, info = env.step(action)
            total_reward += reward
            step += 1

            pass_applied = info["pass"]
            if pass_applied != "stop" and verbose:
                click.echo(f"    Step {step}: {pass_applied} "
                           f"(IR: {info['ir_count']})")

    # Get final info
    info = info if 'info' in dir() else {}
    applied_passes = info.get("applied_passes", [])
    speedup = info.get("speedup", 1.0)
    ir_reduction = info.get("ir_reduction_pct", 0)
    exec_time = info.get("exec_time")
    baseline_time = info.get("baseline_time")

    # Log the experience
    experience_logger.log(
        program=program_name,
        program_hash=str(hash(source_path)),
        mode="agent" if not use_fallback else "fallback",
        passes_applied=",".join(applied_passes),
        n_passes=len(applied_passes),
        ir_reduction_pct=ir_reduction,
        baseline_time=baseline_time,
        optimized_time=exec_time,
        speedup=speedup,
        policy_entropy=entropy,
        confidence=confidence,
        used_fallback=use_fallback,
    )

    # Record in knowledge base if it was good
    if speedup > 1.05:  # only record if notably better
        kb.record(program_name, applied_passes, speedup, ir_reduction)

    if verbose:
        click.echo(f"  Result: {len(applied_passes)} passes, "
                   f"IR↓={ir_reduction:.1f}%, "
                   f"speedup={speedup:.3f}x "
                   f"{'[FALLBACK]' if use_fallback else ''}")

    return {
        "program": program_name,
        "passes": applied_passes,
        "speedup": speedup,
        "ir_reduction_pct": ir_reduction,
        "confidence": confidence,
        "used_fallback": use_fallback,
        "reward": total_reward,
    }


@click.command()
@click.argument("source", required=False)
@click.option("--batch", default=None, help="Process all .c files in directory")
@click.option("--max-steps", default=15, help="Max passes per program")
@click.option("--stats", is_flag=True, help="Show deployment statistics")
@click.option("--finetune", is_flag=True, help="Force a fine-tuning cycle")
@click.option("--curiosity/--no-curiosity", default=True, help="Use curiosity-driven exploration")
@click.option("--confidence-threshold", default=None, type=float, help="Entropy fallback threshold")
def main(source, batch, max_steps, stats, finetune, curiosity, confidence_threshold):
    """Self-evolving compiler optimization pipeline."""

    # Initialize components
    exp_logger = ExperienceLogger()
    kb = PassSequenceKB()
    replay_buffer = PersistentReplayBuffer()

    if stats:
        click.echo("=" * 60)
        click.echo("EvoCode Deployment Statistics")
        click.echo("=" * 60)
        click.echo(exp_logger.summary())
        click.echo(f"\nReplay buffer size: {len(replay_buffer)}")
        best = replay_buffer.get_best_sequences(5)
        if best:
            click.echo("\nTop 5 pass sequences:")
            for i, exp in enumerate(best):
                click.echo(f"  {i+1}. speedup={exp['speedup']:.3f}x "
                           f"IR↓={exp['ir_reduction_pct']:.1f}% "
                           f"passes={','.join(exp['passes'][:5])}")
        return

    # Load agent
    agent, model_path = _load_agent()
    if agent is None:
        click.echo("No trained multi-step model found.")
        click.echo("Train one first: python train_multistep.py")
        click.echo("Or use: python -m neuralc.cli optimize-passes <file>")
        return

    env = MultiStepCompilerEnv(max_steps=max_steps)
    confidence_est = ConfidenceEstimator(
        N_ACTIONS, entropy_threshold=confidence_threshold
    )

    # Curiosity module
    curiosity_ppo = None
    if curiosity:
        curiosity_ppo = CuriosityDrivenPPO(
            agent, N_ACTIONS, embedding_dim=32
        )

    # Online fine-tuner
    finetuner = OnlineFineTuner(agent, env, replay_buffer)

    if finetune:
        click.echo("Forcing fine-tuning cycle...")
        finetuner.finetune()
        agent.save(model_path)
        click.echo(f"Model saved to {model_path}")
        env.close()
        return

    # Process programs
    programs = []
    if batch:
        programs = sorted(glob.glob(os.path.join(batch, "**", "*.c"), recursive=True))
        click.echo(f"Batch processing {len(programs)} programs from {batch}")
    elif source:
        programs = [source]
    else:
        click.echo("Provide a source file or --batch directory. Use --help for options.")
        env.close()
        return

    click.echo(f"EvoCode Self-Evolving Optimization")
    click.echo(f"Model: {model_path}")
    click.echo(f"Curiosity: {'ON' if curiosity else 'OFF'}")
    click.echo("=" * 60)

    results = []
    for prog in programs:
        click.echo(f"\n[{os.path.basename(prog)}]")
        result = deploy_optimize(
            prog, agent, env, exp_logger,
            confidence_est, kb, curiosity_ppo
        )
        if result:
            results.append(result)
            finetuner.record_deployment(
                prog, result["passes"], result["reward"],
                result["speedup"], result["ir_reduction_pct"]
            )

    # Summary
    if results:
        click.echo("\n" + "=" * 60)
        speedups = [r["speedup"] for r in results]
        fallbacks = sum(1 for r in results if r["used_fallback"])
        click.echo(f"Processed: {len(results)} programs")
        click.echo(f"Avg speedup: {np.mean(speedups):.3f}x")
        click.echo(f"Fallback rate: {fallbacks}/{len(results)} "
                   f"({100*fallbacks/len(results):.0f}%)")
        click.echo(f"Avg confidence: {np.mean([r['confidence'] for r in results]):.2f}")

        if curiosity_ppo:
            stats = curiosity_ppo.get_exploration_stats()
            click.echo(f"Exploration coverage: "
                       f"{stats['count_stats'].get('unique_pairs', 0)} unique pairs")

    # Save model if fine-tuning happened
    if finetuner.finetune_count > 0:
        agent.save(model_path)
        click.echo(f"\nModel updated and saved to {model_path}")

    env.close()


if __name__ == "__main__":
    main()

