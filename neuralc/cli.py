import os
import click
from neuralc.compiler.llvm_driver import compile_c, generate_llvm_ir
from neuralc.benchmark.metrics import measure_execution_time
from neuralc.analysis.cfg import (
    extract_basic_blocks,
    extract_edges,
    export_cfg
)
from neuralc.rl.optimizer_agent import choose_optimization, PPOAgent, ACTIONS
from neuralc.models.graph_builder import load_graph, INPUT_DIM
from neuralc.utils.logger import logger


PPO_MODEL_PATH = "models/ppo_agent.pth"
PPO_BEST_PATH = "models/ppo_agent_best.pth"
DQN_MODEL_PATH = "models/dqn_agent.pth"
MULTISTEP_MODEL_PATH = "models/ppo_multistep.pth"
MULTISTEP_BEST_PATH = "models/ppo_multistep_best.pth"


def _load_agent():
    """Load the best available agent (PPO preferred)."""
    for path in [PPO_BEST_PATH, PPO_MODEL_PATH]:
        if os.path.exists(path):
            agent = PPOAgent(input_dim=INPUT_DIM, n_actions=len(ACTIONS))
            agent.load(path)
            return agent, path
    return None, None


def _load_multistep_agent():
    """Load the best available multi-step agent."""
    from neuralc.rl.multistep_env import N_ACTIONS as MS_N_ACTIONS
    for path in [MULTISTEP_BEST_PATH, MULTISTEP_MODEL_PATH]:
        if os.path.exists(path):
            agent = PPOAgent(input_dim=INPUT_DIM, n_actions=MS_N_ACTIONS)
            agent.load(path)
            return agent, path
    return None, None


@click.group()
def cli():
    """Self-Evolving Neural Compiler CLI"""
    pass


@cli.command()
@click.argument("source")
def baseline(source):
    """Compile and benchmark without optimization"""
    output = "a.out"
    compile_c(source, output, "-O0")
    t = measure_execution_time(f"./{output}")
    if t is None:
        click.echo("Baseline execution failed")
        return
    click.echo(f"Baseline execution time: {t:.6f} seconds")


@cli.command()
@click.argument("source")
def cfg(source):
    """Generate CFG and export as JSON with full analysis"""
    ir_file = "output.ll"
    generate_llvm_ir(source, ir_file)
    blocks = extract_basic_blocks(ir_file)
    edges = extract_edges(blocks)

    click.echo(f"Total Basic Blocks: {len(blocks)}")
    for block in blocks:
        click.echo(f"\nBlock: {block['label']}")
        for instr in block["instructions"][:3]:
            click.echo(f"  {instr}")

    click.echo("\nCFG Edges:")
    for src, dst in edges:
        click.echo(f"  {src} -> {dst}")

    export_cfg(blocks, edges)
    click.echo("\nCFG exported to cfg.json (v2 with loop/edge analysis)")

    try:
        from neuralc.analysis.visualize_cfg import visualize_cfg
        visualize_cfg()
        click.echo("CFG visualization saved to cfg_graph.png")
    except Exception as e:
        click.echo(f"CFG visualization failed: {e}")


@cli.command()
@click.argument("source")
def optimize(source):
    """Run compiler with learned optimization (PPO agent preferred)"""
    ir_file = "output.ll"
    generate_llvm_ir(source, ir_file)
    blocks = extract_basic_blocks(ir_file)
    edges = extract_edges(blocks)
    export_cfg(blocks, edges)

    agent, model_path = _load_agent()
    graph_data = None
    if agent is not None:
        graph_data = load_graph()
        click.echo(f"Using trained model: {model_path}")
    else:
        click.echo("No trained model found, using random selection")

    opt = choose_optimization(graph_data=graph_data, agent=agent)
    click.echo(f"Chosen optimization: {opt}")

    compile_c(source, "a.out", opt)
    runtime = measure_execution_time("./a.out")
    if runtime is None:
        click.echo("Execution failed")
        return
    click.echo(f"Execution time: {runtime:.6f} seconds")


@cli.command()
@click.option("--epochs", default=50, help="Number of training epochs")
@click.option("--dataset", default="dataset", help="Path to dataset directory")
@click.option("--agent", type=click.Choice(["ppo", "dqn"]), default="ppo")
@click.option("--seed", default=42, type=int)
def train(epochs, dataset, agent, seed):
    """Train the RL agent on the dataset (legacy flag-level)"""
    from train import train as run_training
    run_training(standalone_mode=False, args=[
        "--agent", agent,
        "--epochs", str(epochs),
        "--dataset", dataset,
        "--seed", str(seed),
    ])


@cli.command(name="train-multistep")
@click.option("--epochs", default=100, help="Number of training epochs")
@click.option("--dataset", default="dataset", help="Path to dataset directory")
@click.option("--seed", default=42, type=int)
@click.option("--max-steps", default=15, help="Max passes per episode")
@click.option("--lr", default=3e-4, type=float, help="Learning rate")
def train_ms(epochs, dataset, seed, max_steps, lr):
    """Train the multi-step pass-sequence optimizer"""
    from train_multistep import train_multistep
    train_multistep(standalone_mode=False, args=[
        "--epochs", str(epochs),
        "--dataset", dataset,
        "--seed", str(seed),
        "--max-steps", str(max_steps),
        "--lr", str(lr),
    ])


@cli.command(name="optimize-passes")
@click.argument("source")
@click.option("--max-steps", default=15, help="Max optimization passes")
def optimize_passes(source, max_steps):
    """Run multi-step pass-sequence optimization on a C file"""
    from neuralc.rl.multistep_env import MultiStepCompilerEnv, PASS_ACTIONS

    agent, model_path = _load_multistep_agent()
    if agent is None:
        click.echo("No trained multi-step model found. Run `train-multistep` first.")
        click.echo("Falling back to -O2...")
        compile_c(source, "a.out", "-O2")
        runtime = measure_execution_time("./a.out")
        if runtime:
            click.echo(f"Execution time (-O2): {runtime:.6f} seconds")
        return

    click.echo(f"Using multi-step model: {model_path}")

    env = MultiStepCompilerEnv(dataset_dir=".", max_steps=max_steps)

    # Baseline
    compile_c(source, "a.out", "-O0")
    baseline = measure_execution_time("./a.out")
    if baseline:
        click.echo(f"Baseline (-O0): {baseline:.6f} seconds")

    # Agent pass sequence
    graph_data = env.reset(program_path=source)
    done = False
    step = 0

    while not done:
        action = agent.select_action_greedy(graph_data)
        graph_data, reward, done, info = env.step(action)
        step += 1
        pass_name = info["pass"]
        if pass_name != "stop":
            click.echo(f"  Step {step}: {pass_name} (IR: {info['ir_count']} instrs)")

    click.echo(f"\nApplied {info['n_passes']} passes: {', '.join(info['applied_passes'])}")
    click.echo(f"IR reduction: {info['ir_reduction_pct']:.1f}%")

    if info.get("exec_time"):
        click.echo(f"Optimized time: {info['exec_time']:.6f} seconds")
        if baseline and baseline > 0:
            speedup = baseline / info["exec_time"]
            click.echo(f"Speedup: {speedup:.2f}x")

    env.close()


@cli.command()
def evaluate():
    """Run full evaluation with statistical analysis and plots"""
    try:
        from neuralc.evaluation.evaluate import EvaluationSuite
        suite = EvaluationSuite()
        suite.generate_report()
    except ImportError:
        click.echo("Evaluation module not available. Run training and benchmarks first.")
    except Exception as e:
        click.echo(f"Evaluation failed: {e}")


@cli.command()
@click.argument("source", required=False)
@click.option("--batch", default=None, help="Process all .c files in a directory")
@click.option("--stats", is_flag=True, help="Show deployment statistics")
@click.option("--finetune", is_flag=True, help="Force online fine-tuning")
@click.option("--curiosity/--no-curiosity", default=True, help="Curiosity-driven exploration")
def deploy(source, batch, stats, finetune, curiosity):
    """Self-evolving deploy-and-learn optimization"""
    from deploy_and_learn import main as deploy_main
    args = []
    if source:
        args.append(source)
    if batch:
        args.extend(["--batch", batch])
    if stats:
        args.append("--stats")
    if finetune:
        args.append("--finetune")
    if not curiosity:
        args.append("--no-curiosity")
    deploy_main(standalone_mode=False, args=args)


@cli.command(name="evolution-stats")
def evolution_stats():
    """Show self-evolution statistics and knowledge base"""
    from neuralc.evolution import ExperienceLogger, PersistentReplayBuffer, PassSequenceKB

    exp_logger = ExperienceLogger()
    replay = PersistentReplayBuffer()
    kb = PassSequenceKB()

    click.echo("=" * 60)
    click.echo("EvoCode Self-Evolution Status")
    click.echo("=" * 60)
    click.echo(exp_logger.summary())
    click.echo(f"\nReplay buffer: {len(replay)} experiences")

    best = replay.get_best_sequences(5)
    if best:
        click.echo("\nTop pass sequences discovered:")
        for i, exp in enumerate(best):
            passes_str = ", ".join(exp["passes"][:6])
            if len(exp["passes"]) > 6:
                passes_str += "..."
            click.echo(f"  {i+1}. speedup={exp['speedup']:.3f}x | {passes_str}")

    click.echo("\nKnowledge Base categories:")
    for cat, seq in kb.CANONICAL_SEQUENCES.items():
        click.echo(f"  {cat}: {', '.join(seq[:5])}...")

    programs_in_kb = len(kb.kb.get("programs", {}))
    click.echo(f"\nPrograms with learned sequences: {programs_in_kb}")


if __name__ == "__main__":
    cli()
