"""
Dataset benchmark runner.
Compiles each program with all optimization levels and the trained agent's choice.
Outputs comprehensive comparison with statistical analysis.
"""

import os
import csv
import glob
import click

from neuralc.compiler.llvm_driver import compile_c, generate_llvm_ir
from neuralc.benchmark.metrics import measure_execution_time, compute_speedup, confidence_interval
from neuralc.analysis.cfg import extract_basic_blocks, extract_edges, export_cfg
from neuralc.models.graph_builder import load_graph, INPUT_DIM
from neuralc.rl.optimizer_agent import PPOAgent, ACTIONS, choose_optimization


DATASET_DIR = "dataset"
PPO_MODEL_PATH = "models/ppo_agent_best.pth"
PPO_FALLBACK = "models/ppo_agent.pth"


def load_agent():
    """Load the best available agent."""
    for path in [PPO_MODEL_PATH, PPO_FALLBACK]:
        if os.path.exists(path):
            agent = PPOAgent(input_dim=INPUT_DIM, n_actions=len(ACTIONS))
            agent.load(path)
            return agent, path
    return None, None


def benchmark_program(source_path, agent=None):
    """Benchmark a single program with all flags and the agent's choice."""
    result = {"program": os.path.basename(source_path)}

    # Measure each optimization level
    for flag in ACTIONS:
        try:
            compile_c(source_path, "a.out", flag)
            t = measure_execution_time("./a.out")
            result[flag] = t
        except Exception:
            result[flag] = None

    # Get agent's choice
    if agent is not None:
        try:
            generate_llvm_ir(source_path, "output.ll")
            blocks = extract_basic_blocks("output.ll")
            edges = extract_edges(blocks)
            export_cfg(blocks, edges)
            graph_data = load_graph()
            agent_flag = choose_optimization(graph_data=graph_data, agent=agent)
        except Exception:
            agent_flag = choose_optimization()
    else:
        agent_flag = choose_optimization()

    result["agent_flag"] = agent_flag
    result["agent_time"] = result.get(agent_flag)

    # Find best flag
    times = {f: result[f] for f in ACTIONS if result[f] is not None}
    if times:
        best_flag = min(times, key=times.get)
        result["best_flag"] = best_flag
        result["best_time"] = times[best_flag]
    else:
        result["best_flag"] = "N/A"
        result["best_time"] = None

    # Compute speedup vs O0
    o0_time = result.get("-O0")
    if o0_time and result["agent_time"]:
        result["agent_speedup"] = compute_speedup(o0_time, result["agent_time"])
    else:
        result["agent_speedup"] = None

    return result


@click.command()
@click.option("--dataset", default=DATASET_DIR, help="Dataset directory")
@click.option("--output", default="results.csv", help="Output CSV path")
@click.option("--plots/--no-plots", default=False, help="Generate evaluation plots")
@click.option("--stats/--no-stats", default=True, help="Show statistical analysis")
def main(dataset, output, plots, stats):
    """Run comprehensive benchmarks on the dataset."""

    programs = sorted(glob.glob(os.path.join(dataset, "**", "*.c"), recursive=True))
    if not programs:
        click.echo(f"No .c files found in {dataset}")
        return

    agent, model_path = load_agent()
    if agent:
        click.echo(f"Using trained model: {model_path}")
    else:
        click.echo("No trained model found, agent uses random selection")

    click.echo(f"Benchmarking {len(programs)} programs...")
    click.echo("-" * 100)

    header = (f"{'Program':25s} | {'O0':>8s} | {'O1':>8s} | {'O2':>8s} | {'O3':>8s} "
              f"| {'Agent':>5s} | {'Speedup':>7s} | {'Best':>5s}")
    click.echo(header)
    click.echo("-" * 100)

    results = []
    for path in programs:
        result = benchmark_program(path, agent)
        results.append(result)

        def fmt_time(t):
            return f"{t:.4f}s" if t is not None else "   N/A"

        speedup_str = f"{result['agent_speedup']:.2f}x" if result['agent_speedup'] else "  N/A"

        click.echo(
            f"{result['program']:25s} | "
            f"{fmt_time(result['-O0']):>8s} | "
            f"{fmt_time(result['-O1']):>8s} | "
            f"{fmt_time(result['-O2']):>8s} | "
            f"{fmt_time(result['-O3']):>8s} | "
            f"{result['agent_flag']:>5s} | "
            f"{speedup_str:>7s} | "
            f"{result['best_flag']:>5s}"
        )

    click.echo("-" * 100)

    # Write CSV
    fieldnames = ["program", "-O0", "-O1", "-O2", "-O3",
                  "agent_flag", "agent_time", "agent_speedup",
                  "best_flag", "best_time"]
    with open(output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    click.echo(f"\nResults saved to {output}")

    # Summary
    speedups = [r["agent_speedup"] for r in results if r["agent_speedup"] is not None]
    if speedups:
        avg = sum(speedups) / len(speedups)
        correct = sum(1 for r in results if r["agent_flag"] == r["best_flag"])
        mean, ci_lo, ci_hi = confidence_interval(speedups)
        click.echo(f"Average agent speedup: {avg:.3f}x (95% CI: [{ci_lo:.3f}, {ci_hi:.3f}])")
        click.echo(f"Optimal flag chosen: {correct}/{len(results)} ({100*correct/len(results):.0f}%)")

    # Statistical analysis
    if stats and speedups:
        from neuralc.benchmark.metrics import paired_ttest, wilcoxon_test
        import numpy as np

        agent_speedups = np.array([r["agent_speedup"] or 1.0 for r in results])
        o0_times = np.array([r["-O0"] or 1e-6 for r in results])

        click.echo("\nStatistical Comparison:")
        for baseline in ["-O2", "-O3"]:
            base_speedups = np.array([
                o0_times[i] / r[baseline] if r[baseline] else 1.0
                for i, r in enumerate(results)
            ])
            t_stat, t_p = paired_ttest(agent_speedups, base_speedups)
            click.echo(f"  Agent vs {baseline}: t={t_stat:.3f}, p={t_p:.4f}"
                       f" {'*' if t_p < 0.05 else ''}")

    # Generate plots
    if plots:
        from neuralc.evaluation.evaluate import EvaluationSuite
        suite = EvaluationSuite(results_csv=output)
        suite.plot_speedup_bar_chart()
        suite.plot_speedup_histogram()
        click.echo("Plots generated in evaluation_output/")


if __name__ == "__main__":
    main()
