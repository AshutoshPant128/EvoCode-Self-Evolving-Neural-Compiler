"""
Research-grade evaluation suite for EvoCode.
Generates statistical analysis, comparison plots, and evaluation reports.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

from neuralc.benchmark.metrics import paired_ttest, wilcoxon_test, confidence_interval


class EvaluationSuite:
    """
    Comprehensive evaluation with statistical testing and publication-quality plots.
    """

    def __init__(self, results_csv="results.csv",
                 training_history_csv="training_history.csv",
                 output_dir="evaluation_output"):
        self.results_csv = results_csv
        self.training_history_csv = training_history_csv
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def plot_training_curves(self):
        """Plot training reward, loss, entropy, and LR curves."""
        if not os.path.exists(self.training_history_csv):
            print("No training history found.")
            return

        df = pd.read_csv(self.training_history_csv)
        train_df = df[df["split"] == "train"].copy()
        val_df = df[df["split"] == "val"].copy()

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("EvoCode PPO Training Curves", fontsize=14, fontweight='bold')

        # Reward curve
        ax = axes[0, 0]
        if not train_df.empty:
            epoch_reward = train_df.groupby("epoch")["reward"].mean()
            ax.plot(epoch_reward.index, epoch_reward.values, 'b-', label='Train', alpha=0.7)
        if not val_df.empty:
            epoch_reward = val_df.groupby("epoch")["reward"].mean()
            ax.plot(epoch_reward.index, epoch_reward.values, 'r-', label='Val', linewidth=2)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Reward")
        ax.set_title("Reward")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Loss curve
        ax = axes[0, 1]
        loss_data = train_df.dropna(subset=["loss"])
        if not loss_data.empty:
            epoch_loss = loss_data.groupby("epoch")["loss"].mean()
            ax.plot(epoch_loss.index, epoch_loss.values, 'g-')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("Total Loss")
        ax.grid(True, alpha=0.3)

        # Entropy curve
        ax = axes[1, 0]
        entropy_data = train_df.dropna(subset=["entropy"])
        if not entropy_data.empty:
            epoch_entropy = entropy_data.groupby("epoch")["entropy"].mean()
            ax.plot(epoch_entropy.index, epoch_entropy.values, 'm-')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Entropy")
        ax.set_title("Policy Entropy")
        ax.grid(True, alpha=0.3)

        # Speedup curve
        ax = axes[1, 1]
        if not train_df.empty:
            epoch_speed = train_df.groupby("epoch")["speedup"].mean()
            ax.plot(epoch_speed.index, epoch_speed.values, 'b-', label='Train', alpha=0.7)
        if not val_df.empty:
            epoch_speed = val_df.groupby("epoch")["speedup"].mean()
            ax.plot(epoch_speed.index, epoch_speed.values, 'r-', label='Val', linewidth=2)
        ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3, label='Baseline')
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Mean Speedup")
        ax.set_title("Speedup over -O0")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "training_curves.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def plot_speedup_bar_chart(self):
        """Per-program speedup comparison: -O2 vs -O3 vs Agent."""
        if not os.path.exists(self.results_csv):
            print("No results found.")
            return

        df = pd.read_csv(self.results_csv)
        if df.empty:
            return

        programs = df["program"].tolist()
        o2_speedups = (df["-O0"] / df["-O2"]).fillna(1).tolist()
        o3_speedups = (df["-O0"] / df["-O3"]).fillna(1).tolist()
        agent_speedups = df["agent_speedup"].fillna(1).tolist()

        x = np.arange(len(programs))
        width = 0.25

        fig, ax = plt.subplots(figsize=(max(12, len(programs) * 0.6), 6))
        ax.bar(x - width, o2_speedups, width, label='-O2', color='#5DA5DA', alpha=0.8)
        ax.bar(x, o3_speedups, width, label='-O3', color='#FAA43A', alpha=0.8)
        ax.bar(x + width, agent_speedups, width, label='Agent', color='#60BD68', alpha=0.8)

        ax.axhline(y=1.0, color='k', linestyle='--', alpha=0.3)
        ax.set_xlabel("Program")
        ax.set_ylabel("Speedup vs -O0")
        ax.set_title("Per-Program Speedup Comparison")
        ax.set_xticks(x)
        ax.set_xticklabels(programs, rotation=45, ha='right', fontsize=8)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        path = os.path.join(self.output_dir, "speedup_comparison.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def plot_action_distribution(self):
        """Action distribution over training epochs."""
        if not os.path.exists(self.training_history_csv):
            return

        df = pd.read_csv(self.training_history_csv)
        train_df = df[df["split"] == "train"]
        if train_df.empty:
            return

        actions = ["-O0", "-O1", "-O2", "-O3"]
        epochs = sorted(train_df["epoch"].unique())

        matrix = np.zeros((len(actions), len(epochs)))
        for j, epoch in enumerate(epochs):
            epoch_data = train_df[train_df["epoch"] == epoch]
            counts = epoch_data["opt_flag"].value_counts()
            for i, action in enumerate(actions):
                matrix[i, j] = counts.get(action, 0)
            total = matrix[:, j].sum()
            if total > 0:
                matrix[:, j] /= total

        fig, ax = plt.subplots(figsize=(10, 4))
        im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd', interpolation='nearest')
        ax.set_yticks(range(len(actions)))
        ax.set_yticklabels(actions)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Optimization Flag")
        ax.set_title("Action Distribution over Training")
        plt.colorbar(im, ax=ax, label="Proportion")

        plt.tight_layout()
        path = os.path.join(self.output_dir, "action_heatmap.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def plot_speedup_histogram(self):
        """Distribution of agent speedups."""
        if not os.path.exists(self.results_csv):
            return

        df = pd.read_csv(self.results_csv)
        speedups = df["agent_speedup"].dropna().values

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(speedups, bins=20, color='#60BD68', alpha=0.7, edgecolor='black')
        ax.axvline(x=1.0, color='r', linestyle='--', label='No speedup')
        ax.axvline(x=np.mean(speedups), color='b', linestyle='--',
                   label=f'Mean: {np.mean(speedups):.2f}x')
        ax.set_xlabel("Speedup vs -O0")
        ax.set_ylabel("Count")
        ax.set_title("Agent Speedup Distribution")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, "speedup_distribution.png")
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {path}")

    def compute_statistical_report(self):
        """Compute statistical tests comparing agent vs baselines."""
        if not os.path.exists(self.results_csv):
            return {}

        df = pd.read_csv(self.results_csv)
        if df.empty:
            return {}

        results = {}

        agent_speedups = df["agent_speedup"].fillna(1).values
        o0_time = df["-O0"].values

        # Compute baseline speedups
        for baseline_flag in ["-O2", "-O3"]:
            if baseline_flag in df.columns:
                baseline_speedups = (o0_time / df[baseline_flag].values)
                baseline_speedups = np.nan_to_num(baseline_speedups, nan=1.0)

                t_stat, t_p = paired_ttest(agent_speedups, baseline_speedups)
                w_stat, w_p = wilcoxon_test(agent_speedups, baseline_speedups)
                mean, ci_lo, ci_hi = confidence_interval(agent_speedups - baseline_speedups)

                results[f"vs_{baseline_flag}"] = {
                    "agent_mean": float(np.mean(agent_speedups)),
                    "baseline_mean": float(np.mean(baseline_speedups)),
                    "diff_mean": float(mean),
                    "diff_ci_95": (float(ci_lo), float(ci_hi)),
                    "ttest_stat": t_stat,
                    "ttest_p": t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p": w_p,
                    "significant_005": t_p < 0.05,
                }

        # Oracle comparison
        best_speedups = []
        for _, row in df.iterrows():
            times = {f: row[f] for f in ["-O0", "-O1", "-O2", "-O3"] if pd.notna(row[f])}
            if times:
                best_time = min(times.values())
                best_speedups.append(o0_time[_] / best_time if best_time > 0 else 1.0)
            else:
                best_speedups.append(1.0)
        best_speedups = np.array(best_speedups)

        results["vs_oracle"] = {
            "agent_mean": float(np.mean(agent_speedups)),
            "oracle_mean": float(np.mean(best_speedups)),
            "gap": float(np.mean(best_speedups) - np.mean(agent_speedups)),
        }

        # Agent accuracy
        correct = sum(1 for _, r in df.iterrows() if r.get("agent_flag") == r.get("best_flag"))
        results["accuracy"] = {
            "correct": correct,
            "total": len(df),
            "pct": 100 * correct / len(df) if len(df) > 0 else 0,
        }

        return results

    def generate_report(self):
        """Generate complete evaluation report with all plots and statistics."""
        print("=" * 70)
        print("EvoCode Evaluation Report")
        print("=" * 70)

        # Generate all plots
        print("\nGenerating plots...")
        self.plot_training_curves()
        self.plot_speedup_bar_chart()
        self.plot_action_distribution()
        self.plot_speedup_histogram()

        # Statistical analysis
        print("\nStatistical Analysis:")
        print("-" * 70)
        stats = self.compute_statistical_report()

        for key, data in stats.items():
            if key.startswith("vs_"):
                baseline = key.replace("vs_", "")
                print(f"\n  Agent vs {baseline}:")
                if "ttest_p" in data:
                    sig = "YES" if data["significant_005"] else "NO"
                    print(f"    Agent mean speedup:    {data['agent_mean']:.4f}x")
                    print(f"    Baseline mean speedup: {data['baseline_mean']:.4f}x")
                    print(f"    Difference:            {data['diff_mean']:+.4f}")
                    print(f"    95% CI:                [{data['diff_ci_95'][0]:+.4f}, {data['diff_ci_95'][1]:+.4f}]")
                    print(f"    Paired t-test:         t={data['ttest_stat']:.4f}, p={data['ttest_p']:.4f}")
                    print(f"    Wilcoxon test:         W={data['wilcoxon_stat']:.4f}, p={data['wilcoxon_p']:.4f}")
                    print(f"    Significant (p<0.05):  {sig}")
                elif "gap" in data:
                    print(f"    Agent mean speedup:    {data['agent_mean']:.4f}x")
                    print(f"    Oracle mean speedup:   {data['oracle_mean']:.4f}x")
                    print(f"    Gap to oracle:         {data['gap']:.4f}")

            elif key == "accuracy":
                print(f"\n  Optimal Flag Selection:")
                print(f"    Correct: {data['correct']}/{data['total']} ({data['pct']:.1f}%)")

        # Save text report
        report_path = os.path.join(self.output_dir, "report.txt")
        with open(report_path, "w") as f:
            f.write("EvoCode Evaluation Report\n")
            f.write("=" * 50 + "\n\n")
            for key, data in stats.items():
                f.write(f"{key}:\n")
                for k, v in data.items():
                    f.write(f"  {k}: {v}\n")
                f.write("\n")

        print(f"\nReport saved to {report_path}")
        print(f"Plots saved to {self.output_dir}/")
        print("=" * 70)

        return stats
