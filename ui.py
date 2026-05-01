"""
EvoCode — Self-Evolving Neural Compiler Dashboard
Modern Streamlit UI with dark theme support, rich metrics, and full feature coverage.
"""

import streamlit as st
import subprocess
import os
import json
import pandas as pd
import numpy as np

# ─── Page Config ──────────────────────────────────────────
st.set_page_config(
    page_title="EvoCode",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f23 0%, #1a1a3e 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e0e0ff !important;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: rgba(30, 30, 60, 0.5);
        border: 1px solid rgba(100, 100, 200, 0.2);
        border-radius: 12px;
        padding: 12px 16px;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
    }

    /* Headers */
    h1 { letter-spacing: -0.5px; }
    h2 { border-bottom: 2px solid rgba(100, 100, 255, 0.2); padding-bottom: 8px; }

    /* Status badge */
    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-green { background: #1a4a2a; color: #4ade80; border: 1px solid #2d6b3f; }
    .badge-yellow { background: #4a3a1a; color: #fbbf24; border: 1px solid #6b5a2d; }
    .badge-blue { background: #1a2a4a; color: #60a5fa; border: 1px solid #2d3f6b; }
    .badge-red { background: #4a1a1a; color: #f87171; border: 1px solid #6b2d2d; }

    /* Code block tweaks */
    .stCodeBlock { border-radius: 8px; }

    /* Expander */
    .streamlit-expanderHeader { font-weight: 600; }

    /* Divider */
    hr { border-color: rgba(100, 100, 200, 0.15); }
</style>
""", unsafe_allow_html=True)


def badge(text, color="blue"):
    return f'<span class="status-badge badge-{color}">{text}</span>'


# ─── Sidebar Navigation ──────────────────────────────────
st.sidebar.markdown("# 🧬 EvoCode")
st.sidebar.markdown("*Self-Evolving Neural Compiler*")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "🚀 Optimize",
    "🧠 Pass Optimizer",
    "📊 Training",
    "📈 Benchmarks",
    "🔬 Evaluation",
    "🧬 Evolution",
], label_visibility="collapsed")

# Model status in sidebar
st.sidebar.markdown("---")
st.sidebar.markdown("### Model Status")
models = {
    "PPO (flags)": "models/ppo_agent_best.pth",
    "PPO (passes)": "models/ppo_multistep_best.pth",
}
for name, path in models.items():
    exists = os.path.exists(path)
    icon = "✅" if exists else "❌"
    st.sidebar.markdown(f"{icon} {name}")

log_path = "logs/deployment_log.csv"
if os.path.exists(log_path):
    n_deployments = sum(1 for _ in open(log_path)) - 1
    st.sidebar.markdown(f"📝 {n_deployments} deployments logged")

st.sidebar.markdown("---")
st.sidebar.caption("EvoCode v0.3 • PPO + GAT + Curiosity")


# ═════════════════════════════════════════════════════════
# Page: Optimize (Legacy Flag-Level)
# ═════════════════════════════════════════════════════════
if page == "🚀 Optimize":
    st.markdown("# 🚀 Quick Optimize")
    st.markdown("Upload a C program to optimize with the flag-level agent (`-O0` through `-O3`).")

    uploaded_file = st.file_uploader("Upload a C program", type=["c"], label_visibility="collapsed")

    if uploaded_file is not None:
        with open("temp.c", "wb") as f:
            f.write(uploaded_file.read())

        col_code, col_actions = st.columns([3, 1])

        with col_code:
            with open("temp.c") as f:
                code = f.read()
            st.code(code, language="c", line_numbers=True)

        with col_actions:
            st.markdown("### Actions")
            run_opt = st.button("⚡ Optimize", use_container_width=True, type="primary")
            run_cfg = st.button("🔍 Analyze CFG", use_container_width=True)

        if run_opt:
            with st.spinner("Compiling and benchmarking..."):
                baseline = subprocess.run(
                    ["python3", "-m", "neuralc.cli", "baseline", "temp.c"],
                    capture_output=True, text=True
                )
                optimized = subprocess.run(
                    ["python3", "-m", "neuralc.cli", "optimize", "temp.c"],
                    capture_output=True, text=True
                )

            st.markdown("---")
            st.markdown("### Results")

            try:
                b_time = float(baseline.stdout.split(":")[1].strip().split()[0])
                o_lines = optimized.stdout.strip().split("\n")
                o_time = float(o_lines[-1].split(":")[1].strip().split()[0])
                flag = [l for l in o_lines if "Chosen" in l][0].split(":")[1].strip()
                speedup = b_time / o_time if o_time > 0 else 0

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Baseline (-O0)", f"{b_time:.4f}s")
                c2.metric(f"Optimized ({flag})", f"{o_time:.4f}s")
                c3.metric("Speedup", f"{speedup:.2f}x",
                          delta=f"{(speedup-1)*100:+.1f}%",
                          delta_color="normal" if speedup >= 1 else "inverse")
                c4.metric("Flag Chosen", flag)

                chart_data = pd.DataFrame({
                    "Time (seconds)": [b_time, o_time],
                }, index=["-O0 (baseline)", f"{flag} (agent)"])
                st.bar_chart(chart_data)

            except Exception:
                st.code(baseline.stdout)
                st.code(optimized.stdout)
                if baseline.stderr:
                    st.error(baseline.stderr)
                if optimized.stderr:
                    st.error(optimized.stderr)

        if run_cfg:
            with st.spinner("Extracting control flow graph..."):
                result = subprocess.run(
                    ["python3", "-m", "neuralc.cli", "cfg", "temp.c"],
                    capture_output=True, text=True
                )

            st.markdown("---")
            st.markdown("### Control Flow Graph Analysis")

            if os.path.exists("cfg_graph.png"):
                st.image("cfg_graph.png", caption="Control Flow Graph", use_container_width=True)

            if os.path.exists("cfg.json"):
                with open("cfg.json") as f:
                    cfg_data = json.load(f)

                if "graph_features" in cfg_data:
                    gf = cfg_data["graph_features"]
                    cols = st.columns(5)
                    cols[0].metric("Basic Blocks", gf.get("n_blocks", 0))
                    cols[1].metric("Edges", gf.get("n_edges", 0))
                    cols[2].metric("Cyclomatic Complexity", gf.get("cyclomatic_complexity", 0))
                    cols[3].metric("Total Instructions", gf.get("total_instructions", 0))
                    cols[4].metric("Avg Block Size", f"{gf.get('avg_block_size', 0):.1f}")

                if "loop_info" in cfg_data and cfg_data["loop_info"]:
                    st.markdown("#### 🔁 Detected Loops")
                    loop_df = pd.DataFrame(cfg_data["loop_info"])
                    st.dataframe(loop_df, use_container_width=True)

                st.markdown("#### 📦 Block Features")
                for node in cfg_data["nodes"]:
                    feat = node.get("features", {})
                    with st.expander(f"Block: `{node['label']}`  •  {feat.get('n_instructions', 0)} instrs"):
                        fc = st.columns(5)
                        fc[0].metric("Memory Ops", feat.get("n_memory", 0))
                        fc[1].metric("Arithmetic", feat.get("n_arithmetic", 0))
                        fc[2].metric("Branches", feat.get("n_branches", 0))
                        fc[3].metric("Loop Depth", feat.get("loop_depth", 0))
                        fc[4].metric("Calls", feat.get("n_calls", 0))

    else:
        st.info("👆 Upload a `.c` file to get started, or use the **Pass Optimizer** for advanced control.")


# ═════════════════════════════════════════════════════════
# Page: Pass Optimizer (Multi-step)
# ═════════════════════════════════════════════════════════
elif page == "🧠 Pass Optimizer":
    st.markdown("# 🧠 Multi-Step Pass Optimizer")
    st.markdown("Apply individual LLVM `opt` passes using the trained RL agent. "
                "The agent selects a sequence of passes, re-analyzing the IR after each step.")

    uploaded_file = st.file_uploader("Upload a C program", type=["c"], key="ms_upload",
                                     label_visibility="collapsed")

    col_settings, _ = st.columns([1, 2])
    with col_settings:
        max_steps = st.slider("Max passes", 3, 30, 15)
        use_curiosity = st.checkbox("Enable curiosity exploration", value=True)

    if uploaded_file is not None:
        with open("temp.c", "wb") as f:
            f.write(uploaded_file.read())

        with open("temp.c") as f:
            st.code(f.read(), language="c", line_numbers=True)

        if st.button("🧬 Run Pass Sequence Optimization", type="primary", use_container_width=True):
            cmd = ["python3", "deploy_and_learn.py", "temp.c",
                   "--max-steps", str(max_steps)]
            if not use_curiosity:
                cmd.append("--no-curiosity")

            with st.spinner("Applying optimization passes..."):
                result = subprocess.run(cmd, capture_output=True, text=True)

            st.markdown("---")

            if result.returncode == 0:
                lines = result.stdout.strip().split("\n")

                # Parse output for display
                pass_lines = [l for l in lines if l.strip().startswith("Step")]
                result_lines = [l for l in lines if "speedup" in l.lower() or "ir" in l
                                or "passes" in l.lower() or "confidence" in l.lower()]

                if pass_lines:
                    st.markdown("### 🔧 Pass Sequence Applied")
                    for pl in pass_lines:
                        st.markdown(f"`{pl.strip()}`")

                st.markdown("### 📋 Output")
                st.code(result.stdout)
            else:
                st.error("Optimization failed")
                st.code(result.stdout + "\n" + result.stderr)

    else:
        st.info("Upload a `.c` file to begin multi-step pass optimization.")

        st.markdown("### Available LLVM Passes (24)")
        from neuralc.rl.multistep_env import OPT_PASSES
        pass_categories = {
            "🧹 Cleanup": ["mem2reg", "simplifycfg", "instcombine", "reassociate"],
            "🔍 Redundancy": ["gvn", "early-cse"],
            "🔁 Loop": ["licm", "loop-unroll", "loop-rotate", "loop-simplify", "indvars", "loop-deletion"],
            "📞 Function": ["inline", "tailcallelim", "argpromotion"],
            "💾 Memory": ["sroa", "dse", "memcpyopt"],
            "🗑️ Dead Code": ["dce", "adce", "globaldce"],
            "⚡ Misc": ["sccp", "jump-threading", "correlated-propagation"],
        }
        for cat, passes in pass_categories.items():
            st.markdown(f"**{cat}**: `{'`, `'.join(passes)}`")


# ═════════════════════════════════════════════════════════
# Page: Training Dashboard
# ═════════════════════════════════════════════════════════
elif page == "📊 Training":
    st.markdown("# 📊 Training Dashboard")

    # Tab selector for flag-level vs pass-level
    tab_flag, tab_multi = st.tabs(["🏷️ Flag-Level Training", "🧠 Multi-Step Training"])

    # --- Flag-level training ---
    with tab_flag:
        if os.path.exists("training_history.csv"):
            df = pd.read_csv("training_history.csv")
            train_df = df[df["split"] == "train"] if "split" in df.columns else df
            val_df = df[df["split"] == "val"] if "split" in df.columns else pd.DataFrame()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Epochs", int(df["epoch"].max()) if not df.empty else 0)
            c2.metric("Avg Reward", f"{train_df['reward'].mean():.4f}" if not train_df.empty else "N/A")
            c3.metric("Avg Speedup", f"{train_df['speedup'].mean():.3f}x" if not train_df.empty else "N/A")
            if not val_df.empty:
                c4.metric("Val Speedup", f"{val_df['speedup'].mean():.3f}x")
            else:
                c4.metric("Val Speedup", "N/A")

            st.markdown("---")

            col_reward, col_loss = st.columns(2)

            with col_reward:
                st.markdown("#### Reward Curve")
                if not train_df.empty:
                    chart = train_df.groupby("epoch")["reward"].mean().rename("Train")
                    if not val_df.empty:
                        chart = pd.DataFrame({
                            "Train": train_df.groupby("epoch")["reward"].mean(),
                            "Validation": val_df.groupby("epoch")["reward"].mean(),
                        })
                    st.line_chart(chart)

            with col_loss:
                st.markdown("#### Loss Curve")
                loss_data = train_df.dropna(subset=["loss"]) if "loss" in train_df.columns else pd.DataFrame()
                if not loss_data.empty:
                    st.line_chart(loss_data.groupby("epoch")["loss"].mean())
                else:
                    st.info("No loss data available")

            col_flags, col_progs = st.columns(2)

            with col_flags:
                st.markdown("#### Flag Distribution")
                if "opt_flag" in train_df.columns:
                    st.bar_chart(train_df["opt_flag"].value_counts())

            with col_progs:
                st.markdown("#### Per-Program Performance")
                if not train_df.empty:
                    prog_stats = train_df.groupby("program").agg(
                        avg_speedup=("speedup", "mean"),
                        avg_reward=("reward", "mean"),
                        episodes=("epoch", "count"),
                    ).round(3).sort_values("avg_speedup", ascending=False)
                    st.dataframe(prog_stats, use_container_width=True)

        else:
            st.warning("No flag-level training history found.")
            st.code("python3 train.py --epochs 50 --agent ppo --curriculum")

    # --- Multi-step training ---
    with tab_multi:
        ms_csv = "training_history_multistep.csv"
        if os.path.exists(ms_csv):
            df = pd.read_csv(ms_csv)
            train_df = df[df["split"] == "train"] if "split" in df.columns else df
            val_df = df[df["split"] == "val"] if "split" in df.columns else pd.DataFrame()

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Epochs", int(df["epoch"].max()) if not df.empty else 0)
            c2.metric("Avg Reward", f"{train_df['reward'].mean():.3f}" if not train_df.empty else "N/A")
            c3.metric("Avg Speedup", f"{train_df['speedup'].mean():.2f}x" if not train_df.empty else "N/A")
            c4.metric("Avg Passes", f"{train_df['n_passes'].mean():.1f}" if "n_passes" in train_df.columns else "N/A")
            if "ir_reduction_pct" in train_df.columns:
                c5.metric("Avg IR↓", f"{train_df['ir_reduction_pct'].mean():.1f}%")
            else:
                c5.metric("Avg IR↓", "N/A")

            st.markdown("---")

            col_r, col_s = st.columns(2)
            with col_r:
                st.markdown("#### Reward Curve")
                chart = pd.DataFrame({
                    "Train": train_df.groupby("epoch")["reward"].mean(),
                })
                if not val_df.empty:
                    chart["Validation"] = val_df.groupby("epoch")["reward"].mean()
                st.line_chart(chart)

            with col_s:
                st.markdown("#### Speedup Curve")
                chart = pd.DataFrame({
                    "Train": train_df.groupby("epoch")["speedup"].mean(),
                })
                if not val_df.empty:
                    chart["Validation"] = val_df.groupby("epoch")["speedup"].mean()
                st.line_chart(chart)

            if "passes" in train_df.columns:
                st.markdown("#### Top Pass Sequences")
                pass_counts = train_df["passes"].value_counts().head(10)
                if not pass_counts.empty:
                    seq_df = pd.DataFrame({
                        "Sequence": pass_counts.index,
                        "Count": pass_counts.values
                    })
                    st.dataframe(seq_df, use_container_width=True)

        else:
            st.warning("No multi-step training history found.")
            st.code("python3 train_multistep.py --epochs 100 --max-steps 15 --curriculum")


# ═════════════════════════════════════════════════════════
# Page: Benchmarks
# ═════════════════════════════════════════════════════════
elif page == "📈 Benchmarks":
    st.markdown("# 📈 Dataset Benchmark Results")

    if os.path.exists("results.csv"):
        df = pd.read_csv("results.csv")

        # Summary metrics
        speedups = df["agent_speedup"].dropna()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Programs", len(df))
        c2.metric("Avg Speedup", f"{speedups.mean():.3f}x" if not speedups.empty else "N/A")
        if "agent_flag" in df.columns and "best_flag" in df.columns:
            correct = (df["agent_flag"] == df["best_flag"]).sum()
            c3.metric("Flag Accuracy", f"{correct}/{len(df)}")
        c4.metric("Max Speedup", f"{speedups.max():.3f}x" if not speedups.empty else "N/A")

        st.markdown("---")

        # Speedup chart
        st.markdown("#### Speedup per Program")
        chart_data = df[["program", "agent_speedup"]].dropna().set_index("program")
        if not chart_data.empty:
            chart_data = chart_data.sort_values("agent_speedup", ascending=False)
            st.bar_chart(chart_data)

        # Timing comparison table
        st.markdown("#### Detailed Results")
        display_cols = [c for c in ["program", "-O0", "-O1", "-O2", "-O3",
                                     "agent_flag", "agent_speedup", "best_flag"] if c in df.columns]
        styled_df = df[display_cols].copy()
        if "agent_speedup" in styled_df.columns:
            styled_df["agent_speedup"] = styled_df["agent_speedup"].map(
                lambda x: f"{x:.3f}x" if pd.notna(x) else "N/A"
            )
        st.dataframe(styled_df, use_container_width=True)

        # Agent vs Optimal comparison
        if "agent_flag" in df.columns and "best_flag" in df.columns:
            st.markdown("#### Agent vs Optimal")
            comparison = df[["program", "agent_flag", "best_flag"]].copy()
            comparison["Correct"] = comparison["agent_flag"] == comparison["best_flag"]
            comparison["Correct"] = comparison["Correct"].map({True: "✅", False: "❌"})
            st.dataframe(comparison, use_container_width=True)

        # Plots
        for plot_file in ["speedup_comparison.png", "speedup_distribution.png"]:
            path = os.path.join("evaluation_output", plot_file)
            if os.path.exists(path):
                st.image(path, use_container_width=True)

    else:
        st.warning("No benchmark results found.")
        st.code("python3 run_dataset.py --plots --stats")


# ═════════════════════════════════════════════════════════
# Page: Evaluation
# ═════════════════════════════════════════════════════════
elif page == "🔬 Evaluation":
    st.markdown("# 🔬 Research Evaluation")

    report_path = os.path.join("evaluation_output", "report.txt")
    if os.path.exists(report_path):
        with open(report_path) as f:
            st.code(f.read())

    plot_dir = "evaluation_output"
    if os.path.exists(plot_dir):
        plots = sorted([f for f in os.listdir(plot_dir) if f.endswith(".png")])
        if plots:
            # Display plots in 2-column grid
            for i in range(0, len(plots), 2):
                cols = st.columns(2)
                for j, col in enumerate(cols):
                    idx = i + j
                    if idx < len(plots):
                        path = os.path.join(plot_dir, plots[idx])
                        cap = plots[idx].replace(".png", "").replace("_", " ").title()
                        col.image(path, caption=cap, use_container_width=True)
        else:
            st.info("No evaluation plots generated yet.")

    if st.button("🔄 Run Full Evaluation", type="primary"):
        with st.spinner("Running evaluation suite..."):
            result = subprocess.run(
                ["python3", "-m", "neuralc.cli", "evaluate"],
                capture_output=True, text=True
            )
            if result.stdout:
                st.code(result.stdout)
            if result.stderr:
                st.error(result.stderr)
            st.rerun()

    if not os.path.exists(report_path):
        st.warning("No evaluation report found. Click **Run Full Evaluation** above.")


# ═════════════════════════════════════════════════════════
# Page: Evolution
# ═════════════════════════════════════════════════════════
elif page == "🧬 Evolution":
    st.markdown("# 🧬 Self-Evolution Dashboard")
    st.markdown("Monitor the agent's continuous learning from deployment feedback.")

    # Deployment log
    log_path = "logs/deployment_log.csv"
    replay_path = "logs/replay_buffer.json"
    kb_path = "logs/pass_sequences_kb.json"

    tab_log, tab_kb, tab_actions = st.tabs(["📝 Deployment Log", "📚 Knowledge Base", "⚡ Actions"])

    with tab_log:
        if os.path.exists(log_path):
            df = pd.read_csv(log_path)

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Deployments", len(df))
            if "speedup" in df.columns:
                c2.metric("Avg Speedup", f"{df['speedup'].mean():.3f}x")
            if "used_fallback" in df.columns:
                fb_rate = df["used_fallback"].mean() * 100
                c3.metric("Fallback Rate", f"{fb_rate:.1f}%")
            if "confidence" in df.columns:
                c4.metric("Avg Confidence", f"{df['confidence'].mean():.2f}")
            if "n_passes" in df.columns:
                c5.metric("Avg Passes", f"{df['n_passes'].mean():.1f}")

            st.markdown("---")

            col_chart, col_conf = st.columns(2)

            with col_chart:
                st.markdown("#### Speedup Over Time")
                if "speedup" in df.columns and len(df) > 1:
                    df["deployment_idx"] = range(len(df))
                    st.line_chart(df.set_index("deployment_idx")["speedup"])

            with col_conf:
                st.markdown("#### Confidence Distribution")
                if "confidence" in df.columns:
                    hist_data = pd.DataFrame({"Confidence": df["confidence"].dropna()})
                    st.bar_chart(hist_data["Confidence"].value_counts(bins=10).sort_index())

            st.markdown("#### Recent Deployments")
            display_cols = [c for c in ["timestamp", "program", "mode", "n_passes",
                                         "speedup", "confidence", "ir_reduction_pct",
                                         "used_fallback"] if c in df.columns]
            st.dataframe(df[display_cols].tail(20).iloc[::-1], use_container_width=True)

        else:
            st.info("No deployment data yet. Run the deploy pipeline:")
            st.code("python3 deploy_and_learn.py --batch dataset/")

    with tab_kb:
        if os.path.exists(kb_path):
            with open(kb_path) as f:
                kb_data = json.load(f)

            st.markdown("#### Canonical Pass Sequences")
            categories = kb_data.get("categories", {})
            for cat, passes in categories.items():
                emoji = {"loop_heavy": "🔁", "function_heavy": "📞",
                         "memory_heavy": "💾", "branch_heavy": "🔀",
                         "general": "⚡"}.get(cat, "📦")
                with st.expander(f"{emoji} {cat.replace('_', ' ').title()}"):
                    st.code(" → ".join(passes))

            programs = kb_data.get("programs", {})
            if programs:
                st.markdown(f"#### Learned Program Sequences ({len(programs)} programs)")
                for prog, entries in programs.items():
                    best = entries[0] if entries else {}
                    passes_str = " → ".join(best.get("passes", [])[:8])
                    spd = best.get("speedup", 0)
                    st.markdown(f"**{prog}**: `{passes_str}` — {spd:.2f}x speedup")
        else:
            st.info("Knowledge base will be created after first deployment.")
            st.markdown("**Built-in canonical sequences:**")
            from neuralc.evolution import PassSequenceKB
            for cat, passes in PassSequenceKB.CANONICAL_SEQUENCES.items():
                st.markdown(f"- **{cat}**: `{' → '.join(passes[:5])}`...")

        # Replay buffer
        st.markdown("---")
        st.markdown("#### Replay Buffer")
        if os.path.exists(replay_path):
            with open(replay_path) as f:
                replay = json.load(f)
            st.metric("Buffer Size", len(replay))
            if replay:
                sorted_replay = sorted(replay, key=lambda e: e.get("reward", 0), reverse=True)
                top5 = sorted_replay[:5]
                for i, exp in enumerate(top5):
                    passes = ", ".join(exp.get("passes", [])[:6])
                    st.markdown(f"{i+1}. **{exp.get('speedup', 0):.3f}x** — `{passes}`")
        else:
            st.info("Replay buffer is empty.")

    with tab_actions:
        st.markdown("#### Online Fine-Tuning")
        st.markdown("Force a fine-tuning cycle using the best experiences from the replay buffer.")

        if st.button("🔄 Trigger Fine-Tuning", type="primary"):
            with st.spinner("Running online fine-tuning..."):
                result = subprocess.run(
                    ["python3", "deploy_and_learn.py", "--finetune"],
                    capture_output=True, text=True
                )
                st.code(result.stdout)
                if result.stderr:
                    st.warning(result.stderr)

        st.markdown("---")
        st.markdown("#### Batch Deployment")
        st.markdown("Process all dataset programs through the self-evolving pipeline.")

        if st.button("🚀 Run Batch Deployment"):
            with st.spinner("Processing all programs..."):
                result = subprocess.run(
                    ["python3", "deploy_and_learn.py", "--batch", "dataset/"],
                    capture_output=True, text=True
                )
                st.code(result.stdout)
                if result.returncode != 0 and result.stderr:
                    st.error(result.stderr)

        st.markdown("---")
        st.markdown("#### Statistics")
        if st.button("📊 Show Evolution Stats"):
            result = subprocess.run(
                ["python3", "deploy_and_learn.py", "--stats"],
                capture_output=True, text=True
            )
            st.code(result.stdout)
