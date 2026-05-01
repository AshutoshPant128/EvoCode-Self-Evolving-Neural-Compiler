# EvoCode — Self-Evolving Neural Compiler

A research project that uses **Reinforcement Learning** (PPO) with a **Graph Neural Network** (GAT) to automatically learn optimal compiler optimization **pass sequences** for C programs.

## Architecture

```
C Source → Clang → LLVM IR → CFG Extraction → GNN Encoder → Actor-Critic → Pass Selection
                       ↑                              │                          │
                       └──── apply opt pass ───────────┘                    PPO with GAE
                              (re-extract CFG)                         Curriculum Learning
                                                                       Composite Reward
```

### Two Operating Modes

| Mode | Actions | Episodes | Command |
|---|---|---|---|
| **Legacy (flag-level)** | `-O0`, `-O1`, `-O2`, `-O3` | One-shot | `python train.py` |
| **Multi-step (pass-level)** | 25 individual `opt` passes + `stop` | Sequential (up to 15 steps) | `python train_multistep.py` |

### Multi-Step Pipeline
1. **IR Generation**: Compile C → LLVM IR at `-O0`
2. **CFG Analysis**: Extract basic blocks (per-function), edges, loops, dominator tree
3. **Feature Extraction**: 21 per-block features + 3 edge features + function_id
4. **Graph Encoding**: Multi-layer GAT with residual connections and dual readout → 32-dim embedding
5. **Pass Selection**: Actor-critic head chooses which `opt` pass to apply next (or stop)
6. **IR Update**: Apply pass via `opt`, re-extract CFG, return new graph state
7. **Reward**: Per-step IR size reduction (shaping) + terminal runtime speedup bonus

### Available Passes (25)
`mem2reg`, `simplifycfg`, `instcombine`, `reassociate`, `gvn`, `early-cse`, `licm`, `loop-unroll`, `loop-rotate`, `loop-simplify`, `indvars`, `loop-deletion`, `inline`, `tailcallelim`, `argpromotion`, `sroa`, `dse`, `memcpyopt`, `dce`, `adce`, `globaldce`, `sccp`, `jump-threading`, `correlated-propagation`

### Self-Evolution Pipeline
The "self-evolving" nature comes from a deploy-and-learn feedback loop:
1. **Confidence estimation**: Policy entropy determines if the agent trusts its decision
2. **Fallback**: When uncertain, falls back to curated canonical pass sequences from a knowledge base
3. **Experience logging**: Every deployment records program, passes, speedup, confidence to disk
4. **Online fine-tuning**: After N deployments, replays best experiences to update the agent
5. **Curiosity-driven exploration**: Count-based + novelty bonuses encourage trying new pass combos
6. **Knowledge base**: Maintains per-program and per-category best-known pass sequences

## Installation

```bash
cd "Self Evolving Neural Compiler"
pip install -r requirements.txt

# Or install as a package
pip install -e ".[dev]"
```

**Prerequisites**: `clang` and `opt` must be installed and on PATH.

```bash
sudo apt install clang llvm graphviz
```

## Usage

### Train the Agent (Legacy Flag-Level)
```bash
python train.py --epochs 100 --agent ppo --curriculum
```

### Train the Multi-Step Pass Optimizer
```bash
python train_multistep.py --epochs 100 --max-steps 15 --curriculum
```

### Benchmark All Programs
```bash
python run_dataset.py --plots --stats
```

### Optimize a Single Program
```bash
python -m neuralc.cli optimize my_program.c
```

### Optimize with Pass Sequences
```bash
python -m neuralc.cli optimize-passes my_program.c --max-steps 15
```

### Generate CFG Visualization
```bash
python -m neuralc.cli cfg my_program.c
```

### Web Dashboard
```bash
streamlit run ui.py
```

### Train with Curiosity Exploration
```bash
python train_multistep.py --epochs 100 --curiosity --curiosity-beta 0.1
```

### Deploy with Self-Evolution
```bash
# Optimize a single file (logs experience, may trigger fine-tuning)
python deploy_and_learn.py my_program.c

# Batch optimize all programs
python deploy_and_learn.py --batch dataset/

# Check self-evolution statistics
python deploy_and_learn.py --stats

# Force online fine-tuning from accumulated experiences
python deploy_and_learn.py --finetune
```

## Project Structure

```
neuralc/
├── analysis/        # CFG extraction, loop detection, dominator trees, visualization
├── benchmark/       # Execution timing, statistical tests (t-test, Wilcoxon, CI)
├── compiler/        # Clang/LLVM driver (compile, IR gen, opt passes)
├── evaluation/      # Evaluation suite with publication-quality plots
├── evolution/       # Self-evolution: experience logger, curiosity, knowledge base
├── models/          # GNN (GAT), policy network (actor-critic), graph builder
├── rl/              # PPO agent, rollout buffer, compiler environments
└── utils/           # Logging

dataset/             # 32 C benchmark programs (sorting, DP, graphs, etc.)
logs/                # Deployment logs, replay buffer, knowledge base (auto-created)
models/              # Saved model checkpoints
train.py             # Legacy flag-level training
train_multistep.py   # Multi-step pass-sequence training
deploy_and_learn.py  # Self-evolving deployment pipeline
run_dataset.py       # Full benchmark runner
ui.py                # Streamlit web dashboard
```

## Running Tests

```bash
pytest tests/ -v
```

## Future Directions

- Online/continual learning from deployment feedback (self-evolution)
- Dynamic graph state observation after each pass
- Larger benchmark suites (PolyBench, cBench, LLVM test-suite)
- Distributed training with Ray for faster episode collection
- Intrinsic curiosity reward for exploration
