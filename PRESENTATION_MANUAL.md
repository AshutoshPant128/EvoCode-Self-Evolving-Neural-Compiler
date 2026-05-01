# 🎤 EvoCode — Live Presentation Manual
### Self-Evolving Neural Compiler | Faculty Demo Guide
**Date: 29 April 2026**

---

> ⏱ **Estimated Time: 20–25 minutes**
> 
> Keep the terminal open in one half of the screen and the IDE/code in the other half.
> Before starting, make sure you're in the project directory:
> ```bash
> cd ~/Self\ Evolving\ Neural\ Compiler
> ```

---

## 🔹 STEP 1 — Introduction (2 min) — Just Talk, No Screen

**What to say:**

> "Good morning ma'am. Our project is called **EvoCode** — a Self-Evolving Neural Compiler.
>
> The problem we're solving is: when you compile a C program, the compiler applies optimization passes like loop unrolling, dead code elimination, constant folding, etc. GCC and Clang use a **fixed sequence** of these passes — the same for every program. But different programs have different structures, so the same sequence isn't optimal for all.
>
> Our system uses **Reinforcement Learning** to learn which passes to apply and in what order, **customized per program**. It looks at the program's Control Flow Graph using a **Graph Neural Network**, and an **RL agent** picks passes one-by-one until it decides to stop. And the best part — it **self-evolves**: every time it optimizes a new program, it logs the experience and fine-tunes itself."

---

## 🔹 STEP 2 — Show Project Structure (2 min) — Open Terminal

**Run:**
```bash
ls -la
```

**What to say (point at folders):**

> "Here's our project structure. Let me walk you through the key folders:
>
> - **`neuralc/`** — This is the core package. Contains all the modules.
> - **`dataset/`** — 32 C benchmark programs (loops, sorting, recursion, matrix, DP, graphs)
> - **`dataset_fast/`** — 8 lightweight programs we use for fast training iterations
> - **`models/`** — Saved trained models (the RL agent's brain)
> - **`train.py`** — Flag-level training script
> - **`train_multistep.py`** — Multi-step pass sequence training
> - **`run_dataset.py`** — Benchmarking script
> - **`deploy_and_learn.py`** — Self-evolution deployment loop
> - **`ui.py`** — Streamlit web dashboard"

**Then show inside neuralc:**
```bash
ls neuralc/
```

> "Inside neuralc:
> - **`compiler/`** — LLVM driver (compiles C → IR, applies optimization passes)
> - **`models/`** — GNN encoder, policy network (the neural network architecture)
> - **`rl/`** — RL environment, PPO agent, multi-step environment
> - **`benchmark/`** — Execution time measurement
> - **`evolution/`** — Self-evolution and fine-tuning logic"

---

## 🔹 STEP 3 — Show a Dataset Program (1 min) — Open File

**Run:**
```bash
cat dataset/nested_loop.c
```

**What to say:**

> "Here's one of our benchmark programs — `nested_loop.c`. A simple triple-nested loop that computes a sum. Without optimization, it runs very slowly. Our agent learned to optimize this and achieved a **2036× speedup** — that's our best result."

**Then show a simpler one:**
```bash
cat dataset_fast/loop_sum.c
```

> "And here's `loop_sum.c` from our fast training set — simpler programs we used for rapid RL training iterations."

---

## 🔹 STEP 4 — Show the LLVM IR Extraction (2 min) — Live Demo

**Run:**
```bash
clang -S -emit-llvm -O0 dataset_fast/loop_sum.c -o output.ll
head -40 output.ll
```

**What to say:**

> "This is the first step in our pipeline. We take a C program and compile it to **LLVM Intermediate Representation** using Clang. This is a low-level but readable format. Our system then parses this IR to extract the **Control Flow Graph** — which blocks of code exist and how they connect."

**Then show CFG extraction:**
```bash
python3 -c "
from neuralc.compiler.llvm_driver import generate_llvm_ir, extract_cfg_from_ir
generate_llvm_ir('dataset_fast/loop_sum.c', '/tmp/test.ll')
extract_cfg_from_ir('/tmp/test.ll', 'cfg.json')
print('CFG extracted to cfg.json')
"
```

```bash
python3 -c "import json; d=json.load(open('cfg.json')); print(f'Nodes: {len(d[\"nodes\"])}, Edges: {len(d[\"edges\"])}')"
```

> "We extracted N nodes (basic blocks) and M edges (control flow paths). Each node has a **21-dimensional feature vector** capturing instruction types, loop depth, branch counts, etc."

---

## 🔹 STEP 5 — Show the GNN Architecture (2 min) — Open Code

**Open file: `neuralc/models/gnn.py`**

**What to say:**

> "This is our **Graph Attention Network** — `ProgramGNN`. It takes the CFG as input:
> - **Input projection**: converts 21-dim node features to 64-dim hidden space
> - **3 GAT layers** with 4 attention heads each — so each node attends to its neighbors and learns which connections matter most
> - **Batch normalization** and **residual skip connections** for stable training
> - **Dual readout**: global mean pooling + global add pooling concatenated — this gives us a fixed-size embedding regardless of graph size
> - **Output MLP**: maps to a 32-dim graph embedding"

**Open file: `neuralc/models/policy_network.py`**

> "The **PolicyNetwork** is our Actor-Critic architecture:
> - **Shared backbone**: the GNN we just saw
> - **Policy head (Actor)**: outputs logits over 25 actions (24 LLVM passes + stop)
> - **Value head (Critic)**: outputs a scalar estimating how good the current state is
> 
> This is standard PPO — Proximal Policy Optimization."

---

## 🔹 STEP 6 — Show the 24 LLVM Passes (1 min) — Terminal

**Run:**
```bash
python3 -c "from neuralc.rl.multistep_env import PASS_ACTIONS; [print(f'{i:2d}. {p}') for i,p in enumerate(PASS_ACTIONS)]"
```

**What to say:**

> "These are the 24 LLVM optimization passes our agent can choose from — things like `mem2reg` (promotes memory to registers), `loop-unroll`, `inline`, `gvn` (global value numbering), `dead code elimination`, etc. The 25th action is **stop** — the agent decides when it's done optimizing. This makes it a **variable-length sequential decision problem**."

---

## 🔹 STEP 7 — Show the Feature Vector (1 min) — Open Code

**Open file: `neuralc/models/graph_builder.py`**

**What to say (point at FEATURE_KEYS_V2):**

> "Each basic block in the CFG is represented by these **21 features**:
> - **Instruction counts** (9): arithmetic, memory, branches, calls, comparisons, phi nodes, casts, returns
> - **Data flow** (3): definitions, uses, live variables
> - **Loop features** (4): loop depth, body size, exit count, is it a loop header
> - **Structural** (4): successors, predecessors, select instructions, GEP (pointer math)
> - **Function ID** (1): identifies which function the block belongs to"

---

## 🔹 STEP 8 — Show Training (2 min) — Open Training Script + Logs

**Show training script briefly:**
```bash
head -60 train_multistep.py
```

**What to say:**

> "This is our multi-step training script. It uses PPO with:
> - **Curiosity-driven exploration** (ICM module, β=0.3) — so the agent is motivated to try new pass combinations
> - **Entropy bonus** (0.05) — prevents the agent from collapsing to always picking one pass
> - **Repeat-pass penalty** (-0.1) — discourages selecting the same pass twice
> - **Curriculum learning** — starts with easy programs, gradually adds harder ones"

**Show training results:**
```bash
head -5 training_history_multistep.csv
echo "..."
tail -5 training_history_multistep.csv
```

> "Training ran for **45 epochs** with early stopping. You can see the average reward increased over time as the agent learned better pass sequences."

**(⚠️ DO NOT run actual training — it takes 30+ minutes. Just show the logs.)**

---

## 🔹 STEP 9 — Show Benchmark Results (2 min) — Terminal

**Run:**
```bash
column -t -s',' results.csv | head -20
```

**What to say:**

> "These are our benchmark results on the full 32-program suite. Each row shows:
> - Execution time with -O0, -O1, -O2, -O3
> - What our agent chose and the achieved speedup
>
> **Key highlights:**
> - `nested_loop`: **2036× speedup** — our best result
> - `loop_sum`: **65.5× speedup**
> - The agent learned to pick **different passes for different programs** — that's the whole point
> - **Zero regressions** — the confidence-based fallback to -O2 prevented any case where our agent made things worse"

---

## 🔹 STEP 10 — Show CFG Visualization (1 min) — Open Image

**Run:**
```bash
python3 -c "
from neuralc.compiler.llvm_driver import generate_llvm_ir, extract_cfg_from_ir
generate_llvm_ir('dataset_fast/loop_sum.c', '/tmp/demo.ll')
extract_cfg_from_ir('/tmp/demo.ll', 'cfg.json')
from neuralc.analysis.cfg_visualizer import visualize_cfg
visualize_cfg('cfg.json', 'cfg_graph.png')
print('Saved cfg_graph.png')
"
```

**Then open `cfg_graph.png` in the file explorer or image viewer.**

**What to say:**

> "This is the actual Control Flow Graph of `loop_sum.c` — you can see the entry block, the loop header, the loop body, and the exit. This is what our GNN reads as input. Each colored box is a basic block with its instructions."

---

## 🔹 STEP 11 — Show Self-Evolution (1 min) — Open Code

**Open file: `deploy_and_learn.py` (just show the top docstring)**

**What to say:**

> "This is the self-evolution loop — the 'self-evolving' part of our project:
> 1. A new C program comes in
> 2. The agent checks its **confidence** — if it's unsure, it falls back to standard -O2
> 3. If confident, it applies its chosen pass sequence
> 4. It **benchmarks the result** to see if it actually improved
> 5. It **logs the experience** (state, action, reward)
> 6. After enough new experiences accumulate, it **fine-tunes itself**
>
> So the system literally gets better the more programs it optimizes. That's why we call it self-evolving."

---

## 🔹 STEP 12 — Launch Streamlit Dashboard (3–4 min) — THE BIG DEMO 🎯

**Run:**
```bash
streamlit run ui.py
```

**Wait for it to open at `http://localhost:8501`**

### Page 1: 🏠 Home / Upload
**What to say:**
> "This is our web interface built with Streamlit. Anyone can use this — you just upload a C file and the system optimizes it."

### Demo: Upload a C Program
1. Click **"Upload C Program"**
2. Upload `dataset_fast/loop_sum.c` (or any `.c` file)
3. Show the uploaded code in the viewer

> "I've uploaded `loop_sum.c`. The system will now compile it, extract the CFG, run the GNN, and let the RL agent pick the best passes."

### Page 2: ⚡ Optimize
- Click on the Optimize page
- Show the agent selecting passes step by step
- Show the speedup result

> "You can see the agent selected passes like `mem2reg`, `simplifycfg`, `instcombine`, etc. The final speedup is shown here."

### Page 3: 🔍 CFG Viewer
- Show the CFG visualization right in the browser

> "This renders the same CFG we saw earlier, but interactive in the browser."

### Page 4: 📈 Training Curves
- Show training reward curves, loss curves

> "These are the training curves from our 45-epoch training run. Reward goes up, loss goes down — the agent is learning."

### Page 5: 📊 Comparison
- Show the benchmark comparison table/charts

> "This page compares our agent vs standard -O0/-O1/-O2/-O3 across all programs."

### Page 6: ℹ️ About
- Show the about page

> "And finally the About page with project details and team info."

---

## 🔹 STEP 13 — Show Tests Passing (1 min) — Terminal

**(Stop Streamlit with Ctrl+C first, or open a new terminal)**

**Run:**
```bash
python3 -m pytest tests/ -v --tb=short 2>&1 | head -40
```

**What to say:**

> "We have **29 unit tests** covering all modules — compiler, GNN, RL agent, benchmark, and evolution. All passing."

---

## 🔹 STEP 14 — Conclusion (1 min) — Just Talk

**What to say:**

> "To summarize:
>
> 1. **Problem**: Fixed compiler pass sequences aren't optimal for every program
> 2. **Solution**: GNN encodes the CFG → RL agent picks passes tailored per program
> 3. **Results**: Up to **2036× speedup**, average 18× improvement across 32 benchmarks
> 4. **Self-Evolution**: The system improves itself with every new program it optimizes
> 5. **Advantages over existing work** (AutoPhase, CompilerGym, MLGO):
>    - Multi-step variable-length pass sequences (not just flag selection)
>    - Curiosity-driven exploration for better coverage
>    - Self-evolution loop for continuous improvement
>    - Web UI for easy access
>
> Thank you ma'am."

---

## ⚡ QUICK REFERENCE — Commands to Copy-Paste

```bash
# Step 2 — Project structure
ls -la
ls neuralc/

# Step 3 — Show programs
cat dataset/nested_loop.c
cat dataset_fast/loop_sum.c

# Step 4 — IR extraction
clang -S -emit-llvm -O0 dataset_fast/loop_sum.c -o output.ll
head -40 output.ll

# Step 6 — Show 24 passes
python3 -c "from neuralc.rl.multistep_env import PASS_ACTIONS; [print(f'{i:2d}. {p}') for i,p in enumerate(PASS_ACTIONS)]"

# Step 8 — Training logs
head -5 training_history_multistep.csv && echo "..." && tail -5 training_history_multistep.csv

# Step 9 — Benchmark results
column -t -s',' results.csv | head -20

# Step 10 — CFG visualization
python3 -c "
from neuralc.compiler.llvm_driver import generate_llvm_ir, extract_cfg_from_ir
generate_llvm_ir('dataset_fast/loop_sum.c', '/tmp/demo.ll')
extract_cfg_from_ir('/tmp/demo.ll', 'cfg.json')
from neuralc.analysis.cfg_visualizer import visualize_cfg
visualize_cfg('cfg.json', 'cfg_graph.png')
print('Saved cfg_graph.png')
"

# Step 12 — Dashboard
streamlit run ui.py

# Step 13 — Tests
python3 -m pytest tests/ -v --tb=short 2>&1 | head -40
```

---

## 🚨 TROUBLESHOOTING

| Problem | Fix |
|---|---|
| `python` not found | Use `python3` instead |
| Streamlit won't start | `pip install streamlit` then retry |
| `cfg_graph.png` empty | `sudo apt install graphviz` |
| Model not loading | Check `models/` folder has `.pth` files |
| `column` command not found | Use `cat results.csv` instead |

---

**Good luck with your presentation! 🚀**

