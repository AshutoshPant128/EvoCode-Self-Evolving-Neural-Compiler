"""
Multi-step compiler optimization environment with individual LLVM opt passes.

The agent observes the CFG graph after each pass application and decides
which pass to apply next, or to stop. The reward combines per-step IR
size reduction (shaping) with a terminal runtime speedup bonus.
"""

import os
import glob
import shutil
import tempfile

import torch

from neuralc.compiler.llvm_driver import (
    generate_llvm_ir, run_opt_pass, compile_ir_to_binary,
    count_ir_instructions, compile_c
)
from neuralc.benchmark.metrics import measure_execution_time
from neuralc.analysis.cfg import extract_basic_blocks, extract_edges, export_cfg, compute_graph_features
from neuralc.models.graph_builder import load_graph
from neuralc.utils.logger import logger


# =========================================================
# Action space: curated LLVM opt passes + stop
# =========================================================

OPT_PASSES = [
    # Canonical cleanup
    "mem2reg",           # Promote stack allocas to SSA registers
    "simplifycfg",       # Simplify control flow (merge blocks, remove dead code)
    "instcombine",       # Algebraic simplification and strength reduction
    "reassociate",       # Reassociate expressions for better constant folding

    # Redundancy elimination
    "gvn",               # Global value numbering (eliminate redundant loads/computations)
    "early-cse",         # Early common subexpression elimination

    # Loop optimizations
    "licm",              # Loop-invariant code motion
    "loop-unroll",       # Unroll loops
    "loop-rotate",       # Rotate loops into do-while form (better for other opts)
    "loop-simplify",     # Canonicalize loops
    "indvars",           # Induction variable simplification
    "loop-deletion",     # Delete dead loops

    # Function-level
    "inline",            # Inline function calls
    "tailcallelim",      # Tail call elimination
    "argpromotion",      # Promote by-reference args to by-value

    # Memory
    "sroa",              # Scalar replacement of aggregates
    "dse",               # Dead store elimination
    "memcpyopt",         # Optimize memcpy/memset patterns

    # Dead code
    "dce",               # Dead code elimination
    "adce",              # Aggressive dead code elimination
    "globaldce",         # Global dead code elimination

    # Misc
    "sccp",              # Sparse conditional constant propagation
    "jump-threading",    # Thread jumps through blocks
    "correlated-propagation",  # Propagate correlated value info
]

# Full action list: passes + stop
PASS_ACTIONS = OPT_PASSES + ["stop"]
N_ACTIONS = len(PASS_ACTIONS)


# Legacy flag actions for backward compatibility
FLAG_ACTIONS = ["-O0", "-O1", "-O2", "-O3"]


class MultiStepCompilerEnv:
    """
    Multi-step RL environment for compiler pass sequence optimization.

    State:  PyG graph Data (CFG after current pass sequence)
    Action: index into PASS_ACTIONS (individual opt passes or 'stop')
    Reward: per-step IR reduction shaping + terminal runtime speedup bonus

    Episode flow:
        1. reset() → generate -O0 IR, extract CFG, return initial graph
        2. step(action) → apply pass, re-extract CFG, return (graph, reward, done, info)
           - If action == 'stop' or step_count >= max_steps → done = True
           - Terminal reward includes runtime speedup measurement
        3. Repeat from 2 until done
    """

    def __init__(self, dataset_dir="dataset", max_steps=15,
                 shaping_weight=0.3, terminal_weight=1.0):
        self.dataset_dir = dataset_dir
        self.max_steps = max_steps
        self.shaping_weight = shaping_weight
        self.terminal_weight = terminal_weight

        # Temp directory for all intermediate files
        self._tmpdir = tempfile.mkdtemp(prefix="evocode_ms_")
        self.ir_current = os.path.join(self._tmpdir, "current.ll")
        self.ir_next = os.path.join(self._tmpdir, "next.ll")
        self.cfg_path = os.path.join(self._tmpdir, "cfg.json")
        self.binary_path = os.path.join(self._tmpdir, "a.out")

        # Program list
        self.programs = self._discover_programs()
        self.current_idx = 0
        if not self.programs:
            raise RuntimeError(f"No .c files found in {dataset_dir}")

        # Episode state
        self.current_program = None
        self.current_graph_data = None
        self.step_count = 0
        self.initial_ir_count = 0
        self.prev_ir_count = 0
        self.applied_passes = []

        # Caches
        self.baseline_cache = {}      # program -> O0 runtime
        self.difficulty_cache = {}    # program -> difficulty score
        self.ir_count_cache = {}      # program -> initial IR instruction count

        logger.info(f"MultiStepCompilerEnv initialized with {len(self.programs)} programs, "
                     f"max_steps={max_steps}, {N_ACTIONS} actions")

    def _discover_programs(self):
        """Find all .c files in the dataset directory."""
        pattern = os.path.join(self.dataset_dir, "**", "*.c")
        return sorted(glob.glob(pattern, recursive=True))

    def _extract_graph(self):
        """Extract CFG from current IR and return PyG graph data."""
        blocks = extract_basic_blocks(self.ir_current)
        edges = extract_edges(blocks)
        export_cfg(blocks, edges, self.cfg_path)
        return load_graph(self.cfg_path)

    def reset(self, program_path=None):
        """
        Start a new episode: generate -O0 IR, extract initial CFG.
        Returns: initial graph_data
        """
        if program_path is not None:
            self.current_program = program_path
        else:
            self.current_program = self.programs[self.current_idx % len(self.programs)]
            self.current_idx += 1

        self.step_count = 0
        self.applied_passes = []

        # Generate unoptimized IR
        generate_llvm_ir(self.current_program, self.ir_current, opt_level="-O0")

        # Record initial IR size
        self.initial_ir_count = count_ir_instructions(self.ir_current)
        self.prev_ir_count = self.initial_ir_count
        self.ir_count_cache[self.current_program] = self.initial_ir_count

        # Extract initial graph
        self.current_graph_data = self._extract_graph()

        # Cache baseline runtime (O0)
        if self.current_program not in self.baseline_cache:
            compile_c(self.current_program, self.binary_path, "-O0")
            baseline_t = measure_execution_time(self.binary_path)
            if baseline_t is None or baseline_t <= 0:
                baseline_t = 1e-6
            self.baseline_cache[self.current_program] = baseline_t

        return self.current_graph_data

    def step(self, action_idx):
        """
        Apply the chosen pass (or stop), return (graph, reward, done, info).

        Reward structure:
        - Per-step: shaping_weight * normalized_ir_reduction
        - Terminal (on stop or max_steps): terminal_weight * (speedup - 1.0)
        """
        pass_name = PASS_ACTIONS[action_idx]
        self.step_count += 1

        is_stop = (pass_name == "stop")
        is_max_steps = (self.step_count >= self.max_steps)
        done = is_stop or is_max_steps

        shaping_reward = 0.0
        terminal_reward = 0.0
        pass_success = True

        if not is_stop:
            # Apply the opt pass
            try:
                run_opt_pass(self.ir_current, pass_name, self.ir_next)
                # Swap current ← next
                shutil.copy2(self.ir_next, self.ir_current)
                self.applied_passes.append(pass_name)
            except RuntimeError:
                # Pass failed — small penalty, skip it
                shaping_reward = -0.05
                pass_success = False

            if pass_success:
                # Measure IR size change
                new_ir_count = count_ir_instructions(self.ir_current)
                if self.prev_ir_count > 0:
                    ir_reduction = (self.prev_ir_count - new_ir_count) / self.prev_ir_count
                    shaping_reward = self.shaping_weight * ir_reduction
                self.prev_ir_count = new_ir_count

                # Re-extract graph from new IR
                try:
                    self.current_graph_data = self._extract_graph()
                except Exception:
                    pass  # Keep old graph on extraction failure

        # Terminal: measure actual runtime speedup
        speedup = 1.0
        exec_time = None
        if done and len(self.applied_passes) > 0:
            try:
                compile_ir_to_binary(self.ir_current, self.binary_path)
                exec_time = measure_execution_time(self.binary_path)
                baseline_time = self.baseline_cache[self.current_program]

                if exec_time is not None and exec_time > 0:
                    speedup = baseline_time / exec_time
                    terminal_reward = self.terminal_weight * (speedup - 1.0)
                else:
                    terminal_reward = -1.0
            except Exception:
                terminal_reward = -0.5

        # Total reward
        reward = shaping_reward + (terminal_reward if done else 0.0)
        reward = max(-3.0, min(reward, 5.0))  # clip

        # Small per-step cost to encourage finding short sequences
        if not done and not is_stop:
            reward -= 0.01

        # Penalize repeating the same pass consecutively (no effect)
        if not is_stop and len(self.applied_passes) >= 2:
            if self.applied_passes[-1] == self.applied_passes[-2]:
                reward -= 0.1  # repeated pass penalty

        info = {
            "program": os.path.basename(self.current_program),
            "pass": pass_name,
            "step": self.step_count,
            "pass_success": pass_success,
            "ir_count": self.prev_ir_count,
            "initial_ir_count": self.initial_ir_count,
            "ir_reduction_pct": 100 * (1 - self.prev_ir_count / max(self.initial_ir_count, 1)),
            "speedup": speedup,
            "exec_time": exec_time,
            "baseline_time": self.baseline_cache.get(self.current_program),
            "applied_passes": list(self.applied_passes),
            "n_passes": len(self.applied_passes),
            "done_reason": "stop" if is_stop else ("max_steps" if is_max_steps else "ongoing"),
        }

        return self.current_graph_data, reward, done, info

    def get_program_difficulty(self, program_path):
        """Difficulty score for curriculum learning."""
        if program_path in self.difficulty_cache:
            return self.difficulty_cache[program_path]

        try:
            tmp_ir = os.path.join(self._tmpdir, "diff_check.ll")
            generate_llvm_ir(program_path, tmp_ir)
            blocks = extract_basic_blocks(tmp_ir)
            edges = extract_edges(blocks)
            gf = compute_graph_features(blocks, edges)
            difficulty = gf["n_blocks"] * max(gf["cyclomatic_complexity"], 1)
        except Exception:
            difficulty = 1

        self.difficulty_cache[program_path] = difficulty
        return difficulty

    def get_programs_sorted_by_difficulty(self):
        """Return program paths sorted by difficulty (easiest first)."""
        return sorted(self.programs, key=lambda p: self.get_program_difficulty(p))

    @property
    def n_actions(self):
        return N_ACTIONS

    def close(self):
        """Clean up temporary files."""
        if hasattr(self, '_tmpdir') and os.path.exists(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __del__(self):
        self.close()

