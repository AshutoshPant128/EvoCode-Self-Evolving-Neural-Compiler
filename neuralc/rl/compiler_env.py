import os
import glob
import tempfile
import torch

from neuralc.compiler.llvm_driver import compile_c, generate_llvm_ir
from neuralc.benchmark.metrics import measure_execution_time
from neuralc.analysis.cfg import extract_basic_blocks, extract_edges, export_cfg, compute_graph_features
from neuralc.models.graph_builder import load_graph
from neuralc.utils.logger import logger


ACTIONS = ["-O0", "-O1", "-O2", "-O3"]


class CompilerEnv:
    """
    RL environment for compiler optimization flag selection.

    State: PyG graph Data (node features + edge index + edge attr)
    Action: index into ACTIONS list
    Reward: speedup ratio vs. -O0 baseline
    """

    def __init__(self, dataset_dir="dataset", ir_output=None,
                 cfg_output=None, binary_output=None):
        self.dataset_dir = dataset_dir
        self._tmpdir = tempfile.mkdtemp(prefix="evocode_")
        self.ir_output = ir_output or os.path.join(self._tmpdir, "output.ll")
        self.cfg_output = cfg_output or os.path.join(self._tmpdir, "cfg.json")
        self.binary_output = binary_output or os.path.join(self._tmpdir, "a.out")
        self.programs = self._discover_programs()
        self.current_idx = 0
        self.current_program = None
        self.current_graph_data = None
        self.baseline_cache = {}
        self.difficulty_cache = {}

        if not self.programs:
            raise RuntimeError(f"No .c files found in {dataset_dir}")

        logger.info(f"CompilerEnv initialized with {len(self.programs)} programs")

    def _discover_programs(self):
        """Find all .c files in the dataset directory."""
        pattern = os.path.join(self.dataset_dir, "**", "*.c")
        programs = sorted(glob.glob(pattern, recursive=True))
        return programs

    def reset(self, program_path=None):
        """
        Pick the next program (or specified one), generate IR, extract CFG, return graph data.
        """
        if program_path is not None:
            self.current_program = program_path
        else:
            self.current_program = self.programs[self.current_idx % len(self.programs)]
            self.current_idx += 1

        # Generate LLVM IR
        generate_llvm_ir(self.current_program, self.ir_output)

        # Extract CFG with full analysis
        blocks = extract_basic_blocks(self.ir_output)
        edges = extract_edges(blocks)
        export_cfg(blocks, edges, self.cfg_output)

        # Load as graph
        self.current_graph_data = load_graph(self.cfg_output)

        # Cache baseline time
        if self.current_program not in self.baseline_cache:
            compile_c(self.current_program, self.binary_output, "-O0")
            baseline_t = measure_execution_time(f"./{self.binary_output}")
            if baseline_t is None or baseline_t <= 0:
                baseline_t = 1e-6
            self.baseline_cache[self.current_program] = baseline_t

        return self.current_graph_data

    def step(self, action_idx):
        """
        Compile with the chosen flag, benchmark, compute reward.
        Returns: (graph_data, reward, done, info)
        """
        opt_flag = ACTIONS[action_idx]

        compile_c(self.current_program, self.binary_output, opt_flag)
        exec_time = measure_execution_time(f"./{self.binary_output}")

        baseline_time = self.baseline_cache[self.current_program]

        if exec_time is None or exec_time <= 0:
            reward = -1.0
            speedup = 0.0
        else:
            speedup = baseline_time / exec_time
            reward = speedup - 1.0
            # Clip reward to reduce variance from outlier speedups
            reward = max(-2.0, min(reward, 5.0))

        done = True

        info = {
            "program": os.path.basename(self.current_program),
            "opt_flag": opt_flag,
            "exec_time": exec_time,
            "baseline_time": baseline_time,
            "speedup": speedup,
        }

        return self.current_graph_data, reward, done, info

    def get_program_difficulty(self, program_path):
        """
        Compute a difficulty score for curriculum learning.
        Heuristic: n_blocks * cyclomatic_complexity.
        """
        if program_path in self.difficulty_cache:
            return self.difficulty_cache[program_path]

        try:
            generate_llvm_ir(program_path, self.ir_output)
            blocks = extract_basic_blocks(self.ir_output)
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
        return len(ACTIONS)

    def close(self):
        """Clean up temporary files."""
        import shutil
        if hasattr(self, '_tmpdir') and os.path.exists(self._tmpdir):
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    def __del__(self):
        self.close()

