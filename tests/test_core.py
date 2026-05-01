"""
Unit and integration tests for EvoCode.
"""
import os
import json
import tempfile
import pytest
import torch

from neuralc.models.graph_builder import INPUT_DIM


# ============================================================
# Test: CFG extraction from LLVM IR
# ============================================================

SAMPLE_IR = """\
define i32 @main() {
entry:
  %sum = alloca i32
  store i32 0, i32* %sum
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %val = load i32, i32* %sum
  %add = add i32 %val, %i
  store i32 %add, i32* %sum
  %inc = add i32 %i, 1
  %cmp = icmp slt i32 %inc, 100
  br i1 %cmp, label %loop, label %exit

exit:
  %result = load i32, i32* %sum
  ret i32 %result
}
"""

MULTI_FUNC_IR = """\
define i32 @helper(i32 %x) {
entry:
  %r = add i32 %x, 1
  ret i32 %r
}

define i32 @main() {
entry:
  %v = call i32 @helper(i32 5)
  ret i32 %v
}
"""


class TestCFGExtraction:
    def test_extract_basic_blocks(self):
        from neuralc.analysis.cfg import extract_basic_blocks
        with tempfile.NamedTemporaryFile(suffix=".ll", mode="w", delete=False) as f:
            f.write(SAMPLE_IR)
            f.flush()
            blocks = extract_basic_blocks(f.name)
        os.unlink(f.name)

        labels = [b["label"] for b in blocks]
        assert "entry" in labels
        assert "loop" in labels
        assert "exit" in labels
        assert len(blocks) >= 3

    def test_extract_edges(self):
        from neuralc.analysis.cfg import extract_basic_blocks, extract_edges
        with tempfile.NamedTemporaryFile(suffix=".ll", mode="w", delete=False) as f:
            f.write(SAMPLE_IR)
            f.flush()
            blocks = extract_basic_blocks(f.name)
        os.unlink(f.name)

        edges = extract_edges(blocks)
        assert ("entry", "loop") in edges
        assert ("loop", "exit") in edges
        assert ("loop", "loop") in edges

    def test_export_and_load_cfg(self):
        from neuralc.analysis.cfg import extract_basic_blocks, extract_edges, export_cfg
        from neuralc.models.graph_builder import load_graph

        with tempfile.NamedTemporaryFile(suffix=".ll", mode="w", delete=False) as ir_f:
            ir_f.write(SAMPLE_IR)
            ir_f.flush()
            blocks = extract_basic_blocks(ir_f.name)
        os.unlink(ir_f.name)

        edges = extract_edges(blocks)

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as cfg_f:
            cfg_path = cfg_f.name

        export_cfg(blocks, edges, cfg_path)
        graph_data = load_graph(cfg_path)
        os.unlink(cfg_path)

        assert graph_data.x.shape[0] >= 3
        assert graph_data.x.shape[1] == INPUT_DIM
        assert graph_data.edge_index.shape[0] == 2
        assert graph_data.edge_index.shape[1] > 0
        assert graph_data.edge_attr is not None

    def test_block_features_have_expected_keys(self):
        from neuralc.analysis.cfg import extract_basic_blocks, compute_block_features

        with tempfile.NamedTemporaryFile(suffix=".ll", mode="w", delete=False) as f:
            f.write(SAMPLE_IR)
            f.flush()
            blocks = extract_basic_blocks(f.name)
        os.unlink(f.name)

        feat = compute_block_features(blocks[0])
        expected_keys = [
            "n_instructions", "n_arithmetic", "n_memory", "n_branches",
            "n_calls", "n_comparisons", "n_phi", "n_cast", "has_return",
            "n_defs", "n_uses", "n_live_in_estimate",
            "loop_depth", "loop_body_size", "n_loop_exits", "is_loop_header",
            "n_successors", "n_predecessors", "n_select", "n_gep",
            "function_id"
        ]
        for key in expected_keys:
            assert key in feat, f"Missing feature: {key}"

    def test_per_function_tracking(self):
        """Blocks should have function_id and function_name attributes."""
        from neuralc.analysis.cfg import extract_basic_blocks
        with tempfile.NamedTemporaryFile(suffix=".ll", mode="w", delete=False) as f:
            f.write(MULTI_FUNC_IR)
            f.flush()
            blocks = extract_basic_blocks(f.name)
        os.unlink(f.name)

        func_ids = set(b.get("function_id") for b in blocks)
        func_names = set(b.get("function_name") for b in blocks)
        assert len(func_ids) == 2, f"Expected 2 functions, got {func_ids}"
        assert "helper" in func_names
        assert "main" in func_names


# ============================================================
# Test: Rollout buffer
# ============================================================

class TestRolloutBuffer:
    def test_compute_returns_and_advantages(self):
        from neuralc.rl.optimizer_agent import RolloutBuffer

        buf = RolloutBuffer()
        for i in range(3):
            buf.push(
                graph_data=None, action=0, log_prob=-1.0,
                value=float(i), reward=1.0, done=(i == 2)
            )

        returns, advantages = buf.compute_returns_and_advantages(gamma=0.99, gae_lambda=0.95)
        assert returns.shape == (3,)
        assert advantages.shape == (3,)
        assert abs(advantages.mean().item()) < 1e-5

    def test_clear(self):
        from neuralc.rl.optimizer_agent import RolloutBuffer

        buf = RolloutBuffer()
        buf.push(None, 0, 0.0, 0.0, 1.0, True)
        assert len(buf) == 1
        buf.clear()
        assert len(buf) == 0


# ============================================================
# Test: Policy network forward pass
# ============================================================

class TestPolicyNetwork:
    def test_forward_pass_shapes(self):
        from neuralc.models.policy_network import PolicyNetwork
        from torch_geometric.data import Data

        net = PolicyNetwork(input_dim=INPUT_DIM, n_actions=4)
        x = torch.randn(5, INPUT_DIM)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_attr = torch.randn(4, 3)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        logits, value, embedding = net(data)
        assert logits.shape == (1, 4)
        assert value.shape == (1, 1)
        assert embedding.shape[1] == 32

    def test_forward_pass_multistep_actions(self):
        """Test with expanded action space (pass-level)."""
        from neuralc.models.policy_network import PolicyNetwork
        from neuralc.rl.multistep_env import N_ACTIONS
        from torch_geometric.data import Data

        net = PolicyNetwork(input_dim=INPUT_DIM, n_actions=N_ACTIONS)
        x = torch.randn(5, INPUT_DIM)
        edge_index = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long)
        edge_attr = torch.randn(4, 3)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        logits, value, embedding = net(data)
        assert logits.shape == (1, N_ACTIONS)
        assert value.shape == (1, 1)


# ============================================================
# Test: PPO Agent
# ============================================================

class TestPPOAgent:
    def test_select_action(self):
        from neuralc.rl.optimizer_agent import PPOAgent
        from torch_geometric.data import Data

        agent = PPOAgent(input_dim=INPUT_DIM, n_actions=4)
        x = torch.randn(3, INPUT_DIM)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_attr = torch.randn(2, 3)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        action, log_prob, value = agent.select_action(data)
        assert 0 <= action < 4
        assert isinstance(log_prob, float)
        assert isinstance(value, float)

    def test_select_action_multistep(self):
        """Test agent with pass-level action space."""
        from neuralc.rl.optimizer_agent import PPOAgent
        from neuralc.rl.multistep_env import N_ACTIONS
        from torch_geometric.data import Data

        agent = PPOAgent(input_dim=INPUT_DIM, n_actions=N_ACTIONS)
        x = torch.randn(3, INPUT_DIM)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_attr = torch.randn(2, 3)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        action, log_prob, value = agent.select_action(data)
        assert 0 <= action < N_ACTIONS
        assert isinstance(log_prob, float)

    def test_save_load_roundtrip(self):
        from neuralc.rl.optimizer_agent import PPOAgent

        agent = PPOAgent(input_dim=INPUT_DIM, n_actions=4)
        with tempfile.NamedTemporaryFile(suffix=".pth", delete=False) as f:
            path = f.name

        agent.save(path)
        agent2 = PPOAgent(input_dim=INPUT_DIM, n_actions=4)
        agent2.load(path)
        os.unlink(path)

        for p1, p2 in zip(agent.policy_net.parameters(), agent2.policy_net.parameters()):
            assert torch.allclose(p1, p2)


# ============================================================
# Test: Graph builder
# ============================================================

class TestGraphBuilder:
    def test_load_graph_v2(self):
        from neuralc.models.graph_builder import load_graph

        cfg_data = {
            "cfg_version": 2,
            "nodes": [
                {"label": "entry", "instructions": [], "features": {
                    "n_instructions": 3, "n_arithmetic": 0, "n_memory": 2,
                    "n_branches": 1, "n_calls": 0, "n_comparisons": 0,
                    "n_phi": 0, "n_cast": 0, "has_return": 0,
                    "n_defs": 2, "n_uses": 3, "n_live_in_estimate": 1,
                    "loop_depth": 0, "loop_body_size": 0, "n_loop_exits": 0,
                    "is_loop_header": 0, "n_successors": 1, "n_predecessors": 0,
                    "n_select": 0, "n_gep": 0, "function_id": 0
                }},
                {"label": "exit", "instructions": [], "features": {
                    "n_instructions": 1, "n_arithmetic": 0, "n_memory": 0,
                    "n_branches": 0, "n_calls": 0, "n_comparisons": 0,
                    "n_phi": 0, "n_cast": 0, "has_return": 1,
                    "n_defs": 0, "n_uses": 0, "n_live_in_estimate": 0,
                    "loop_depth": 0, "loop_body_size": 0, "n_loop_exits": 0,
                    "is_loop_header": 0, "n_successors": 0, "n_predecessors": 1,
                    "n_select": 0, "n_gep": 0, "function_id": 0
                }},
            ],
            "edges": [
                {"src": "entry", "dst": "exit", "type": "tree", "features": [0, 0, 0]}
            ],
        }

        with tempfile.NamedTemporaryFile(suffix=".json", mode="w", delete=False) as f:
            json.dump(cfg_data, f)
            f.flush()
            path = f.name

        graph = load_graph(path)
        os.unlink(path)

        assert graph.x.shape == (2, INPUT_DIM)
        assert graph.edge_index.shape == (2, 1)
        assert graph.edge_attr.shape == (1, 3)


# ============================================================
# Test: Multi-step environment action space
# ============================================================

class TestMultiStepEnv:
    def test_action_space(self):
        from neuralc.rl.multistep_env import PASS_ACTIONS, OPT_PASSES, N_ACTIONS
        assert PASS_ACTIONS[-1] == "stop"
        assert N_ACTIONS == len(OPT_PASSES) + 1
        assert "mem2reg" in OPT_PASSES
        assert "instcombine" in OPT_PASSES
        assert "licm" in OPT_PASSES
        assert "loop-unroll" in OPT_PASSES
        assert "inline" in OPT_PASSES

    def test_pass_actions_unique(self):
        from neuralc.rl.multistep_env import PASS_ACTIONS
        assert len(PASS_ACTIONS) == len(set(PASS_ACTIONS))



