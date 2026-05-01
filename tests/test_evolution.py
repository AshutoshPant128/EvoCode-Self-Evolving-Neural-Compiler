"""
Tests for Tier C: self-evolution, curiosity, confidence, knowledge base.
"""
import os
import json
import tempfile
import pytest
import torch
import math

from neuralc.models.graph_builder import INPUT_DIM


class TestConfidenceEstimator:
    def test_confidence_range(self):
        from neuralc.evolution import ConfidenceEstimator
        ce = ConfidenceEstimator(n_actions=25)
        # Uniform logits → low confidence
        uniform = torch.zeros(1, 25)
        conf = ce.compute_confidence(uniform)
        assert 0.0 <= conf <= 0.15  # near zero
        # Concentrated logits → high confidence
        peaked = torch.full((1, 25), -100.0)
        peaked[0, 5] = 10.0
        conf = ce.compute_confidence(peaked)
        assert conf > 0.8

    def test_should_fallback_uniform(self):
        from neuralc.evolution import ConfidenceEstimator
        ce = ConfidenceEstimator(n_actions=25)
        uniform = torch.zeros(1, 25)
        assert ce.should_fallback(uniform) is True

    def test_should_not_fallback_peaked(self):
        from neuralc.evolution import ConfidenceEstimator
        ce = ConfidenceEstimator(n_actions=25)
        peaked = torch.full((1, 25), -100.0)
        peaked[0, 0] = 10.0
        assert ce.should_fallback(peaked) is False


class TestExperienceLogger:
    def test_log_and_load(self):
        from neuralc.evolution import ExperienceLogger
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "test_log.csv")
            logger = ExperienceLogger(log_path=path)
            logger.log(program="test.c", speedup=1.5, confidence=0.8,
                       used_fallback=False, n_passes=3)
            logger.log(program="test2.c", speedup=2.0, confidence=0.9,
                       used_fallback=True, n_passes=5)
            records = logger.load_all()
            assert len(records) == 2
            assert records[0]["program"] == "test.c"


class TestPersistentReplayBuffer:
    def test_add_and_sample(self):
        from neuralc.evolution import PersistentReplayBuffer
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "replay.json")
            buf = PersistentReplayBuffer(buffer_path=path, max_size=100)
            for i in range(10):
                buf.add(f"prog_{i}.c", ["mem2reg", "dce"], float(i), 1.0 + i * 0.1)
            assert len(buf) == 10
            samples = buf.sample(5)
            assert len(samples) == 5
            best = buf.get_best_sequences(3)
            assert len(best) == 3
            assert best[0]["reward"] >= best[1]["reward"]

    def test_persistence(self):
        from neuralc.evolution import PersistentReplayBuffer
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "replay.json")
            buf1 = PersistentReplayBuffer(buffer_path=path)
            buf1.add("test.c", ["mem2reg"], 1.0, 1.5)
            del buf1
            buf2 = PersistentReplayBuffer(buffer_path=path)
            assert len(buf2) == 1
            assert buf2.buffer[0]["program"] == "test.c"


class TestPassSequenceKB:
    def test_canonical_sequences(self):
        from neuralc.evolution import PassSequenceKB
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "kb.json")
            kb = PassSequenceKB(kb_path=path)
            seq = kb.get_canonical("loop_heavy")
            assert "licm" in seq
            assert "loop-unroll" in seq
            seq = kb.get_canonical("general")
            assert "mem2reg" in seq

    def test_record_and_retrieve(self):
        from neuralc.evolution import PassSequenceKB
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "kb.json")
            kb = PassSequenceKB(kb_path=path)
            kb.record("test.c", ["mem2reg", "dce"], 2.0, 30.0)
            best = kb.get_best_for_program("test.c")
            assert best == ["mem2reg", "dce"]

    def test_classify_program(self):
        from neuralc.evolution import PassSequenceKB
        kb = PassSequenceKB.__new__(PassSequenceKB)
        assert kb.classify_program({"loop_depth": 2}) == "loop_heavy"
        assert kb.classify_program({"n_calls": 5}) == "function_heavy"
        assert kb.classify_program({"n_memory": 10, "n_arithmetic": 2}) == "memory_heavy"
        assert kb.classify_program({}) == "general"


class TestCountBasedExploration:
    def test_bonus_decreases_with_visits(self):
        from neuralc.evolution.curiosity import CountBasedExploration
        explorer = CountBasedExploration(n_actions=25, beta=1.0)
        emb = torch.randn(1, 32)
        b1 = explorer.update(emb, 0)
        b2 = explorer.update(emb, 0)
        b3 = explorer.update(emb, 0)
        assert b1 > b2 > b3  # bonus decreases

    def test_novel_actions_get_higher_bonus(self):
        from neuralc.evolution.curiosity import CountBasedExploration
        explorer = CountBasedExploration(n_actions=25, beta=1.0)
        emb = torch.randn(1, 32)
        # Visit action 0 many times
        for _ in range(10):
            explorer.update(emb, 0)
        # Action 1 is novel
        bonus_novel = explorer.compute_bonus(emb, 1)
        bonus_known = explorer.compute_bonus(emb, 0)
        assert bonus_novel > bonus_known


class TestEmbeddingNoveltyDetector:
    def test_novelty_score(self):
        from neuralc.evolution.curiosity import EmbeddingNoveltyDetector
        detector = EmbeddingNoveltyDetector(embedding_dim=32)
        # First few updates establish baseline
        for _ in range(10):
            detector.update(torch.randn(1, 32) * 0.1)
        # A very different embedding should be novel
        normal = detector.get_novelty(torch.randn(1, 32) * 0.1)
        outlier = detector.get_novelty(torch.ones(1, 32) * 100)
        assert outlier > normal


class TestEntropyScheduler:
    def test_decay(self):
        from neuralc.evolution.curiosity import EntropyScheduler
        sched = EntropyScheduler(base_entropy_coef=0.05, warmup_steps=5)
        # During warmup, stays at base
        coeffs = [sched.get_coef() for _ in range(5)]
        assert all(c == 0.05 for c in coeffs)
        # After warmup, decays
        for _ in range(100):
            sched.get_coef()
        late = sched.get_coef()
        assert late < 0.05


class TestCuriosityDrivenPPO:
    def test_action_with_curiosity(self):
        from neuralc.evolution.curiosity import CuriosityDrivenPPO
        from neuralc.rl.optimizer_agent import PPOAgent
        from neuralc.rl.multistep_env import N_ACTIONS
        from torch_geometric.data import Data

        agent = PPOAgent(input_dim=INPUT_DIM, n_actions=N_ACTIONS)
        cppo = CuriosityDrivenPPO(agent, N_ACTIONS)

        x = torch.randn(3, INPUT_DIM)
        edge_index = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
        edge_attr = torch.randn(2, 3)
        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

        action, log_prob, value, emb, intrinsic = cppo.select_action_with_curiosity(data)
        assert 0 <= action < N_ACTIONS
        assert intrinsic >= 0
        assert emb is not None

