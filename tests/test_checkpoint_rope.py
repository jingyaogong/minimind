import json
import tempfile
import unittest
from pathlib import Path

import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM, precompute_freqs_cis


class TestCheckpointRoPE(unittest.TestCase):
    def test_yarn_parameters_on_reload(self):
        config = MiniMindConfig(hidden_size=32, num_hidden_layers=1, max_position_embeddings=128)
        model = MiniMindForCausalLM(config).eval()
        tokens = torch.tensor([[1, 3, 5, 7]])
        yarn = {"factor": 4.0, "original_max_position_embeddings": 32, "attention_factor": 1.1}
        with tempfile.TemporaryDirectory() as directory, torch.inference_mode():
            model.save_pretrained(directory)
            path = Path(directory) / "config.json"
            original = json.loads(path.read_text())
            for key, type_key in (("rope_scaling", "type"), ("rope_parameters", "rope_type")):
                with self.subTest(key=key):
                    settings = {type_key: "yarn", **yarn}
                    path.write_text(json.dumps({**original, key: settings}))
                    loaded = MiniMindForCausalLM.from_pretrained(directory)
                    loaded(tokens)
                    cos, sin = precompute_freqs_cis(
                        config.head_dim, config.max_position_embeddings, config.rope_theta, settings
                    )
                    torch.testing.assert_close(loaded.model.freqs_cos, cos)
                    torch.testing.assert_close(loaded.model.freqs_sin, sin)

    def test_rotations_after_meta_initialization(self):
        config = MiniMindConfig(hidden_size=32, num_hidden_layers=1, max_position_embeddings=64)
        expected = MiniMindForCausalLM(config).eval()
        with torch.device("meta"):
            loaded = MiniMindForCausalLM(config).eval()
        loaded.to_empty(device="cpu")
        loaded.load_state_dict(expected.state_dict())
        loaded.model.freqs_cos.fill_(0.25)
        loaded.model.freqs_sin.fill_(0.75)
        tokens = torch.tensor([[1, 3, 5, 7]])
        with torch.inference_mode():
            torch.testing.assert_close(loaded(tokens).logits, expected(tokens).logits)
            torch.testing.assert_close(loaded.model.freqs_cos, expected.model.freqs_cos)
            torch.testing.assert_close(loaded.model.freqs_sin, expected.model.freqs_sin)

    def test_default_and_native_switch(self):
        self.assertIsNone(MiniMindConfig().rope_scaling)
        self.assertIsNone(MiniMindConfig(rope_parameters={"rope_type": "default"}).rope_scaling)
        self.assertEqual(MiniMindConfig(inference_rope_scaling=True).rope_scaling["factor"], 16)
