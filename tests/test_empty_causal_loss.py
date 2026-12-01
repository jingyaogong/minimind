import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from dataset.lm_dataset import SFTDataset
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


class EmptyCausalLossTest(unittest.TestCase):
    def make_model(self, vocab_size=64):
        return MiniMindForCausalLM(MiniMindConfig(
            hidden_size=32, num_hidden_layers=1, vocab_size=vocab_size, num_attention_heads=2,
            num_key_value_heads=1, intermediate_size=64, max_position_embeddings=128,
        )).eval()

    def test_long_prompt_without_supervised_tokens_can_backpropagate(self):
        tokenizer = AutoTokenizer.from_pretrained(str(Path(__file__).resolve().parents[1] / "model"))
        dataset = object.__new__(SFTDataset)
        dataset.tokenizer = tokenizer
        dataset.max_length = 16
        dataset.bos_id = tokenizer(f"{tokenizer.bos_token}assistant\n", add_special_tokens=False).input_ids
        dataset.eos_id = tokenizer(f"{tokenizer.eos_token}\n", add_special_tokens=False).input_ids
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": "很长的前缀" * 50}, {"role": "assistant", "content": "回答"}],
            tokenize=False, add_generation_prompt=False,
        )
        ids = tokenizer(text).input_ids[:dataset.max_length]
        labels = torch.tensor([dataset.generate_labels(ids)])
        self.assertTrue(labels.eq(-100).all())
        model = self.make_model(len(tokenizer))
        loss = model(torch.tensor([ids]), labels=labels).loss
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertTrue(gradients)
        self.assertTrue(all(torch.count_nonzero(g).item() == 0 for g in gradients))

    def test_mixed_batch_matches_mean_over_all_supervised_tokens(self):
        torch.manual_seed(8)
        model = self.make_model()
        inputs = torch.randint(0, 64, (3, 8))
        labels = inputs.clone()
        labels[0] = -100
        labels[1, :5] = -100
        result = model(inputs, labels=labels)
        reference = F.cross_entropy(result.logits[:, :-1].reshape(-1, 64), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(result.loss, reference)
        actual = torch.autograd.grad(result.loss, model.lm_head.weight, retain_graph=True)[0]
        expected = torch.autograd.grad(reference, model.lm_head.weight)[0]
        torch.testing.assert_close(actual, expected)

    def test_one_token_has_no_next_token_target(self):
        model = self.make_model()
        ids = torch.tensor([[3]])
        self.assertEqual(model(ids, labels=ids).loss.item(), 0.0)


if __name__ == "__main__":
    unittest.main()
