import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from scripts.eval_pretrain_boundaries import documents, evaluate


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return [int(token) for token in text.split()]


class PositionModel(torch.nn.Module):
    device = torch.device("cpu")
    config = SimpleNamespace(max_position_embeddings=12)

    def forward(self, ids, logits_to_keep=0):
        logits = torch.zeros(*ids.shape, 8)
        logits[:, :, 3] = 2
        if ids.shape[1] >= 4:
            logits[:, 3, 2] = 3
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    def generate(self, inputs, max_new_tokens, do_sample, eos_token_id, use_cache):
        assert not do_sample and use_cache
        finished = torch.zeros(len(inputs), dtype=torch.bool)
        for _ in range(max_new_tokens):
            nxt = self(inputs, logits_to_keep=1).logits[:, -1].argmax(-1)
            nxt[finished] = eos_token_id
            inputs = torch.cat([inputs, nxt[:, None]], dim=1)
            finished |= nxt.eq(eos_token_id)
            if finished.all():
                break
        return inputs


class PretrainBoundaryEvaluationTests(unittest.TestCase):
    def test_true_ends_and_early_eos_have_independent_denominators(self):
        # The final row has exactly two real continuations after a length-four prompt.
        rows = ["", "3", "3 3 3", "3 2 3", "3 3 3 3 3"]
        expected = evaluate(PositionModel(), Tokenizer(), iter(rows), [3,4,8,3], 2, 1, 4)
        batched = evaluate(PositionModel(), Tokenizer(), rows, [3,4,8], 2, 5, 4)
        self.assertEqual(expected, batched)
        self.assertEqual(expected["documents_read"], 5)
        self.assertEqual(expected["rows_with_boundary_markers_skipped"], 1)
        ends = expected["natural_end"]
        self.assertEqual((ends["documents"], ends["eos_top1"]), (3, 1))
        common = math.log(math.exp(2) + 7)
        rare = math.log(math.exp(3) + math.exp(2) + 6)
        self.assertAlmostEqual(ends["mean_eos_nll"], (2*common + rare-3)/3, places=6)
        a,b,c = expected["prefixes"]
        self.assertEqual((a["documents"],a["early_eos"],a["gold_tokens"]), (1,1,2))
        self.assertEqual(a["first_eos_by_step"], [0,1])
        self.assertEqual(b["first_eos_by_step"], [1,0])
        self.assertEqual(b["gold_context_eos_top1_by_step"], [1,0])
        self.assertAlmostEqual(a["mean_gold_nll"], (common + rare - 4)/2, places=6)
        self.assertEqual(c["documents"], 0)
        self.assertIsNone(c["mean_gold_nll"])

    def test_empty_denominators_and_context_limits(self):
        model, tok = PositionModel(), Tokenizer()
        result = evaluate(model, tok, ["1 3", "3 0"], [3], 2)
        self.assertEqual(result["rows_with_boundary_markers_skipped"], 2)
        self.assertIsNone(result["natural_end"]["mean_eos_nll"])
        self.assertEqual(result["prefixes"][0]["first_eos_by_step"], [0,0])
        for lengths,horizon,batch,end in (([],2,1,8),([0],2,1,8),([3],0,1,8),([3],2,0,8),
                                          ([12],2,1,8),([1],1,1,0),([1],1,1,13)):
            with self.subTest(lengths=lengths,horizon=horizon,batch=batch,end=end), self.assertRaises(ValueError):
                evaluate(model, tok, [], lengths, horizon, batch, end)
        self.assertEqual(evaluate(model,tok,[],[12],1)["prefixes"][0]["documents"],0)

    def test_jsonl_document_errors_identify_the_input_line(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "documents.jsonl"
            for bad in ("invalid", json.dumps({"text": 7}), "[]"):
                p.write_text('\n{"text":""}\n' + bad, encoding="utf-8-sig")
                rows = documents(p)
                self.assertEqual(next(rows), "")
                with self.assertRaisesRegex(ValueError, "line 3"):
                    next(rows)


if __name__ == "__main__":
    unittest.main()
