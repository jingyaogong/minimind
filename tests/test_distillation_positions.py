import copy
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from trainer import train_distillation as trainer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
import torch
import torch.nn.functional as F


def make_model(vocab_size, moe=False):
    config = MiniMindConfig(hidden_size=32, num_hidden_layers=1, vocab_size=vocab_size, num_attention_heads=2,
                            num_key_value_heads=1, intermediate_size=48, moe_intermediate_size=48,
                            max_position_embeddings=32, use_moe=moe, num_experts=2)
    return MiniMindForCausalLM(config)


class DistillationPositionTests(unittest.TestCase):
    def check_batch(self, labels, alpha=0.5, moe=False, with_teacher=True, use_selected=True):
        torch.manual_seed(4)
        x = torch.randint(0, 31, labels.shape)
        student = make_model(32, moe)
        reference = copy.deepcopy(student)
        teacher = make_model(40).eval() if with_teacher else None
        shifted = labels[:, 1:]
        supervised = shifted.ne(-100)
        prediction = reference(x)
        logits = prediction.logits[:, :-1]
        flat_ce = F.cross_entropy(logits.reshape(-1, 32), shifted.reshape(-1), ignore_index=-100, reduction="none")
        ce = (flat_ce * supervised.flatten()).sum() / supervised.sum().clamp_min(1)
        kl = logits.sum() * 0
        if with_teacher and supervised.any():
            with torch.no_grad():
                distribution = (teacher(x).logits[:, :-1, :32][supervised] / 1.5).softmax(-1)
            kl = 1.5**2 * F.kl_div((logits[supervised] / 1.5).log_softmax(-1), distribution, reduction="batchmean")
        expected = alpha * (ce + prediction.aux_loss) + (1-alpha) * kl
        expected.backward()

        # Observe the real lm_head inputs as well as gradients and the logged training losses.
        shapes = []
        def observe(module, inputs):
            shapes.append(tuple(inputs[0].shape[:2]))
        student.lm_head.register_forward_pre_hook(observe)
        if teacher is not None:
            teacher.lm_head.register_forward_pre_hook(observe)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.01)
        captured = {}
        def capture(opt, args, kwargs):
            captured.update({k: p.grad.detach().clone() for k, p in student.named_parameters() if p.grad is not None})
        optimizer.register_step_pre_hook(capture)
        settings = SimpleNamespace(device="cpu", epochs=1, learning_rate=0.01, warmup_ratio=0, grad_clip=1e6,
                                   accumulation_steps=1, log_interval=1, save_interval=10)
        log = Mock()
        with patch.multiple(trainer, create=True, args=settings, model=student, optimizer=optimizer,
                            autocast_ctx=nullcontext(), scaler=torch.amp.GradScaler(enabled=False),
                            Logger=Mock(), is_main_process=lambda: False):
            # An omitted option exercises the original full-projection path.
            kwargs = {"supervised_logits": True} if use_selected else {}
            trainer.train_epoch(0, [(x, labels)], 1, teacher, student.config, wandb=log, alpha=alpha, temperature=1.5, **kwargs)
        metrics = log.log.call_args.args[0]
        self.assertAlmostEqual(metrics["ce_loss"], ce.item(), places=5)
        self.assertAlmostEqual(metrics["distill_loss"], kl.item(), places=5)
        self.assertAlmostEqual(metrics["loss"], expected.item(), places=5)
        for name, param in reference.named_parameters():
            if param.grad is not None:
                torch.testing.assert_close(captured[name], param.grad, atol=2e-6, rtol=2e-5, msg=lambda m: name+"\n"+m)
        head_calls = 1 + int(with_teacher and (not use_selected or bool(supervised.any())))
        shape = (int(supervised.sum()), student.config.hidden_size) if use_selected else tuple(labels.shape)
        self.assertEqual(shapes, [shape] * head_calls)
        if teacher is not None:
            self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_distinct_positions_shared_positions_and_ignored_row(self):
        self.check_batch(torch.tensor([[19, 5, -100, -100, 3, 2, -100],
                                       [-100, -100, 6, -100, 7, -100, -100],
                                       [-100, -100, -100, -100, -100, -100, -100]]))

    def test_all_ignored_batch_is_finite_and_differentiable(self):
        self.check_batch(torch.full((2, 7), -100))
        self.check_batch(torch.full((2, 7), -100), alpha=0.25, moe=True)

    def test_dense_positions_with_moe_and_unequal_vocabularies(self):
        self.check_batch(torch.tensor([[7, 2, 4, 3, 5], [1, 2, 8, 6, 7]]), alpha=0.25, moe=True)

    def test_ce_only_without_teacher_and_last_target(self):
        self.check_batch(torch.tensor([[-100, -100, -100, -100, 2]]), alpha=1, with_teacher=False)

    def test_omitted_flag_keeps_full_projection_and_native_loss(self):
        self.check_batch(torch.tensor([[1, 3, -100, 2], [-100, -100, 8, -100]]), use_selected=False)
        self.check_batch(torch.full((2,4),-100), use_selected=False)

    def test_model_preserves_full_suffix_and_shared_column_logits(self):
        model = make_model(32).eval()
        ids = torch.tensor([[2, 4, 3, 8], [1, 3, 4, 2]])
        with torch.no_grad():
            full = model(ids).logits
            torch.testing.assert_close(model(ids, logits_to_keep=2).logits, full[:, -2:])
            columns = torch.tensor([1, 3])
            torch.testing.assert_close(model(ids, logits_to_keep=columns).logits, full[:, columns])
            positions = torch.tensor([5, 0, 5, 3])
            flat = model(ids, logit_indices=positions).logits
            torch.testing.assert_close(flat, full.flatten(0, 1)[positions])
            self.assertEqual(model(ids, logit_indices=positions[:0]).logits.shape, (0, 32))
            with self.assertRaisesRegex(ValueError, "logit_indices"):
                model(ids, logit_indices=positions, labels=ids)
            with self.assertRaisesRegex(ValueError, "logit_indices"):
                model(ids, logit_indices=positions, logits_to_keep=columns)


if __name__ == "__main__":
    unittest.main()
