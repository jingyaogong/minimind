"""CPU 验收器。默认检查学生实现；--self-test 只检查验收器自身。

这里包含参考计算，建议先做 student_ops.py，再看本文件。
没有加载 MiniMind 权重、下载数据或启动训练的副作用。
"""

import argparse
import importlib.util
import math
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


DTYPE = torch.float64


def tensor(data, grad=False):
    return torch.tensor(data, dtype=DTYPE, requires_grad=grad)


def close(actual, expected, message, atol=1e-9, rtol=1e-7):
    if not isinstance(actual, torch.Tensor):
        raise AssertionError(f"{message}: 返回值须为 Tensor，保持梯度")
    expected = torch.as_tensor(expected, dtype=actual.dtype, device=actual.device)
    if actual.shape != expected.shape:
        raise AssertionError(f"{message}: shape {actual.shape} != {expected.shape}")
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except AssertionError as exc:
        raise AssertionError(message + "\n" + str(exc)) from exc


def raises_value_error(call, message):
    try:
        call()
    except ValueError:
        return
    raise AssertionError(message + ": 应抛出 ValueError")


def test_loss(fn):
    logits = tensor([[[8., 0., -1.], [0., 7., -2.], [-1., 0., 6.],
                      [9., -3., 2.]],
                     [[-2., 6., 1.], [5., -2., 0.], [0., 4., -1.],
                      [1., 2., 3.]]], grad=True)
    labels = torch.tensor([[2, 0, 1, -100], [0, 1, -100, 1]])
    expected = torch.stack([
        logits[0, 0].logsumexp(0) - logits[0, 0, 0],
        logits[0, 1].logsumexp(0) - logits[0, 1, 1],
        logits[1, 0].logsumexp(0) - logits[1, 0, 1],
        logits[1, 2].logsumexp(0) - logits[1, 2, 1],
    ]).mean()
    actual = fn(logits, labels)
    close(actual, expected, "shift 必须匹配 t -> t+1，并只平均有效标签")
    actual.backward()
    close(logits.grad[:, -1], torch.zeros_like(logits[:, -1]), "最后位置 logits 不应有 CE 梯度")
    close(logits.grad[0, 2], torch.zeros(3, dtype=DTYPE), "忽略位置不应有梯度")
    if logits.grad[0, 0].abs().sum() == 0:
        raise AssertionError("有效位置必须保留梯度")
    labels2 = labels.clone()
    labels2[:, 0] = -100
    close(fn(logits.detach(), labels2), actual.detach(), "labels[:,0] 不应参与 loss")
    raises_value_error(lambda: fn(logits.detach(), torch.full_like(labels, -100)),
                       "全空监督标签不能静默返回 NaN 或 0")
    raises_value_error(lambda: fn(logits.detach()[:, :1], labels[:, :1]),
                       "长度 1 经 shift 后没有目标")


def test_mask(fn):
    values = tensor([[1., 3., 999999.], [9., -999999., -999999.]], grad=True)
    mask = torch.tensor([[True, True, False], [True, False, False]])
    result = fn(values, mask)
    close(result, 13. / 3., "按 3 个有效 token 平均，不能先按序列平均")
    result.backward()
    close(values.grad, tensor([[1/3, 1/3, 0.], [1/3, 0., 0.]]),
          "mask 后的有效梯度及无效位置梯度错误")
    close(fn(tensor([2., 4., 6.]), torch.ones(3, dtype=torch.bool)), 4.,
          "全部有效时退化为普通平均")
    raises_value_error(lambda: fn(values.detach(), torch.zeros_like(mask)), "全空 mask")


def test_cache(fn):
    result = fn(1, 8, 1024, 4, 96, 2)
    if type(result) is not int or result != 12582912:
        raise AssertionError("默认 Dense 参数的理想 FP16 KV：12,582,912 bytes = 12 MiB")
    if fn(1, 8, 1024, 8, 96, 2) != result * 2:
        raise AssertionError("KV 头数翻倍应令缓存翻倍")
    if fn(3, 8, 2048, 4, 96, 4) != result * 12:
        raise AssertionError("batch、长度和元素字节数均为线性因素")
    if fn(1, 8, 0, 4, 96, 2) != 0:
        raise AssertionError("空序列缓存为 0")


def test_lora(fn):
    x = tensor([[[1., 2., -1.], [0., 3., 2.]], [[2., 0., 1.], [4., 1., -2.]]])
    A = tensor([[1., 0.], [0., 2.], [1., -1.]])
    B = tensor([[1., 0., 2., -1.], [0., 3., -1., 2.]])
    expected = F.linear(F.linear(x, A.T), B.T)
    close(fn(x, A, B), expected, "LoRA 矩阵方向或前导维度错误")
    base_weight = torch.arange(12, dtype=DTYPE).reshape(4, 3) / 10
    close(F.linear(x, base_weight) + fn(x, A, B), F.linear(x, base_weight + B.T @ A.T),
          "分支结果应与合并权重等价")
    A0 = A.clone().requires_grad_()
    B0 = torch.zeros_like(B, requires_grad=True)
    result = fn(x, A0, B0)
    close(result, torch.zeros_like(expected), "B=0 时初始增量必须为 0")
    result.sum().backward()
    close(A0.grad, torch.zeros_like(A0), "B=0 的首步 A 梯度应为 0")
    if B0.grad is None or B0.grad.abs().sum() == 0:
        raise AssertionError("A 非零、B=0 时首步 B 应能收到非零梯度")


def test_kd(fn):
    student = tensor([[[2., -1., 0.], [0., 0., 0.]], [[-2., 1., 3.], [8., -8., 0.]]], grad=True)
    teacher = tensor([[[0., 2., -1.], [9., -9., 0.]], [[3., 0., -1.], [-8., 8., 0.]]], grad=True)
    mask = torch.tensor([[True, False], [True, False]])
    temp = 2.5
    p = (teacher.detach()[mask] / temp).softmax(-1)
    logq = (student.detach()[mask] / temp).log_softmax(-1)
    expected = (p * (p.log() - logq)).sum(-1).mean() * temp * temp
    actual = fn(student, teacher, mask, temp)
    close(actual, expected, "应为 KL(teacher || student)，对词表求和、有效 token 平均并乘 T^2")
    actual.backward()
    if teacher.grad is not None:
        raise AssertionError("teacher 必须 detach 或在 no_grad 下形成目标分布")
    close(student.grad[~mask], torch.zeros_like(student.grad[~mask]), "无效 token 不应收到蒸馏梯度")
    if student.grad[mask].abs().sum() == 0:
        raise AssertionError("student 必须收到蒸馏梯度")
    close(fn(teacher.detach(), teacher.detach(), mask, 1.), 0., "相同分布的 KL 应近似 0")
    raises_value_error(lambda: fn(student.detach(), teacher.detach(), mask, 0.), "温度 0")
    raises_value_error(lambda: fn(student.detach(), teacher.detach(), torch.zeros_like(mask), 1.), "全空蒸馏 mask")


def test_dpo(fn):
    chosen = tensor([-3., -7.], grad=True)
    rejected = tensor([-5., -8.], grad=True)
    ref_chosen = chosen.detach().clone()
    ref_rejected = rejected.detach().clone()
    baseline = fn(chosen, rejected, ref_chosen, ref_rejected, .1)
    close(baseline, math.log(2), "policy=reference 时 DPO loss 应为 ln(2)")
    baseline.backward()
    if not bool((chosen.grad < 0).all() and (rejected.grad > 0).all()):
        raise AssertionError("梯度下降应提高 chosen logp，降低 rejected logp")
    better = fn(chosen.detach() + 1., rejected.detach(), ref_chosen, ref_rejected, .1)
    if not better < baseline.detach():
        raise AssertionError("相对 reference 提高 chosen 的概率应降低 loss")
    # 两条样本一好一坏；极端 logits 的 sigmoid+log 实现会溢出。
    extreme = fn(tensor([-20000., 0.]), tensor([0., -20000.]),
                 tensor([0., 0.]), tensor([0., 0.]), .1)
    close(extreme, 1000., "极端偏好差值仍应有限，使用稳定 logistic loss")
    raises_value_error(lambda: fn(chosen, rejected, ref_chosen, ref_rejected, 0.), "beta 0")


def test_grpo(fn):
    rewards = tensor([0., 2., 10., 14., 7., 7.])
    result = fn(rewards, 2, 1e-4)
    close(result, tensor([-1/1.0001, 1/1.0001, -2/2.0001, 2/2.0001, 0., 0.]),
          "应按相邻样本分组，使用总体 std(unbiased=False)，常数组为 0")
    close(result.reshape(-1, 2).mean(-1), torch.zeros(3, dtype=DTYPE), "组内优势均值应近似 0")
    changed = rewards.clone()
    changed[2:4] += 1000.
    close(fn(changed, 2, 1e-4), result, "一组奖励平移不得改变其它组或本组优势")
    close(fn(tensor([1., 2., 3., 4.]), 4, .5),
          tensor([-1.5, -.5, .5, 1.5]) / (math.sqrt(1.25) + .5),
          "分母应为 std+eps，不能用 sqrt(var+eps)")
    raises_value_error(lambda: fn(rewards, 1, 1e-4), "本练习要求至少 2 个组内样本")
    raises_value_error(lambda: fn(rewards[:5], 2, 1e-4), "奖励数不可整除 group_size")
    raises_value_error(lambda: fn(rewards, 2, 0.), "eps 必须为正")


TESTS = {
    "loss": ("causal_lm_loss", test_loss),
    "mask": ("masked_token_mean", test_mask),
    "cache": ("kv_cache_bytes", test_cache),
    "lora": ("lora_delta", test_lora),
    "kd": ("kd_loss", test_kd),
    "dpo": ("dpo_loss", test_dpo),
    "grpo": ("group_advantages", test_grpo),
}


# 以下仅用于验证验收器；不是已完成的学生实验。
def _ref_loss(logits, labels):
    x, y = logits[..., :-1, :], labels[..., 1:]
    valid = y != -100
    if not valid.any():
        raise ValueError("no target")
    return F.cross_entropy(x[valid], y[valid])


def _ref_mask(values, mask):
    if not mask.any():
        raise ValueError("no token")
    return values[mask].mean()


def _ref_cache(batch, layers, seq_len, kv_heads, head_dim, bytes_per_element):
    return 2 * batch * layers * seq_len * kv_heads * head_dim * bytes_per_element


def _ref_lora(x, A, B):
    return (x @ A) @ B


def _ref_kd(student, teacher, mask, temperature):
    if temperature <= 0 or not mask.any():
        raise ValueError("invalid temperature or mask")
    p = F.softmax(teacher.detach()[mask] / temperature, -1)
    logq = F.log_softmax(student[mask] / temperature, -1)
    return F.kl_div(logq, p, reduction="batchmean") * temperature ** 2


def _ref_dpo(pc, pr, rc, rr, beta):
    if beta <= 0:
        raise ValueError("invalid beta")
    return F.softplus(-beta * (pc - pr - rc + rr)).mean()


def _ref_grpo(rewards, group_size, eps):
    if group_size < 2 or rewards.numel() % group_size or eps <= 0:
        raise ValueError("invalid group or eps")
    groups = rewards.reshape(-1, group_size)
    return ((groups - groups.mean(-1, keepdim=True)) /
            (groups.std(-1, unbiased=False, keepdim=True) + eps)).reshape_as(rewards)


REFERENCES = {"loss": _ref_loss, "mask": _ref_mask, "cache": _ref_cache,
              "lora": _ref_lora, "kd": _ref_kd, "dpo": _ref_dpo, "grpo": _ref_grpo}


def run_self_test():
    for name, (_, test) in TESTS.items():
        test(REFERENCES[name])
        print(f"HARNESS_PASS {name}: reference satisfies contract")
    mutants = [
        ("loss_no_shift", "loss", lambda x, y: F.cross_entropy(x.reshape(-1, x.shape[-1]), y.reshape(-1), ignore_index=-100)),
        ("mask_wrong_denominator", "mask", lambda v, m: (v * m).mean()),
        ("cache_missing_V", "cache", lambda *a: _ref_cache(*a) // 2),
        ("lora_unrequested_scaling", "lora", lambda x, a, b: _ref_lora(x, a, b) / a.shape[-1]),
        ("kd_missing_T_squared", "kd", lambda s, t, m, T: _ref_kd(s, t, m, T) / (T*T)),
        ("kd_reversed_KL", "kd", lambda s, t, m, T: F.kl_div(F.log_softmax(t.detach()[m]/T,-1), F.softmax(s[m]/T,-1), reduction="batchmean")*T*T),
        ("dpo_reversed_preference", "dpo", lambda pc, pr, rc, rr, b: _ref_dpo(pr, pc, rr, rc, b)),
        ("dpo_unstable_log_sigmoid", "dpo", lambda pc, pr, rc, rr, b: -torch.sigmoid(b*(pc-pr-rc+rr)).log().mean()),
        ("grpo_sample_std", "grpo", lambda r, g, e: ((r.reshape(-1,g)-r.reshape(-1,g).mean(-1,keepdim=True))/(r.reshape(-1,g).std(-1,unbiased=True,keepdim=True)+e)).reshape_as(r)),
        ("grpo_batch_normalization", "grpo", lambda r, g, e: (r-r.mean())/(r.std(unbiased=False)+e)),
    ]
    for name, lab, mutant in mutants:
        try:
            TESTS[lab][1](mutant)
        except (AssertionError, ValueError, RuntimeError, TypeError):
            print(f"MUTANT_REJECTED {name}")
        else:
            raise AssertionError(f"验收器未识别故意注入的错误：{name}")
    print(f"HARNESS_OK: {len(TESTS)} reference suites, {len(mutants)} injected mistakes rejected.")
    print("This checks the grader only. Student labs remain uncompleted until student_ops.py passes.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lab", choices=[*TESTS, "all"], default="all")
    parser.add_argument("--self-test", action="store_true", help="只验证验收器，不读取学生实现")
    parser.add_argument("--student", type=Path, default=Path(__file__).with_name("student_ops.py"),
                        help="待验收的 Python 文件；默认使用验收器同目录的 student_ops.py，相对路径按当前工作目录解析")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if args.self_test:
        return run_self_test()
    path = args.student.expanduser().resolve()
    if not path.is_file():
        parser.error(f"找不到学生实现文件：{path}")
    spec = importlib.util.spec_from_file_location("minimind_student_ops", path)
    if spec is None or spec.loader is None:
        parser.error(f"无法加载学生实现文件：{path}")
    student = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(student)
    selected = list(TESTS) if args.lab == "all" else [args.lab]
    passed = 0
    for lab in selected:
        function_name, check = TESTS[lab]
        try:
            check(getattr(student, function_name))
        except NotImplementedError as exc:
            print(f"NOT_IMPLEMENTED {lab}: {exc}")
        except Exception as exc:
            print(f"FAIL {lab}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"PASS {lab}: numerical, gradient and boundary checks passed")
    print(f"STUDENT_RESULT: {passed}/{len(selected)} passed")
    return 0 if passed == len(selected) else 1


if __name__ == "__main__":
    sys.exit(main())
