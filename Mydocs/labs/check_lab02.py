"""Lab02 CPU 验收：数值对照和未来信息隔离。

直接运行检查 lab02_attention.py；--self-test 仅检查验收器。
"""

import argparse
import importlib.util
from pathlib import Path
import sys

import torch
import torch.nn.functional as F


ATOL, RTOL = 1e-9, 1e-7


def make_inputs():
    generator = torch.Generator().manual_seed(20261030)
    return tuple(torch.randn(2, 2, 4, 8, dtype=torch.float64,
                             generator=generator) for _ in range(3))


def checked_output(fn, inputs):
    # 每次传入副本，避免意外的原地修改污染对照输入。
    output = fn(*(x.clone() for x in inputs))
    if not isinstance(output, torch.Tensor):
        raise AssertionError("输出必须是 Tensor")
    if output.shape != inputs[0].shape:
        raise AssertionError(f"输出形状应为 {tuple(inputs[0].shape)}，实际为 {tuple(output.shape)}")
    if not torch.isfinite(output).all():
        raise AssertionError("输出包含 NaN 或 inf，请检查 mask 和 softmax 的维度")
    return output


def reference(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)


def test_reference(fn):
    inputs = make_inputs()
    actual = checked_output(fn, inputs)
    expected = reference(*inputs)
    try:
        torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
    except AssertionError as exc:
        raise AssertionError("与 PyTorch 因果 Attention 不一致，请检查屏蔽值和 softmax 维度\n" + str(exc)) from exc
    return f"SDPA agreement, max_abs_error={(actual - expected).abs().max().item():.3e}"


def test_causality(fn):
    inputs = make_inputs()
    before = checked_output(fn, inputs)
    changed = tuple(x.clone() for x in inputs)
    # 只修改位置 2、3 的 Q/K/V，位置 0、1 的输出应保持不变。
    changed[0][..., 2:, :] += 20.0
    changed[1][..., 2:, :] *= -5.0
    changed[2][..., 2:, :] += 100.0
    after = checked_output(fn, changed)
    try:
        torch.testing.assert_close(before[..., :2, :], after[..., :2, :],
                                   atol=ATOL, rtol=RTOL)
    except AssertionError as exc:
        raise AssertionError("修改未来位置后，较早位置的输出变了：存在未来信息泄漏\n" + str(exc)) from exc
    delta = (before[..., :2, :] - after[..., :2, :]).abs().max().item()
    return f"future changes leave earlier outputs unchanged, max_abs_error={delta:.3e}"


CHECKS = (("reference", test_reference), ("causality", test_causality))


def wrong_softmax_axis(q, k, v):
    scores = (q @ k.transpose(-2, -1)) / q.size(-1) ** 0.5
    future = torch.ones(q.size(-2), k.size(-2), dtype=torch.bool,
                        device=q.device).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-2) @ v


def self_test():
    for name, check in CHECKS:
        check(reference)
        print(f"HARNESS_PASS {name}")
    unmasked = lambda q, k, v: F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=False)
    mutants = (("no_mask_numerical", test_reference, unmasked),
               ("no_mask_leakage", test_causality, unmasked),
               ("wrong_softmax_axis", test_reference, wrong_softmax_axis))
    for name, check, mutant in mutants:
        try:
            check(mutant)
        except AssertionError:
            print(f"MUTANT_REJECTED {name}")
        else:
            raise AssertionError(f"验收器未识别错误：{name}")
    print("HARNESS_OK: reference accepted; missing mask and wrong softmax axis rejected")
    print("This verifies the grader only, not the student's implementation.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", type=Path,
                        default=Path(__file__).with_name("lab02_attention.py"))
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        if args.self_test:
            return self_test()
        path = args.student.expanduser().resolve()
        if not path.is_file():
            parser.error(f"找不到实现文件：{path}")
        spec = importlib.util.spec_from_file_location("lab02_student", path)
        if spec is None or spec.loader is None:
            parser.error(f"无法加载实现文件：{path}")
        student = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(student)
        passed = 0
        for name, check in CHECKS:
            try:
                detail = check(student.causal_attention)
            except NotImplementedError as exc:
                print(f"NOT_IMPLEMENTED attention: {exc}")
                break
            except Exception as exc:
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
            else:
                passed += 1
                print(f"PASS {name}: {detail}")
        print(f"STUDENT_RESULT: {passed}/{len(CHECKS)} passed")
        return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
