"""MiniMind CPU 练习。只编辑本文件中的 TODO；题目契约见 README.md。

用法（在仓库根目录）：python Mydocs/labs/check_lab.py --lab loss
验收器里包含参考计算，建议先独立完成，再阅读验收器排查失败。
"""

import torch
import torch.nn.functional as F

def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """[B,T,V] 与 [B,T] -> 标量 CE；内部 shift 一次，忽略 -100。
    [B,T,V]，三个维度依次是样本、位置、词表：
    仅对 logits[:, :-1] 与 labels[:, 1:] 计算有效 token 的平均损失。
    shift 后没有有效标签时，抛出 ValueError。保持对 logits 的梯度。
    """
    # 1. 取出有下一位置标签的预测
    shift_logits = logits[:,:-1,:] # [B, T-1, V]
    # 2. 取出与这些预测对应的标签
    shift_labels = labels[:,1:]  # [B, T-1]
    # 3. 标记哪些目标需要参与 loss
    valid = shift_labels != -100 # [B, T-1]，bool 类型

    if not valid.any():
        raise ValueError("shift之后没有有效监督目标")


    return F.cross_entropy(
        shift_logits[valid],  # [有效目标数, V]
        shift_labels[valid],  # [有效目标数]
    )

def masked_token_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """同形状 values 与 bool mask -> 全部有效 token 的平均值，返回标量。

    不是先按序列平均再按 batch 平均；全空 mask 抛出 ValueError。
    mask 为 False 的 values 不贡献数值或梯度。
    """
    if not mask.any():
        raise  ValueError("没有任何True")
    return values[mask].mean()


def kv_cache_bytes(batch: int, layers: int, seq_len: int, kv_heads: int,
                   head_dim: int, bytes_per_element: int) -> int:
    """返回理想密集 KV 缓存字节数。使用 KV 头数，并包含 K、V 两份。

    seq_len 可以为 0，其余输入为正整数。该数不含权重、临时展开或分配器开销。
    """
    # raise NotImplementedError("TODO cache: 推导并实现 KV 缓存字节数")
    return 2 * batch * layers * seq_len * kv_heads * head_dim * bytes_per_element


def lora_delta(x: torch.Tensor, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """x[...,in], A[in,r], B[r,out] -> 增量 [...,out]；无 alpha/r 缩放。

    这里 A = 源码 LoRA.A.weight.T，B = LoRA.B.weight.T。
    保持 x、A、B 的梯度；支持 batch 和 sequence 等前导维度。
    """
    raise NotImplementedError("TODO lora: 实现低秩分支并解释矩阵方向")


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
            mask: torch.Tensor, temperature: float) -> torch.Tensor:
    """已对齐的 [B,T,V] logits + [B,T] bool mask -> 标量蒸馏损失。

    本函数不再 shift。对有效 token 求 KL(teacher || student) 的平均，
    使用 temperature 并乘 T^2；教师分布不接收梯度。
    T <= 0 或 mask 全空时抛出 ValueError。
    """
    raise NotImplementedError("TODO kd: 实现有 mask 的温度 KL 蒸馏")


def dpo_loss(policy_chosen: torch.Tensor, policy_rejected: torch.Tensor,
             ref_chosen: torch.Tensor, ref_rejected: torch.Tensor,
             beta: float) -> torch.Tensor:
    """四个 [N] 每序列 logp -> 标量 DPO 平均损失。

    输入已经沿有效 answer token 求和，不要在函数内部再算 token 平均。
    使用数值稳定的 logistic loss；beta 必须为正。
    """
    raise NotImplementedError("TODO dpo: 实现相对 reference 的偏好损失")


def group_advantages(rewards: torch.Tensor, group_size: int,
                     eps: float = 1e-4) -> torch.Tensor:
    """按相邻的 group_size 个奖励分组，输出同形状的一维优势。

    使用总体标准差 std(unbiased=False)，分母为 std + eps，与当前源码一致。
    每组只和本组比较。常数组得到 0。group_size >= 2，长度须整除。
    非法 group_size、不可整除或 eps <= 0 时抛出 ValueError。
    """
    raise NotImplementedError("TODO grpo: 实现组内归一化并处理常数组")
