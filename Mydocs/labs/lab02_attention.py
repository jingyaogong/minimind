"""Lab02 最小因果 Attention：只补全 masked_scores 和 weights 两行。

输入 Q/K/V 已完成投影与分头，形状均为 [B,H,T,D]。
本次处理完整序列，不包含 KV Cache、GQA、RoPE 或 dropout。
"""

import math

import torch
import torch.nn.functional as F


def causal_attention(q: torch.Tensor, k: torch.Tensor,
                     v: torch.Tensor) -> torch.Tensor:
    """返回 [B,H,T,D]；位置 t 只能使用位置 0 到 t 的 K、V。"""
    # 分数 [B,H,T,T]：倒数第二维是 query 位置，最后一维是 key 位置。
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))

    # True 表示需要屏蔽的未来位置（列号 > 行号），自身位置允许看见。
    seq_len = q.size(-2)
    future_mask = torch.ones(
        seq_len, seq_len, dtype=torch.bool, device=q.device
    ).triu(diagonal=1)

    # TODO 1：用 scores.masked_fill(mask, value) 把未来位置分数设为负无穷。
    masked_scores = scores.masked_fill(future_mask,float("-inf"))
    # TODO 2：用 F.softmax(tensor, dim=...) 沿 key 位置归一化。
    weights = F.softmax(masked_scores,dim=-1)

    if masked_scores is None or weights is None:
        raise NotImplementedError("请补全 masked_scores 和 weights 两行")

    # 对各个位置的 V 加权求和，得到每个 query 位置的输出。
    return weights @ v
