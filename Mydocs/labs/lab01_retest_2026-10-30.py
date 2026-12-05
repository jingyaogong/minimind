"""Lab01 独立复写，2026-10-30。

先完成 causal_lm_loss，再完成 masked_token_mean。
第一遍尝试不看旧实现；可以使用这里已经导入的 torch 和 F。
保留第一次尝试及其检查结果，遇到困难后再请求提示。
"""

import torch
import torch.nn.functional as F


def causal_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """[B,T,V] 的预测分数与 [B,T] 的未对齐标签，返回标量损失。

    要求：
    - 在函数内部完成一次 next-token 预测与目标的对齐。
    - 忽略标签为 -100 的目标，对全部有效目标的交叉熵求平均。
    - 对齐后没有有效目标时抛出 ValueError。
    - 保留损失到 logits 的梯度。
    """
    shift_logits = logits[:,:-1,:]
    shift_labels = labels[:,1:]

    mask = shift_labels!=-100
    shift_labels = shift_labels[mask]
    shift_logits = shift_logits[mask]

    if not mask.any():
        raise ValueError("没有有效目标")
    
    return F.cross_entropy(        
        shift_logits,
        shift_labels
    )



def masked_token_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """同形状 values 与 bool mask，返回所有有效位置的标量均值。

    全空 mask 抛出 ValueError；被屏蔽的位置不贡献数值或梯度。
    """
    if not mask.any():
        raise ValueError("全空 mask")
    values = values[mask]
    return values.mean()
