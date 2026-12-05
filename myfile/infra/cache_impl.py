"""预分配静态 KV Cache 与 MiniMind 推理接入实现（Lab07 扩展版）。

提供：
1. `LayerKVCache`: 单层固定容量预分配 KV 缓冲区 `[B, capacity, Hkv, D]`，
   支持零拷贝写入 `append`、有效前缀读取 `get_valid`、O(1) 回滚 `rollback_to`（用于多轮 Agent 重试）
   以及 `reset` 复用。
2. `StaticKVCache`: 多层统一管理容器，支持字节数统计、统一回滚与清空。
3. `enable_static_kv_cache(model)`: 通过 `types.MethodType` 在不修改
   `model/model_minimind.py` 源码的前提下，为 `MiniMindForCausalLM` 注入静态缓存支持，
   并修复带历史上下文的多 token chunk（如 Agent Tool Observation 增量前向）注意力掩码。
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from model.model_minimind import apply_rotary_pos_emb, precompute_freqs_cis, repeat_kv


class LayerKVCache:
    """单层固定容量预分配 KV Cache，布局为 `[B, capacity, Hkv, D]`。"""

    def __init__(
        self,
        batch: int,
        capacity: int,
        kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if min(batch, capacity, kv_heads, head_dim) <= 0:
            raise ValueError("batch、capacity、kv_heads、head_dim 必须为正整数")

        self.batch = int(batch)
        self.capacity = int(capacity)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)

        shape = (self.batch, self.capacity, self.kv_heads, self.head_dim)
        # 各自独立分配预留显存/内存，严禁共享底层存储；创建时 valid_length=0
        self.k = torch.empty(shape, dtype=dtype, device=self.device)
        self.v = torch.empty(shape, dtype=dtype, device=self.device)
        self.device = self.k.device
        self.valid_length = 0

    def _validate_input(self, k_new: torch.Tensor, v_new: torch.Tensor) -> int:
        if k_new.ndim != 4 or v_new.ndim != 4:
            raise ValueError(
                f"k_new 与 v_new 必须为 4 维张量 [B, T_new, Hkv, D]，实际维度为 {k_new.ndim} 与 {v_new.ndim}"
            )
        if k_new.shape != v_new.shape:
            raise ValueError(f"k_new 形状 {tuple(k_new.shape)} 与 v_new 形状 {tuple(v_new.shape)} 不一致")

        b, t_new, hkv, d = k_new.shape
        if b != self.batch or hkv != self.kv_heads or d != self.head_dim:
            raise ValueError(
                f"输入形状不匹配缓存规格: 期望 ({self.batch}, T_new, {self.kv_heads}, {self.head_dim}), "
                f"实际 ({b}, {t_new}, {hkv}, {d})"
            )
        if k_new.dtype != self.dtype or v_new.dtype != self.dtype:
            raise ValueError(
                f"输入 dtype 不匹配缓存规格: 期望 {self.dtype}, 实际 k={k_new.dtype}, v={v_new.dtype}"
            )
        if k_new.device != self.device or v_new.device != self.device:
            raise ValueError(
                f"输入设备不匹配缓存规格: 期望 {self.device}, 实际 k={k_new.device}, v={v_new.device}"
            )
        if self.valid_length + t_new > self.capacity:
            raise ValueError(
                f"KV Cache 容量不足: 当前 valid_length={self.valid_length}, "
                f"新增 token={t_new}, 超过最大容量 capacity={self.capacity}"
            )
        return t_new

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """校验后原地追加新 K/V，返回仅包含有效前缀 `[:valid_length]` 的视图。"""
        t_new = self._validate_input(k_new, v_new)
        if t_new > 0:
            start = self.valid_length
            end = start + t_new
            self.k[:, start:end, :, :].copy_(k_new)
            self.v[:, start:end, :, :].copy_(v_new)
            self.valid_length = end
        return self.k[:, : self.valid_length, :, :], self.v[:, : self.valid_length, :, :]

    def get_valid(self) -> tuple[torch.Tensor, torch.Tensor]:
        """返回当前有效前缀 `[B, valid_length, Hkv, D]`。"""
        return self.k[:, : self.valid_length, :, :], self.v[:, : self.valid_length, :, :]

    def rollback_to(self, new_length: int) -> None:
        """O(1) 回滚有效长度，用于多轮 Agent 错格式重试或分支前缀复用。"""
        if not isinstance(new_length, int) or new_length < 0 or new_length > self.valid_length:
            raise ValueError(
                f"非法回滚长度 new_length={new_length}，必须满足 0 <= new_length <= {self.valid_length}"
            )
        self.valid_length = new_length

    def reset(self) -> None:
        """清空有效长度以复用已分配空间，避免新请求读到残留 KV。"""
        self.valid_length = 0

    def valid_bytes(self) -> int:
        """当前有效 KV 占用的字节数（K + V）。"""
        return 2 * self.batch * self.valid_length * self.kv_heads * self.head_dim * self.k.element_size()

    def allocated_bytes(self) -> int:
        """预分配 KV 缓冲区占用的总字节数（K + V）。"""
        return 2 * self.k.numel() * self.k.element_size()

    def __getitem__(self, idx: int) -> torch.Tensor:
        if idx == 0:
            return self.k[:, : self.valid_length, :, :]
        if idx == 1:
            return self.v[:, : self.valid_length, :, :]
        raise IndexError(f"LayerKVCache 仅支持索引 0 (K) 与 1 (V)，收到 {idx}")

    def __len__(self) -> int:
        return 2


class StaticKVCache:
    """管理全部 Decoder Block 的静态 KV Cache 容器。"""

    def __init__(
        self,
        num_layers: int,
        batch: int,
        capacity: int,
        kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        if num_layers <= 0:
            raise ValueError("num_layers 必须为正整数")
        self.num_layers = int(num_layers)
        self.batch = int(batch)
        self.capacity = int(capacity)
        self.kv_heads = int(kv_heads)
        self.head_dim = int(head_dim)
        self.dtype = dtype
        self.device = torch.device(device)
        self._caches = [
            LayerKVCache(
                batch=self.batch,
                capacity=self.capacity,
                kv_heads=self.kv_heads,
                head_dim=self.head_dim,
                dtype=self.dtype,
                device=self.device,
            )
            for _ in range(self.num_layers)
        ]
        self.device = self._caches[0].device

    @classmethod
    def from_model(
        cls,
        model: torch.nn.Module,
        batch_size: int,
        capacity: int,
        *,
        dtype: Optional[torch.dtype] = None,
        device: Optional[str | torch.device] = None,
    ) -> "StaticKVCache":
        """根据 MiniMind 模型配置自动构建对应的 StaticKVCache。"""
        cfg = model.config
        param = next(model.parameters())
        kv_heads = cfg.num_attention_heads if cfg.num_key_value_heads is None else cfg.num_key_value_heads
        return cls(
            num_layers=cfg.num_hidden_layers,
            batch=batch_size,
            capacity=capacity,
            kv_heads=kv_heads,
            head_dim=cfg.head_dim,
            dtype=dtype or param.dtype,
            device=device or param.device,
        )

    @property
    def valid_length(self) -> int:
        return self._caches[0].valid_length

    def rollback_to(self, new_length: int) -> None:
        """统一回滚所有层缓存至指定有效长度。"""
        for cache in self._caches:
            cache.rollback_to(new_length)

    def reset(self) -> None:
        """统一清空所有层的有效长度。"""
        for cache in self._caches:
            cache.reset()

    def valid_bytes(self) -> int:
        return sum(c.valid_bytes() for c in self._caches)

    def allocated_bytes(self) -> int:
        return sum(c.allocated_bytes() for c in self._caches)

    def as_tuples(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        return [c.get_valid() for c in self._caches]

    def __getitem__(self, idx: int) -> LayerKVCache:
        return self._caches[idx]

    def __len__(self) -> int:
        return self.num_layers

    def __iter__(self):
        return iter(self._caches)


def _patched_attention_forward(
    self,
    x: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    past_key_value=None,
    use_cache: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
):
    bsz, seq_len, _ = x.shape
    xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
    xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
    xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
    xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
    xq, xk = self.q_norm(xq), self.k_norm(xk)
    cos, sin = position_embeddings
    xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

    had_history = False
    if past_key_value is not None:
        if hasattr(past_key_value, "append"):
            had_history = past_key_value.valid_length > 0
            xk, xv = past_key_value.append(xk, xv)
        else:
            had_history = past_key_value[0].shape[1] > 0
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)

    past_kv = past_key_value if (use_cache and hasattr(past_key_value, "append")) else ((xk, xv) if use_cache else None)

    xq = xq.transpose(1, 2)
    xk = repeat_kv(xk, self.n_rep).transpose(1, 2)
    xv = repeat_kv(xv, self.n_rep).transpose(1, 2)

    # 当存在历史 KV 且本次输入 seq_len > 1（例如 Agent Tool Observation 增量 prefill）时，
    # 不可直接调用 SDPA(is_causal=True)，必须采用历史全可见 + 当前块下三角的局部因果掩码。
    can_use_sdpa = (
        self.flash
        and (seq_len > 1)
        and (not self.is_causal or not had_history)
        and (attention_mask is None or torch.all(attention_mask == 1))
    )
    if can_use_sdpa:
        output = F.scaled_dot_product_attention(
            xq,
            xk,
            xv,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.is_causal,
        )
    else:
        scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.is_causal:
            causal_block = torch.full((seq_len, seq_len), float("-inf"), device=scores.device, dtype=scores.dtype).triu(1)
            scores[:, :, :, -seq_len:] += causal_block
        if attention_mask is not None:
            scores += (1.0 - attention_mask.unsqueeze(1).unsqueeze(2).to(scores.dtype)) * -1e9
        output = self.attn_dropout(F.softmax(scores.float(), dim=-1).type_as(xq)) @ xv

    output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
    output = self.resid_dropout(self.o_proj(output))
    return output, past_kv


def _patched_minimind_model_forward(
    self,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    past_key_values=None,
    use_cache: bool = False,
    **kwargs,
):
    _, seq_length = input_ids.shape
    is_static = isinstance(past_key_values, StaticKVCache)
    if hasattr(past_key_values, "layers") and not is_static:
        past_key_values = None

    layer_pasts = past_key_values if past_key_values is not None else [None] * len(self.layers)
    first_past = layer_pasts[0]
    if first_past is None:
        start_pos = 0
    elif hasattr(first_past, "valid_length"):
        start_pos = first_past.valid_length
    else:
        start_pos = first_past[0].shape[1]

    hidden_states = self.dropout(self.embed_tokens(input_ids))
    if self.freqs_cos[0, 0] == 0:
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=self.config.head_dim,
            end=self.config.max_position_embeddings,
            rope_base=self.config.rope_theta,
            rope_scaling=self.config.rope_scaling,
        )
        self.freqs_cos = freqs_cos.to(hidden_states.device)
        self.freqs_sin = freqs_sin.to(hidden_states.device)

    position_embeddings = (
        self.freqs_cos[start_pos : start_pos + seq_length],
        self.freqs_sin[start_pos : start_pos + seq_length],
    )
    presents = []
    for layer, past_key_value in zip(self.layers, layer_pasts):
        hidden_states, present = layer(
            hidden_states,
            position_embeddings,
            past_key_value=past_key_value,
            use_cache=use_cache,
            attention_mask=attention_mask,
        )
        presents.append(present)

    hidden_states = self.norm(hidden_states)
    aux_loss = sum(
        [l.mlp.aux_loss for l in self.layers if hasattr(l.mlp, "aux_loss")],
        hidden_states.new_zeros(1).squeeze(),
    )
    returned_past = past_key_values if (use_cache and is_static) else presents
    return hidden_states, returned_past, aux_loss


def enable_static_kv_cache(model: torch.nn.Module) -> torch.nn.Module:
    """在不改写仓库原始模型文件的情况下，为 MiniMindForCausalLM 挂载静态 KV Cache 支持。"""
    if getattr(model, "_static_kv_patched", False):
        return model
    model.model.forward = types.MethodType(_patched_minimind_model_forward, model.model)
    for layer in model.model.layers:
        layer.self_attn.forward = types.MethodType(_patched_attention_forward, layer.self_attn)
    model._static_kv_patched = True
    return model


if __name__ == "__main__":
    cache = LayerKVCache(batch=1, capacity=8, kv_heads=2, head_dim=4)
    print("K buffer shape:", tuple(cache.k.shape))
    print("V buffer shape:", tuple(cache.v.shape))
    print("capacity:", cache.capacity)
    print("valid_length:", cache.valid_length)
