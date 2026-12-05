"""MiniMind 推理运行时公共工具：权重加载、跨版本 Tokenizer 兼容、增量 Observation 切片与设备同步。"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, PreTrainedTokenizerFast

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from myfile.infra.cache_impl import enable_static_kv_cache


def sync_device(device: str | torch.device) -> None:
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def load_minimind_tokenizer(model_dir: str | Path | None = None):
    """加载 MiniMind tokenizer，兼容新版 list merges 与旧版 tokenizers(0.19.x) 字符串 merges。"""
    target_dir = Path(model_dir) if model_dir is not None else (REPO_ROOT / "minimind-3")
    tpl_path = target_dir / "chat_template.jinja"
    tpl_text = tpl_path.read_text(encoding="utf-8") if tpl_path.exists() else None
    try:
        tok = AutoTokenizer.from_pretrained(str(target_dir))
        if tpl_text and not getattr(tok, "chat_template", None):
            tok.chat_template = tpl_text
        return tok
    except Exception:
        tok_json = json.loads((target_dir / "tokenizer.json").read_text(encoding="utf-8"))
        merges = tok_json.get("model", {}).get("merges", [])
        tok_json["model"]["merges"] = [
            " ".join(m) if isinstance(m, list) else m for m in merges
        ]
        cfg = json.loads((target_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        return PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer.from_str(json.dumps(tok_json)),
            bos_token=cfg.get("bos_token"),
            eos_token=cfg.get("eos_token"),
            pad_token=cfg.get("pad_token"),
            unk_token=cfg.get("unk_token"),
            chat_template=tpl_text or cfg.get("chat_template"),
        )


def load_minimind3_model(
    *,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
    patch_static_cache: bool = True,
    weights_dir: str | Path | None = None,
) -> tuple[MiniMindForCausalLM, Any]:
    """加载本地 minimind-3 (64M, L=8, H=768, Hkv=4) 权重并按需注入 StaticKVCache。"""
    wdir = Path(weights_dir) if weights_dir is not None else (REPO_ROOT / "minimind-3")
    cfg = MiniMindConfig(hidden_size=768, num_hidden_layers=8, use_moe=False)
    model = MiniMindForCausalLM(cfg)
    sd = load_file(str(wdir / "model.safetensors"))
    missing = model.load_state_dict(sd, strict=False)
    unexpected = set(missing.unexpected_keys)
    allowed_missing = {"lm_head.weight"}
    if unexpected or not set(missing.missing_keys).issubset(allowed_missing):
        raise RuntimeError(
            f"权重加载异常: missing={missing.missing_keys}, unexpected={missing.unexpected_keys}"
        )
    if cfg.tie_word_embeddings:
        model.lm_head.weight = model.model.embed_tokens.weight

    model = model.to(device=device, dtype=dtype).eval()
    if patch_static_cache:
        enable_static_kv_cache(model)
    tokenizer = load_minimind_tokenizer(wdir)
    return model, tokenizer


def compute_observation_delta_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    assistant_msg: dict[str, Any],
    *,
    tools: list[dict[str, Any]] | None,
    open_thinking: bool,
    last_gen_ended_with_eos: bool,
    add_generation_prompt: bool = True,
) -> list[int]:
    """利用边界标记切出增量 Observation + 下一轮 generation prompt 的 token IDs（对齐 train_agent.py）。"""
    orig_content = assistant_msg["content"]
    marker = f"<|agent_observation_{id(messages)}_{len(orig_content)}|>"
    assistant_msg["content"] = orig_content + marker
    try:
        marked_context = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            tools=tools or None,
            open_thinking=open_thinking,
        )
    finally:
        assistant_msg["content"] = orig_content

    _, found, observation = marked_context.partition(marker)
    if not found:
        raise RuntimeError("chat_template 未保留 assistant 消息边界标记")
    obs_delta = tokenizer(observation, add_special_tokens=False)["input_ids"]
    if last_gen_ended_with_eos and obs_delta[:1] == [tokenizer.eos_token_id]:
        obs_delta = obs_delta[1:]
    return obs_delta
