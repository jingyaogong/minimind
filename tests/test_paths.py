"""Tests de la H1: --save_dir debe gobernar la CARGA de pesos (init_model).

Rutas resueltas desde este archivo para que pasen con cualquier cwd
(raíz del repo o trainer/). Config TINY para que sea rápido y determinista.
"""
import ast
from pathlib import Path

import pytest

from model.model_minimind import MiniMindConfig
from trainer.trainer_utils import init_model

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "model"
TRAINER_DIR = REPO_ROOT / "trainer"


def _tiny_config() -> MiniMindConfig:
    # MiniMindConfig TINY: construye un modelo mínimo (rápido, sin GPU).
    return MiniMindConfig(
        hidden_size=64,
        num_hidden_layers=1,
        max_position_embeddings=32,
        vocab_size=6400,
    )


def test_save_dir_gobierna_carga(tmp_path):
    # arrange: checkpoint inexistente en tmp_path (directorio distinto de ../out);
    # from_weight != 'none' es lo que activa la rama de carga.
    # act: init_model(..., save_dir=str(tmp_path), from_weight='checkpoint')
    # assert: el intento de carga apunta a tmp_path y NUNCA a ../out.
    with pytest.raises(FileNotFoundError) as exc_info:
        init_model(
            _tiny_config(),
            from_weight="checkpoint",
            tokenizer_path=str(MODEL_DIR),
            save_dir=str(tmp_path),
            device="cpu",
        )
    msg = str(exc_info.value)
    assert str(tmp_path) in msg, msg
    assert "../out" not in msg, msg


def test_init_model_sin_save_dir_no_cae_en_out():
    # Sin save_dir explícito NO debe existir el default '../out' (bug H1):
    # debe fallar con un error claro antes de intentar leer pesos en ../out.
    with pytest.raises(ValueError, match="save_dir"):
        init_model(
            _tiny_config(),
            from_weight="checkpoint",
            tokenizer_path=str(MODEL_DIR),
            device="cpu",
        )


def test_trainer_call_sites_pasan_save_dir():
    # Cada init_model(...) de trainer/train_*.py debe recibir save_dir=
    # explícito; si no, --save_dir sigue siendo inerte al cargar (bug H1).
    faltan = []
    for path in sorted(TRAINER_DIR.glob("train_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "init_model"
                and not any(kw.arg == "save_dir" for kw in node.keywords)
            ):
                faltan.append(f"{path.name}:{node.lineno}")
    assert not faltan, "init_model sin save_dir=args.save_dir en: " + ", ".join(faltan)
