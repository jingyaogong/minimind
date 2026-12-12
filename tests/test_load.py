"""Tests de la H2: un checkpoint de arquitectura incorrecta debe FALLAR de forma
clara EN ENTRENAMIENTO (con diagnóstico missing/unexpected keys + origen), en vez
de cargar parcialmente en silencio con strict=False y reventar después en
inferencia (que usa strict=True).

Sitios cubiertos:
- trainer.trainer_utils.init_model (comportamiento público real, 2 call sites H2
  en entrenamiento pasan por aquí: train_*.py)
- trainer.trainer_utils.load_state_dict_checked (helper compartido que también
  usa la carga del CRITIC en trainer/train_ppo.py — importado dentro del test
  para que el resto de tests corra aunque el helper aún no exista)

Config TINY para que sea rápido y determinista (sin GPU).
"""
import ast
import re
from pathlib import Path

import pytest
import torch

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import init_model

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = REPO_ROOT / "model"

# Key que NO existe en el modelo: hoy strict=False la ignora en silencio (H2).
EXTRA_KEY = "model.layers.0.added_by_mistake.weight"


def _list_field(msg, field):
    """Extrae y parsea la lista `field=[...]` de un diagnóstico del helper.

    Corta en el primer ']': con el truncamiento del helper
    (`missing=[..5..] (+7 más)`) sigue parseando la porción mostrada.
    Sirve para assertar contenido REAL de la lista en vez del mero
    substring "missing=" (que siempre está presente = assert vacuo).
    """
    match = re.search(rf"{field}=\[(.*?)\]", msg, re.DOTALL)
    assert match, f"'{field}=[...]' no encontrado en: {msg}"
    return ast.literal_eval(f"[{match.group(1)}]")


def _tiny_config() -> MiniMindConfig:
    return MiniMindConfig(
        hidden_size=64,
        num_hidden_layers=1,
        max_position_embeddings=32,
        vocab_size=6400,
    )


def _save_checkpoint(tmp_path, state_dict, from_weight="checkpoint"):
    # init_model arma la ruta como {save_dir}/{from_weight}_{hidden_size}.pth
    path = tmp_path / f"{from_weight}_64.pth"
    torch.save(state_dict, path)
    return path


def _init_from(tmp_path, from_weight="checkpoint"):
    return init_model(
        _tiny_config(),
        from_weight=from_weight,
        tokenizer_path=str(MODEL_DIR),
        save_dir=str(tmp_path),
        device="cpu",
    )


def test_init_model_checkpoint_arquitectura_incorrecta_falla_con_diagnostico(tmp_path):
    # arrange: checkpoint con UNA key de más y UN tensor redimensionado.
    model = MiniMindForCausalLM(_tiny_config())
    bad = {k: v.clone() for k, v in model.state_dict().items()}
    bad[EXTRA_KEY] = torch.zeros(64)
    resized_key = next(k for k, v in bad.items() if v.dim() == 1)
    bad[resized_key] = torch.cat([bad[resized_key], torch.zeros(1)])
    _save_checkpoint(tmp_path, bad)

    # act/assert: debe fallar YA en entrenamiento, con diagnóstico legible.
    with pytest.raises(RuntimeError) as exc_info:
        _init_from(tmp_path)

    msg = str(exc_info.value)
    # no vacuo: parsea la lista real del diagnóstico — este caso NO tiene
    # keys faltantes, así que missing debe parsear a [] exactamente.
    assert _list_field(msg, "missing") == [], msg
    assert _list_field(msg, "unexpected") != [], msg  # EXTRA_KEY de más
    assert EXTRA_KEY in msg, msg          # la key problemática (sobrante)
    assert resized_key in msg, msg        # la key problemática (dimensión cambiada)
    assert str(tmp_path) in msg, msg      # origen del checkpoint


def test_init_model_key_extra_no_carga_en_silencio(tmp_path):
    # arrange: SOLO una key de más (mismas dimensiones) — es exactamente el caso
    # que hoy strict=False deja pasar en silencio y que en inferencia truena.
    model = MiniMindForCausalLM(_tiny_config())
    bad = {k: v.clone() for k, v in model.state_dict().items()}
    bad[EXTRA_KEY] = torch.zeros(64)
    _save_checkpoint(tmp_path, bad)

    # act/assert
    with pytest.raises(RuntimeError, match="unexpected") as exc_info:
        _init_from(tmp_path)
    assert EXTRA_KEY in str(exc_info.value)


def test_init_model_state_dict_compatible_carga_sin_error(tmp_path):
    # arrange: checkpoint de la MISMA arquitectura (path verde).
    model = MiniMindForCausalLM(_tiny_config())
    original = {k: v.clone() for k, v in model.state_dict().items()}
    _save_checkpoint(tmp_path, original)

    # act
    loaded, _ = _init_from(tmp_path)

    # assert: carga completa, pesos idénticos.
    got = loaded.state_dict()
    assert set(got) == set(original)
    for k, v in original.items():
        assert torch.equal(got[k], v), k


def test_helper_tolera_value_head_fresco_del_critic_pero_rechaza_arquitectura():
    # El CRITIC de trainer/train_ppo.py se construye AÑADIENDO un value_head que
    # no existe en el checkpoint base del actor: ese missing es esperado (se
    # inicializa al azar) y NO debe romper el flujo PPO. Cualquier otra clave
    # faltante/sobrante sí es arquitectura incompatible.
    from trainer.trainer_utils import load_state_dict_checked

    model = MiniMindForCausalLM(_tiny_config())
    backbone = {k: v.clone() for k, v in model.state_dict().items()}  # sin value_head
    model.value_head = torch.nn.Linear(_tiny_config().hidden_size, 1)

    # verde: solo falta el value_head fresco -> carga limpia.
    load_state_dict_checked(
        model, dict(backbone), source="actor_64.pth", allow_missing=("value_head.",)
    )

    # rojo: una key inesperada encima -> diagnóstico con 'unexpected'.
    broken = dict(backbone)
    broken[EXTRA_KEY] = torch.zeros(64)
    with pytest.raises(RuntimeError, match="unexpected") as exc_info:
        load_state_dict_checked(
            model, broken, source="actor_64.pth", allow_missing=("value_head.",)
        )
    assert EXTRA_KEY in str(exc_info.value)


def test_helper_bloquea_key_faltante_real_sin_keys_de_mas():
    # caso blocking_missing PURO: el checkpoint le falta UNA key real del
    # modelo (mismas dimensiones, sin keys de más) → RuntimeError con esa key
    # en la lista de missing, que NO puede ser vacía.
    from trainer.trainer_utils import load_state_dict_checked

    model = MiniMindForCausalLM(_tiny_config())
    full = model.state_dict()
    dropped_key = next(iter(full))
    truncated = {k: v.clone() for k, v in full.items() if k != dropped_key}

    with pytest.raises(RuntimeError) as exc_info:
        load_state_dict_checked(model, truncated, source="truncated_64.pth")

    msg = str(exc_info.value)
    assert dropped_key in msg, msg
    missing = _list_field(msg, "missing")
    assert len(missing) > 0, f"la lista missing no puede ser vacía, msg={msg}"
    assert dropped_key in missing, msg
    assert _list_field(msg, "unexpected") == [], msg  # sin keys de más
    assert "truncated_64.pth" in msg, msg


def test_helper_rechaza_weights_no_mapping_con_typeerror():
    # weights=None (o cualquier no-mapping) debe dar TypeError con contexto,
    # no un AttributeError crudo de 'NoneType' object has no attribute 'keys'.
    from trainer.trainer_utils import load_state_dict_checked

    model = MiniMindForCausalLM(_tiny_config())

    with pytest.raises(TypeError) as exc_info:
        load_state_dict_checked(model, None, source="corrupt.pth")

    msg = str(exc_info.value)
    assert "not a state_dict" in msg, msg
    assert "NoneType" in msg, msg
    assert "corrupt.pth" in msg, msg
