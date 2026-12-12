"""Tests de importación para scripts/convert_model.py (bug H7).

H7 (auditoría): `lm_config` estaba definido SOLO dentro de
`if __name__ == '__main__':`, de modo que las funciones de conversión que
lo referencian fallan con `NameError: name 'lm_config' is not defined`
al ejecutarse. El import del módulo en sí no lanza (el nombre es un
libre resuelto en runtime dentro de las funciones), por eso el test
evalúa el nombre exacto contra el namespace que Python usa en runtime
(globals compartidos de las funciones).
"""
import importlib
import sys

# Import en recolección: si algún día vuelve un NameError a nivel de
# módulo, pytest falla aquí mismo.
import scripts.convert_model  # noqa: F401
from model.model_minimind import MiniMindConfig

PUBLIC_FUNCS = (
    "convert_torch2transformers_minimind",
    "convert_torch2transformers",
    "convert_transformers2torch",
    "convert_merge_base_lora",
    "convert_jinja_to_json",
    "convert_json_to_jinja",
)


def _fresh_import():
    """Reimporta el módulo ignorando la caché de sys.modules."""
    sys.modules.pop("scripts.convert_model", None)
    return importlib.import_module("scripts.convert_model")


def test_import_scripts_convert_model_without_error():
    mod = _fresh_import()
    for name in PUBLIC_FUNCS:
        assert callable(getattr(mod, name)), f"falta la función pública {name}"


def test_lm_config_available_where_code_references_it():
    mod = _fresh_import()
    # Evalúa el mismo nombre libre que usan convert_torch2transformers,
    # convert_torch2transformers_minimind y convert_merge_base_lora,
    # con el namespace exacto con que Python lo resolvería al llamarlas.
    ref = compile("lm_config", "<H7: referencia a lm_config>", "eval")
    value = eval(ref, mod.convert_torch2transformers.__globals__)
    assert isinstance(value, MiniMindConfig)
