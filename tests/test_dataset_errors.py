"""Task 11: validación de datos amable (plan Fase 1).

Los 5 constructores de dataset/lm_dataset.py deben comprobar la existencia
del archivo ANTES de tocar el tokenizer o delegar en load_dataset, y lanzar
FileNotFoundError con un mensaje que apunte a dataset/dataset.md (donde el
repo documenta cómo obtener los datasets). Sin esto, una ruta mal escrita
muere en un error críptico de `datasets` (o en un FileNotFoundError genérico
en AgentRLDataset) sin decirle al usuario dónde conseguir los datos.
"""
import pytest
from dataset.lm_dataset import (
    AgentRLDataset,
    DPODataset,
    PretrainDataset,
    RLAIFDataset,
    SFTDataset,
    _require_data_file,
)

CLASES = [PretrainDataset, SFTDataset, DPODataset, RLAIFDataset, AgentRLDataset]


@pytest.mark.parametrize("cls", CLASES, ids=lambda c: c.__name__)
def test_ruta_inexistente_lanza_file_not_found_con_dataset_md(cls, tmp_path):
    """Cada constructor falla rápido y amable con una ruta inexistente."""
    ruta = tmp_path / "no_existe_aqui.jsonl"
    with pytest.raises(FileNotFoundError) as exc:
        # tokenizer=None: la validación debe ser lo PRIMERO del constructor,
        # antes de cualquier uso del tokenizer (si alguien lo reordena, este
        # test falla con AttributeError = sigue rojo, correctamente).
        cls(str(ruta), tokenizer=None)
    msg = str(exc.value)
    assert "dataset.md" in msg, f"el error debe mencionar dataset.md: {msg}"
    assert str(ruta) in msg, f"el error debe incluir la ruta fallida: {msg}"


def test_mensaje_apunta_a_dataset_md_y_no_a_una_descarga_remota(tmp_path):
    """El helper es la única puerta de validación: mensaje estable y local."""
    with pytest.raises(FileNotFoundError) as exc:
        _require_data_file(str(tmp_path / "x.jsonl"), "PretrainDataset")
    msg = str(exc.value)
    assert "dataset/dataset.md" in msg
    assert "PretrainDataset" in msg


def test_archivo_existente_pasa_la_validacion(tmp_path):
    """Un archivo que existe NO debe ser rechazado por la validación."""
    existente = tmp_path / "mini.jsonl"
    existente.write_text('{"text": "hola"}\n', encoding="utf-8")
    _require_data_file(str(existente), "PretrainDataset")  # no lanza
