import sys
from pathlib import Path

# El repo raíz no está en sys.path cuando pytest corre desde fuera; permite
# `from model.model_minimind import ...` en los tests sin tocar config de pytest.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
