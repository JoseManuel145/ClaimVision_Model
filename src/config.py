import yaml
from pathlib import Path

class Config:
    def __init__(self, path="config.yaml"):
        self._base = Path(__file__).parent.parent
        path = self._base / path
        with open(path) as f:
            self._data = yaml.safe_load(f)
        self._data["models_dir"] = str(self._base / "models")
        self._data["figures_dir"] = str(self._base / "figures")

    def __getattr__(self, name):
        return self._data.get(name, None)

    def __getitem__(self, key):
        return self._data[key]
