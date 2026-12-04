"""Strategy plugins. Importing this package registers every module in it."""
import importlib
import pkgutil

from strategies.base import REGISTRY, Param, Signals, Strategy, register  # noqa: F401

for _mod in pkgutil.iter_modules(__path__):
    if _mod.name != "base":
        importlib.import_module(f"{__name__}.{_mod.name}")
