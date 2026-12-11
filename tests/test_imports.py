import importlib
import pkgutil

import emotion_neurons


def test_every_module_imports():
    for module in pkgutil.iter_modules(emotion_neurons.__path__):
        importlib.import_module(f"emotion_neurons.{module.name}")
