"""Registries of the components chosen by name in the configs: models, losses, loss balancers, metrics.

A spec is {"type": NAME, "params": {...}}: NAME is a registered name, or "module:Class" (no registration
needed, as the solver cores of eurelaps_lung). Each component class has a `Params` dataclass: the "params"
dict is checked against it (unknown key = error) and the instance gets it as its first argument.
"""

import importlib
from dataclasses import MISSING, fields, is_dataclass

from .config import build


class Registry:
    def __init__(self, kind, package):
        self.kind, self.package, self._items, self._loaded = kind, package, {}, False

    def register(self, name):
        def deco(cls):
            if name in self._items and self._items[name] is not cls:
                raise ValueError("%s '%s' registered twice" % (self.kind, name))
            if not is_dataclass(getattr(cls, "Params", None)):
                raise TypeError("%s '%s': needs a Params dataclass" % (self.kind, name))
            self._items[name] = cls
            cls.registry_name = name
            return cls
        return deco

    def _load(self):
        if not self._loaded:                       # the package's __init__ imports its components
            importlib.import_module(self.package)
            self._loaded = True

    def names(self):
        self._load()
        return sorted(self._items)

    def get(self, name):
        if ":" in name:
            mod, cls = name.split(":", 1)
            return getattr(importlib.import_module(mod), cls)
        self._load()
        if name not in self._items:
            raise ValueError("unknown %s '%s' (available: %s)" % (self.kind, name, ", ".join(self.names())))
        return self._items[name]

    def params(self, spec):
        """(class, Params instance) of a spec."""
        if isinstance(spec, str):
            spec = {"type": spec}
        unknown = set(k for k in spec if not k.startswith("_")) - {"type", "params", "weight"}
        if unknown or "type" not in spec:
            raise ValueError("%s spec: {\"type\": ..., \"params\": {...}}; got keys %s" % (self.kind, sorted(spec)))
        cls = self.get(spec["type"])
        return cls, build(cls.Params, spec.get("params") or {}, "%s '%s' params" % (self.kind, spec["type"]))

    def build(self, component, /, **context):
        cls, p = self.params(component)
        return cls(p, **context)


def params_doc(cls):
    """[(name, default)] of a component's Params (configs/README.md)."""
    return [(f.name, f.default_factory() if f.default is MISSING and f.default_factory is not MISSING
             else f.default) for f in fields(cls.Params)]


MODELS = Registry("model", "eurelaps_gnn.models")
LOSSES = Registry("loss", "eurelaps_gnn.losses")
BALANCERS = Registry("loss balancer", "eurelaps_gnn.losses")
METRICS = Registry("metric", "eurelaps_gnn.metrics")
