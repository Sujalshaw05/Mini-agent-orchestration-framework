"""The @tool decorator: turns a typed function into something a model can call."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable, get_args, get_origin, get_type_hints

_TYPES = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema(hint: Any) -> dict:
    if hint in _TYPES:
        return {"type": _TYPES[hint]}
    if get_origin(hint) is list and get_args(hint):
        return {"type": "array", "items": _schema(get_args(hint)[0])}
    raise TypeError(f"unsupported tool parameter type: {hint!r}")


def _matches(value: Any, schema: dict) -> bool:
    kind = schema["type"]
    if kind == "array":
        return isinstance(value, list) and all(_matches(v, schema["items"]) for v in value)
    if isinstance(value, bool):
        return kind == "boolean"
    expected = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
    return isinstance(value, expected[kind])


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict
    fn: Callable

    def __call__(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)

    def invoke(self, args: dict) -> Any:
        """Validate model-supplied arguments before running anything."""
        properties = self.parameters["properties"]
        missing = set(self.parameters["required"]) - set(args)
        unknown = set(args) - set(properties)
        if missing or unknown:
            raise ValueError(f"missing: {sorted(missing)}, unknown: {sorted(unknown)}")
        for key, value in args.items():
            if not _matches(value, properties[key]):
                raise ValueError(f"{key!r} must be of type {properties[key]['type']}")
        return self.fn(**args)


def tool(fn: Callable) -> Tool:
    if not fn.__doc__:
        raise TypeError(f"{fn.__name__} needs a docstring: the model reads it")
    hints = get_type_hints(fn)
    properties, required = {}, []
    for name, param in inspect.signature(fn).parameters.items():
        properties[name] = _schema(hints.get(name))
        if param.default is inspect.Parameter.empty:
            required.append(name)
    parameters = {"type": "object", "properties": properties, "required": required}
    return Tool(fn.__name__, inspect.getdoc(fn), parameters, fn)
