"""A small JSON Schema validator (a subset of draft 2020-12), so that the suite needs no extra dependency to check
the answers codes send it. Keywords: type, const, enum, required, properties, additionalProperties, items, minItems,
maxItems, minLength, pattern, minimum, anyOf, oneOf, if / then / else, $ref to "#/$defs/<name>", and the annotations
($schema, $id, $defs, title, description, $comment). Any other keyword is an error (``SchemaError``), so a schema
never silently asks for a check this module does not make.

    errors = validate(instance, schema)       # [] when valid, else one message per violation, with its JSON path
"""
from __future__ import annotations

import re

ANNOTATIONS = {"$schema", "$id", "$defs", "title", "description", "$comment", "examples"}
CHECKS = {"type", "const", "enum", "required", "properties", "additionalProperties", "items", "minItems",
          "maxItems", "minLength", "pattern", "minimum", "anyOf", "oneOf", "if", "then", "else", "$ref"}
TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}


class SchemaError(ValueError):
    """The schema itself uses a keyword this validator does not implement, or a bad $ref."""


def _is_type(x, t) -> bool:
    if t == "number":
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    if t == "integer":
        return isinstance(x, int) and not isinstance(x, bool)
    if t not in TYPES:
        raise SchemaError(f"unknown type {t!r}")
    return isinstance(x, TYPES[t])


def _resolve(ref: str, root: dict) -> dict:
    if not ref.startswith("#/$defs/"):
        raise SchemaError(f"only local refs '#/$defs/<name>' are supported, not {ref!r}")
    name = ref[len("#/$defs/"):]
    try:
        return root["$defs"][name]
    except KeyError:
        raise SchemaError(f"unresolved $ref {ref!r}") from None


def keywords_used(schema, out=None) -> set:
    """Every keyword the schema uses (to check it against CHECKS | ANNOTATIONS)."""
    out = set() if out is None else out
    if isinstance(schema, dict):
        for k, v in schema.items():
            out.add(k)
            if k in ("properties", "$defs"):
                for sub in v.values():
                    keywords_used(sub, out)
            elif k in ("items", "additionalProperties", "if", "then", "else") and isinstance(v, dict):
                keywords_used(v, out)
            elif k in ("anyOf", "oneOf"):
                for sub in v:
                    keywords_used(sub, out)
    return out


def check_schema(schema: dict):
    bad = keywords_used(schema) - CHECKS - ANNOTATIONS
    if bad:
        raise SchemaError(f"schema uses keywords this validator does not implement: {sorted(bad)}")


def validate(x, schema: dict, root: dict | None = None, path: str = "$") -> list:
    """Messages for every violation of ``schema`` by ``x`` (empty list: valid)."""
    root = schema if root is None else root
    if schema is True or schema == {}:
        return []
    if schema is False:
        return [f"{path}: not allowed"]
    errs = []
    for k in schema:
        if k not in CHECKS and k not in ANNOTATIONS:
            raise SchemaError(f"keyword {k!r} at {path} is not implemented")
    if "$ref" in schema:
        errs += validate(x, _resolve(schema["$ref"], root), root, path)
    if "type" in schema:
        ts = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(x, t) for t in ts):
            return errs + [f"{path}: type {'/'.join(ts)} expected, got {type(x).__name__} {_short(x)}"]
    if "const" in schema and not _equal(x, schema["const"]):
        errs.append(f"{path}: must be {schema['const']!r}, got {_short(x)}")
    if "enum" in schema and not any(_equal(x, e) for e in schema["enum"]):
        errs.append(f"{path}: one of {schema['enum']!r}, got {_short(x)}")
    if isinstance(x, dict):
        for r in schema.get("required", []):
            if r not in x:
                errs.append(f"{path}: missing field {r!r}")
        props = schema.get("properties", {})
        for k, v in x.items():
            if k in props:
                errs += validate(v, props[k], root, f"{path}.{k}")
            elif "additionalProperties" in schema:
                ap = schema["additionalProperties"]
                if ap is False:
                    errs.append(f"{path}: unexpected field {k!r}")
                elif isinstance(ap, dict):
                    errs += validate(v, ap, root, f"{path}.{k}")
    if isinstance(x, list):
        if "minItems" in schema and len(x) < schema["minItems"]:
            errs.append(f"{path}: at least {schema['minItems']} items, got {len(x)}")
        if "maxItems" in schema and len(x) > schema["maxItems"]:
            errs.append(f"{path}: at most {schema['maxItems']} items, got {len(x)}")
        if "items" in schema:
            for i, v in enumerate(x):
                errs += validate(v, schema["items"], root, f"{path}[{i}]")
    if isinstance(x, str):
        if "minLength" in schema and len(x) < schema["minLength"]:
            errs.append(f"{path}: at least {schema['minLength']} characters, got {_short(x)}")
        if "pattern" in schema and not re.search(schema["pattern"], x):
            errs.append(f"{path}: must match {schema['pattern']!r}, got {_short(x)}")
    if "minimum" in schema and _is_type(x, "number") and x < schema["minimum"]:
        errs.append(f"{path}: >= {schema['minimum']}, got {x!r}")
    if "anyOf" in schema:
        subs = [validate(x, s, root, path) for s in schema["anyOf"]]
        if all(subs):
            errs.append(f"{path}: matches none of anyOf (" +
                        " | ".join(f"option {i + 1}: {'; '.join(e)}" for i, e in enumerate(subs)) + ")")
    if "oneOf" in schema:
        subs = [validate(x, s, root, path) for s in schema["oneOf"]]
        n = sum(1 for s in subs if not s)
        if n != 1:
            errs.append(f"{path}: matches {n} of oneOf, needs exactly 1" +
                        (f" ({'; '.join(min(subs, key=len))})" if n == 0 else ""))
    if "if" in schema:
        if not validate(x, schema["if"], root, path):
            if "then" in schema:
                errs += validate(x, schema["then"], root, path)
        elif "else" in schema:
            errs += validate(x, schema["else"], root, path)
    return errs


def _equal(a, b) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    return a == b


def _short(x) -> str:
    s = repr(x)
    return s if len(s) <= 60 else s[:57] + "..."
