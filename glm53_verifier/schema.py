"""Minimal JSON Schema validator (stdlib only).

Supports the subset of draft-07 keywords needed to validate structured outputs
and tool-call arguments in the verifier: type, nullable, enum, const,
properties, required, additionalProperties, items, min/max items,
min/max length, pattern, minimum/maximum, anyOf/oneOf/allOf/not.
"""

from __future__ import annotations

import re
from typing import Any


def _type_ok(instance: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "null":
        return instance is None
    return False


def validate_schema(instance: Any, schema: Any, path: str = "$") -> list[str]:
    errors: list[str] = []
    if schema is True or schema is None:
        return errors
    if schema is False:
        return [f"{path}: schema is false (no value allowed)"]
    if not isinstance(schema, dict):
        return errors

    if instance is None and schema.get("nullable") is True:
        return errors

    if "type" in schema:
        expected = schema["type"]
        types = expected if isinstance(expected, list) else [expected]
        if not any(_type_ok(instance, t) for t in types):
            errors.append(
                f"{path}: expected type {'/'.join(map(str, types))}, got {type(instance).__name__}"
            )
            return errors

    if "enum" in schema:
        if instance not in schema["enum"]:
            errors.append(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if "const" in schema:
        if instance != schema["const"]:
            errors.append(f"{path}: value {instance!r} != const {schema['const']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            errors.append(f"{path}: string longer than maxLength {schema['maxLength']}")
        if "pattern" in schema:
            try:
                if re.search(schema["pattern"], instance) is None:
                    errors.append(f"{path}: string does not match pattern {schema['pattern']!r}")
            except re.error:
                pass

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: {instance} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and instance <= schema["exclusiveMinimum"]:
            errors.append(f"{path}: {instance} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and instance >= schema["exclusiveMaximum"]:
            errors.append(f"{path}: {instance} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array shorter than minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: array longer than maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], dict):
            for idx, item in enumerate(instance):
                errors.extend(validate_schema(item, schema["items"], f"{path}[{idx}]"))

    if isinstance(instance, dict):
        props = schema.get("properties")
        props = props if isinstance(props, dict) else {}
        for req in schema.get("required", []) or []:
            if req not in instance:
                errors.append(f"{path}: missing required property {req!r}")
        for key, value in instance.items():
            if key in props:
                errors.extend(validate_schema(value, props[key], f"{path}.{key}"))
            else:
                extra = schema.get("additionalProperties", True)
                if extra is False:
                    errors.append(f"{path}: additional property {key!r} is not allowed")
                elif isinstance(extra, dict):
                    errors.extend(validate_schema(value, extra, f"{path}.{key}"))

    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(validate_schema(instance, sub, path))

    if "anyOf" in schema:
        if not any(not validate_schema(instance, sub, path) for sub in schema["anyOf"]):
            errors.append(f"{path}: value does not match anyOf")

    if "oneOf" in schema:
        matches = sum(1 for sub in schema["oneOf"] if not validate_schema(instance, sub, path))
        if matches != 1:
            errors.append(f"{path}: value matches {matches} of oneOf branches (expected 1)")

    if "not" in schema:
        if not validate_schema(instance, schema["not"], path):
            errors.append(f"{path}: value matches disallowed 'not' schema")

    return errors


def is_valid(instance: Any, schema: Any) -> bool:
    return not validate_schema(instance, schema)
