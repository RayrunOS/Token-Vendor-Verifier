import unittest

from glm53_verifier.schema import is_valid, validate_schema

SCHEMA = {
    "type": "object",
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "temperature": {"type": "number", "minimum": -50, "maximum": 100},
        "sunny": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2},
        "unit": {"type": "string", "enum": ["c", "f"]},
    },
    "required": ["city", "temperature"],
    "additionalProperties": False,
}


class SchemaTests(unittest.TestCase):
    def test_valid_object(self):
        self.assertTrue(is_valid({"city": "北京", "temperature": 26, "sunny": True}, SCHEMA))

    def test_missing_required(self):
        errors = validate_schema({"city": "北京"}, SCHEMA)
        self.assertTrue(any("missing required" in e for e in errors))

    def test_wrong_types(self):
        errors = validate_schema({"city": "北京", "temperature": "26"}, SCHEMA)
        self.assertTrue(any("expected type" in e for e in errors))

    def test_bool_is_not_integer_or_number(self):
        self.assertFalse(is_valid(True, {"type": "integer"}))
        self.assertFalse(is_valid(True, {"type": "number"}))
        self.assertTrue(is_valid(1, {"type": "number"}))

    def test_additional_properties_false(self):
        errors = validate_schema({"city": "北京", "temperature": 26, "extra": 1}, SCHEMA)
        self.assertTrue(any("additional property" in e for e in errors))

    def test_enum_range_items_pattern(self):
        self.assertFalse(is_valid({"city": "x", "temperature": 26, "unit": "k"}, SCHEMA))
        self.assertFalse(is_valid({"city": "x", "temperature": 200}, SCHEMA))
        self.assertFalse(is_valid({"city": "x", "temperature": 26, "tags": ["a", "b", "c"]}, SCHEMA))
        self.assertFalse(is_valid({"city": "", "temperature": 26}, SCHEMA))
        self.assertFalse(is_valid("abc", {"type": "string", "pattern": "^[0-9]+$"}))

    def test_combinators(self):
        schema = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
        self.assertTrue(is_valid("a", schema))
        self.assertTrue(is_valid(3, schema))
        self.assertFalse(is_valid(3.5, schema))
        one = {"oneOf": [{"type": "number", "minimum": 0}, {"type": "integer", "maximum": 10}]}
        self.assertFalse(is_valid(5, one))  # matches both
        self.assertTrue(is_valid(-1, one))
        self.assertTrue(is_valid(5.5, one))
        self.assertTrue(is_valid(5, {"allOf": [{"type": "integer"}, {"minimum": 0}]}))
        self.assertFalse(is_valid(5, {"not": {"type": "integer"}}))


if __name__ == "__main__":
    unittest.main()
