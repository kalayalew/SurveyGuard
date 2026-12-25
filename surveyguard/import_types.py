"""Conservative, value-based storage suggestions for delimited text."""

from decimal import Decimal, InvalidOperation
import re

import pandas as pd


def _number_text(value, decimal, thousands):
    if not isinstance(value, str) or value != value.strip():
        return None
    if decimal != "." and "." in value and thousands != ".":
        return None
    if thousands:
        integer = value.split(decimal, 1)[0].lstrip("-")
        if thousands in integer and not re.fullmatch(r"[1-9][0-9]{0,2}(?:" + re.escape(thousands) + r"[0-9]{3})+", integer):
            return None
        if decimal in value and thousands in value.split(decimal, 1)[1]:
            return None
        value = value.replace(thousands, "")
    if decimal != ".":
        value = value.replace(decimal, ".")
    if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?", value):
        return None
    return value


def suggest_text_storage(series, *, decimal=".", thousands=None, preserve_identifiers=True):
    """Return a reversible storage suggestion and explain ambiguous representations."""
    values = series.dropna()
    if not len(values):
        return "string", "Entirely missing; storage cannot be inferred.", False
    if not all(isinstance(value, str) for value in values):
        return "native", "Preserve native storage.", False
    texts = values.tolist()
    if any(re.fullmatch(r"-?0[0-9]+(?:\.[0-9]+)?", value) for value in texts):
        return "string", "Leading zeros may encode identifiers or category codes; spelling retained.", True
    numeric = [_number_text(value, decimal, thousands) for value in texts]
    if all(value is not None for value in numeric):
        numbers = [Decimal(value) for value in numeric]
        if any(len(number.as_tuple().digits) > 15 or abs(number) >= Decimal(10**15) for number in numbers):
            return "string", "Large or precision-sensitive numeric-looking values retained as text.", True
        if any(value.startswith("-") and number == 0 for value, number in zip(numeric, numbers)):
            return "string", "Signed zero spelling retained for review.", False
        name_tokens = re.split(r"[^a-z0-9]+", str(series.name).lower())
        integral = all("." not in value for value in numeric)
        if preserve_identifiers and integral and len(set(texts)) == len(texts) and set(name_tokens) & {"id", "identifier", "key", "code"}:
            return "string", "Unique integer-looking codes with an identifier-like name retained for review.", True
        if integral:
            return "integer", "All observed fields are unambiguous bounded integers.", False
        try:
            exact = all(Decimal(str(float(number))) == number for number in numbers)
        except (OverflowError, InvalidOperation):
            exact = False
        if exact:
            return "float", "All observed decimals round-trip through ordinary numerical storage.", False
        return "string", "Decimal precision may change; original strings retained.", False
    if all(re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?)?", value) for value in texts):
        try:
            pd.to_datetime(values, format="ISO8601", errors="raise")
            return "datetime", "Unambiguous ISO date or timestamp values.", False
        except (ValueError, TypeError, OverflowError):
            return "string", "Invalid or unsupported ISO dates retained for review.", False
    if all(value.lower() in {"true", "false"} for value in texts) and len({value.lower() for value in texts}) == 2:
        if set(texts) <= {"true", "false"} or set(texts) <= {"True", "False"}:
            return "boolean", "Consistent literal True/False values; numeric binary codes remain numeric.", False
    if any(value is not None for value in numeric):
        return "string", "Mixed numerical and textual fields; no partial automatic conversion.", False
    return "string", "Observed text or category codes retained.", False
