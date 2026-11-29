"""Validation/serialization helpers reused from Project 2 planning.py."""
import json
from .data import InputError

def require(condition, message):
    if not condition:
        raise InputError(message)

def text(value):
    return isinstance(value, str) and bool(value.strip())

def number(value, low, high, integer=False):
    return type(value) in ((int,) if integer else (int, float)) and low <= value <= high

def fields(value, expected, name):
    require(isinstance(value, dict) and set(value) == set(expected), f"Invalid {name} fields")

def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
