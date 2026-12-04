"""Validate JSON-compatible values against the contract types before use."""
import json
import math
from types import UnionType
from typing import Literal, Union, get_args, get_origin, get_type_hints, is_typeddict

from .contracts import RESULT_TYPES, SearchRequest, Settings


class ContractError(ValueError):
    pass


def validate(schema, value, path="$"):
    if is_typeddict(schema):
        if type(value) is not dict:
            raise ContractError(f"{path}: expected an object")
        fields = get_type_hints(schema)
        if fields.keys() != value.keys():
            missing = sorted(fields.keys() - value.keys())
            extra = sorted(value.keys() - fields.keys())
            raise ContractError(f"{path}: missing {missing}, extra {extra}")
        for key, field in fields.items():
            validate(field, value[key], f"{path}.{key}")
        if schema is Settings:
            if not 0 <= value["overlap"] < value["chunk_size"]:
                raise ContractError(f"{path}: overlap must be in [0, chunk_size)")
            for key in ("top_k", "context_budget", "max_retrieval_rounds", "max_steps"):
                if value[key] < 1:
                    raise ContractError(f"{path}.{key}: must be positive")
            if value["max_revisions"] < 0:
                raise ContractError(f"{path}.max_revisions: must be nonnegative")
        if schema is SearchRequest:
            if value["top_k"] < 1 or not value["queries"] or not all(q.strip() for q in value["queries"]):
                raise ContractError(f"{path}: supply nonblank queries and positive top_k")
        return
    origin, args = get_origin(schema), get_args(schema)
    if origin is Literal:
        valid = value in args
    elif origin in (UnionType, Union):
        for option in args:
            try:
                validate(option, value, path)
                return
            except ContractError:
                continue
        valid = False
    elif origin is list:
        if type(value) is not list:
            raise ContractError(f"{path}: expected an array")
        for i, item in enumerate(value):
            validate(args[0], item, f"{path}[{i}]")
        return
    elif schema is float:
        valid = type(value) in (float, int) and math.isfinite(value)
    else:
        valid = type(value) is schema
    if not valid:
        raise ContractError(f"{path}: expected {schema!s}")


def validate_result(agent, result):
    validate(RESULT_TYPES[agent], result)
    if agent == "supervisor" and (result["next_agent"] is None) == (result["outcome"] is None):
        raise ContractError("supervisor must choose one next agent or one terminal outcome")
    if agent == "router" and (result["route"] == "clarify") != bool(result["clarification_question"]):
        raise ContractError("clarify requires a question, other routes require null")
    if agent == "generator" and result["kind"] == "general" and result["cited_chunk_ids"]:
        raise ContractError("general answers require empty citations")
    return result


def parse_model_result(agent, raw_json):
    return validate_result(agent, json.loads(raw_json))
