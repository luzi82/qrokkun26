"""Explicit Pv47 role registry and contract loader."""
from __future__ import annotations

import json
from pathlib import Path

ROLE_TO_PACKAGE = {"Pv47": "qrokkun_ai.v47"}


def arm_package(role: str) -> str:
    if role not in ROLE_TO_PACKAGE:
        raise ValueError(f"unsupported v47 arm role: {role!r}")
    return ROLE_TO_PACKAGE[role]


def arm_contract(role: str) -> dict:
    arm_package(role)
    path = Path(__file__).with_name("contract.json")
    return json.loads(path.read_text())


def stage_module(role: str, stage: str) -> str:
    pkg = arm_package(role)
    if stage not in ("train", "final"):
        raise ValueError(f"unsupported stage: {stage!r}")
    return f"{pkg}.{'run' if stage == 'train' else 'final'}"
