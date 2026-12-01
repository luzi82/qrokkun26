"""Fixed schema roles mapped explicitly to their implementation packages."""
from pathlib import Path

PACKAGES = {"Pv45": "v45"}


def arm_package(role):
    if role not in PACKAGES:
        raise ValueError("fixed arm role")
    return PACKAGES[role]


def arm_contract(role):
    from .protocol import read

    return read(Path(__file__).parent.parent / arm_package(role), "contract.json")


def stage_module(role, stage):
    if stage not in ("train", "final"):
        raise ValueError("fixed stage")
    return "qrokkun_ai." + arm_package(role) + (".run" if stage == "train" else ".final")
