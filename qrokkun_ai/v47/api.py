"""Stable experiment inspection API; no tensor file loads or execution."""
from .roles import arm_contract, stage_module
from .fingerprint import source_digest, source_files
from .protocol import archive_source, freeze_control, consume_control
from .supervise import stage_argv


def current_protocol():
    return arm_contract('Pv47')


def input_contract():
    c = current_protocol()
    return {k:c[k] for k in ('spawner_file_sha','spawner_state_sha','initial_player_state_sha')}
