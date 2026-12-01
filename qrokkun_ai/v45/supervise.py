"""Pv45 stage controller with v39 owned-group watchdog and 16h hard cutoff."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from qrokkun_ai.v24.core import file_hash
from qrokkun_ai.v25.core import S_SHA
from qrokkun_ai.v39.supervise import supervise_owned, validate_deadline
from .protocol import archive_source, consume_control
from .reference import verify_input
from .roles import stage_module
from .run import validate_inputs


def cuda_idle(a) -> None:
    if a.smoke or a.device != "cuda":
        return
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
        timeout=10,
    )
    if result.stdout.strip():
        raise RuntimeError("CUDA compute GPU busy: " + result.stdout.strip())


def preflight(a, directory) -> None:
    validate_inputs(a)
    if file_hash(a.spawner_checkpoint) != S_SHA:
        raise ValueError("frozen S file identity mismatch")
    verify_input(a.reference_checkpoint)
    cuda_idle(a)
    consume_control(a.control_dir, a.control_pins, lambda: Path(a.stop_path).exists())
    archive_source(a.source_commit, Path(directory) / "source.tar")


def stage_controller(a) -> int:
    """One controller, no restart; all child stages remain in the outer process group."""
    record: dict = dict(errors=[], owner_stop=[], stages=[])
    out = Path(a.out_dir)

    def persist() -> None:
        target = out.with_name(out.name + ".launcher") / "controller.json"
        target.write_text(json.dumps(record, indent=2) + "\n")

    common = [
        "--out-dir",
        str(out),
        "--control-dir",
        a.control_dir,
        "--source-commit",
        a.source_commit,
        "--reference-checkpoint",
        a.reference_checkpoint,
        "--spawner-checkpoint",
        a.spawner_checkpoint,
        "--control-pins",
        a.control_pins,
        "--scratch",
        a.scratch,
        "--stop-path",
        a.stop_path,
        "--device",
        a.device,
    ]
    if a.smoke:
        common += ["--smoke"]

    try:
        stages = [
            ("train", stage_module(a.role, "train"), a.deadline_epoch - 3600),
            ("final", stage_module(a.role, "final"), a.deadline_epoch - 120),
        ]
        for stage, module, deadline in stages:
            if stage == "final" and a.smoke:
                break
            if Path(a.stop_path).exists():
                record["owner_stop"].append("owner STOP")
                persist()
                return 1
            if time.time() >= deadline:
                record["errors"].append(stage + " deadline")
                persist()
                return 1
            if stage == "final":
                from .final import closure

                closure(out, lambda: Path(a.stop_path).exists())
            if Path(a.stop_path).exists():
                record["owner_stop"].append("owner STOP")
                persist()
                return 1
            if stage == "train":
                cuda_idle(a)
            if Path(a.stop_path).exists():
                record["owner_stop"].append("owner STOP")
                persist()
                return 1
            if time.time() >= deadline:
                raise InterruptedError("stage deadline")

            child = subprocess.Popen(
                [sys.executable, "-m", module, *common, "--deadline-epoch", str(deadline)],
                stdin=subprocess.DEVNULL,
            )
            row = dict(stage=stage, pid=child.pid, returncode=None)
            record["stages"].append(row)
            persist()
            while child.poll() is None:
                if Path(a.stop_path).exists() or time.time() >= deadline:
                    if Path(a.stop_path).exists():
                        record["owner_stop"].append("owner STOP")
                    if time.time() >= deadline:
                        record["errors"].append(stage + " deadline")
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)
                    row["returncode"] = child.returncode
                    persist()
                    return 1
                time.sleep(0.25)
            row["returncode"] = child.returncode
            if child.returncode:
                record["errors"].append(stage + " exit " + str(child.returncode))
            persist()
            if record["errors"] or record["owner_stop"]:
                return 1
        return 0
    except BaseException as exc:
        record["errors"].append(repr(exc))
        if Path(a.stop_path).exists() and "owner STOP" not in record["owner_stop"]:
            record["owner_stop"].append("owner STOP")
        persist()
        return 1


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "control-dir",
        "out-dir",
        "scratch",
        "source-commit",
        "stop-path",
        "spawner-checkpoint",
        "control-pins",
        "reference-checkpoint",
    ):
        p.add_argument("--" + key, required=True)
    p.add_argument("--deadline-epoch", required=True, type=float)
    p.add_argument("--device", default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--role", choices=("Pv45",), required=True)
    p.add_argument("--controller", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv=None) -> int:
    a = parser().parse_args(argv)
    if a.controller:
        return stage_controller(a)
    validate_deadline(a.deadline_epoch, a.stop_path)
    validate_inputs(a)
    pre = Path(a.out_dir + ".preflight")
    pre.mkdir(exist_ok=False)
    preflight(a, pre)
    if Path(a.out_dir).exists():
        raise FileExistsError(a.out_dir)
    command = [
        sys.executable,
        "-m",
        "qrokkun_ai.v45.supervise",
        *(sys.argv[1:] if argv is None else argv),
        "--controller",
    ]
    result = supervise_owned(
        command,
        Path(a.out_dir).with_name(Path(a.out_dir).name + ".launcher"),
        a.deadline_epoch,
        a.stop_path,
    )
    return 0 if result["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
