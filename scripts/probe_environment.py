#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import psutil

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402


def run(command: list[str], env: dict[str, str] | None = None) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": command, "ok": False, "error": str(exc)}
    return {
        "command": command,
        "ok": result.returncode == 0,
        "returncode": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def directory_size(path: Path) -> int:
    total = 0
    for current, _, files in os.walk(path):
        for name in files:
            try:
                total += (Path(current) / name).stat().st_size
            except OSError:
                continue
    return total


def parse_gpus(result: dict[str, Any]) -> list[dict[str, Any]]:
    if not result.get("ok"):
        return []
    fields = [
        "index",
        "name",
        "memory_total_mib",
        "memory_free_mib",
        "memory_used_mib",
        "utilization_percent",
        "driver_version",
        "compute_capability",
    ]
    rows = []
    for line in result["stdout"].splitlines():
        values = [part.strip() for part in line.split(",")]
        if len(values) != len(fields):
            continue
        row = dict(zip(fields, values, strict=True))
        for key in (
            "index",
            "memory_total_mib",
            "memory_free_mib",
            "memory_used_mib",
            "utilization_percent",
        ):
            row[key] = int(row[key])
        rows.append(row)
    return rows


def backend_probe(config: dict[str, Any]) -> dict[str, Any]:
    environment = config["environment"]
    python = environment["backend_python"]
    packages = environment["backend_packages"]
    package_code = (
        "import importlib.metadata as m,json; "
        f"names={packages!r}; "
        "print(json.dumps({n:(m.version(n) if any((d.metadata.get('Name') or '').lower()==n.lower() for d in m.distributions()) else None) for n in names}))"
    )
    package_result = run([python, "-c", package_code])
    versions = {}
    if package_result.get("ok"):
        versions = json.loads(package_result["stdout"])

    gpu = str(config["determinism"]["gpu_device"])
    torch_code = (
        "import json,torch; "
        "print(json.dumps({'torch_version':torch.__version__,"
        "'torch_cuda_version':torch.version.cuda,"
        "'cudnn_version':torch.backends.cudnn.version(),"
        "'cuda_available':torch.cuda.is_available(),"
        "'visible_device_count':torch.cuda.device_count(),"
        "'visible_device_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,"
        "'device_capability':torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None,"
        "'compiled_arches':torch.cuda.get_arch_list() if torch.cuda.is_available() else []}))"
    )
    torch_env = os.environ.copy()
    torch_env["CUDA_VISIBLE_DEVICES"] = gpu
    torch_result = run([python, "-c", torch_code], env=torch_env)
    torch_runtime = {}
    if torch_result.get("ok"):
        torch_runtime = json.loads(torch_result["stdout"])
    return {
        "python": python,
        "package_versions": versions,
        "package_probe": package_result,
        "torch_runtime": torch_runtime,
        "torch_probe": torch_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, config_path = load_config(args.config)

    query = run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.free,memory.used,utilization.gpu,driver_version,compute_cap",
            "--format=csv,noheader,nounits",
        ]
    )
    smi = run(["nvidia-smi"])
    nvcc = run(["nvcc", "--version"])
    cuda_driver_version = None
    if smi.get("ok"):
        match = re.search(r"CUDA Version:\s*([\d.]+)", smi["stdout"])
        cuda_driver_version = match.group(1) if match else None

    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    disk = shutil.disk_usage(config["paths"]["work_dir"])
    model_storage = {
        name: {
            "id": model["id"],
            "path": model["path"],
            "exists": Path(model["path"]).is_dir(),
            "size_bytes": directory_size(Path(model["path"]))
            if Path(model["path"]).is_dir()
            else None,
        }
        for name, model in config["models"].items()
    }

    profile = {
        "schema_version": 1,
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "platform": {
            "hostname": platform.node(),
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "cpu": {
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "model": _cpu_model(),
        },
        "memory": {
            "total_bytes": memory.total,
            "available_bytes": memory.available,
            "swap_total_bytes": swap.total,
            "swap_used_bytes": swap.used,
        },
        "workspace_disk": {
            "path": config["paths"]["work_dir"],
            "total_bytes": disk.total,
            "used_bytes": disk.used,
            "free_bytes": disk.free,
        },
        "gpu": {
            "count": len(parse_gpus(query)),
            "devices": parse_gpus(query),
            "driver_reported_cuda_version": cuda_driver_version,
            "nvidia_smi_query": query,
        },
        "cuda_toolkit": {
            "nvcc_available": nvcc.get("ok", False),
            "nvcc_probe": nvcc,
        },
        "inference_backend": backend_probe(config),
        "model_storage": model_storage,
    }

    output = Path(config["paths"]["work_dir"]) / "environment_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


def _cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        return None
    return None


if __name__ == "__main__":
    main()

