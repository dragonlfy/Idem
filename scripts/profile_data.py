#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pyarrow.compute as pc
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from svm.config import load_config  # noqa: E402


def file_inventory(root: Path) -> dict[str, Any]:
    total_size = 0
    total_files = 0
    extensions: Counter[str] = Counter()
    unreadable: list[dict[str, str]] = []
    zero_byte_files: list[str] = []
    for current, _, files in os.walk(root):
        for name in files:
            path = Path(current) / name
            total_files += 1
            extensions[path.suffix.lower() or "<none>"] += 1
            try:
                size = path.stat().st_size
                total_size += size
                if size == 0:
                    zero_byte_files.append(str(path))
                with path.open("rb") as handle:
                    handle.read(1)
            except OSError as exc:
                unreadable.append({"path": str(path), "error": str(exc)})
    return {
        "file_count": total_files,
        "total_size_bytes": total_size,
        "extensions": dict(sorted(extensions.items())),
        "zero_byte_files": zero_byte_files,
        "unreadable_files": unreadable,
    }


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    if not clean:
        return {"count": 0, "min": None, "median": None, "max": None}
    return {
        "count": len(clean),
        "min": min(clean),
        "median": statistics.median(clean),
        "max": max(clean),
    }


def parse_fault_dir(name: str, fault_types: list[str]) -> tuple[str, str | None]:
    for fault_type in sorted(fault_types, key=len, reverse=True):
        suffix = f"_{fault_type}"
        if name.endswith(suffix):
            return name[: -len(suffix)], fault_type
    return name, None


def scan_csv_times(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline()
        header = next(csv.reader([header_line]))
        first = None
        last = None
        prior = None
        deltas: Counter[float] = Counter()
        rows = 0
        malformed = 0
        for line in handle:
            token = line.partition(",")[0]
            try:
                timestamp = float(token)
            except ValueError:
                malformed += 1
                continue
            rows += 1
            first = timestamp if first is None else first
            last = timestamp
            if prior is not None and timestamp > prior:
                deltas[round(timestamp - prior, 9)] += 1
            prior = timestamp
    common = deltas.most_common(5)
    return {
        "path": str(path),
        "columns": len(header),
        "column_names": header,
        "rows": rows,
        "malformed_time_rows": malformed,
        "start_epoch_s": first,
        "end_epoch_s": last,
        "duration_s": (last - first) if first is not None and last is not None else None,
        "positive_time_delta_counts": [
            {"delta_s": delta, "count": count} for delta, count in common
        ],
    }


def infer_rcaeval_services(columns: list[str]) -> dict[str, list[str]]:
    services: set[str] = set()
    resource_components: set[str] = set()
    online_suffixes = (
        "_cpu",
        "_mem",
        "_workload",
        "_error",
        "_latency-50",
        "_latency-90",
        "_latency-95",
        "_latency-99",
    )
    for column in columns:
        for marker in ("_container-", "_istio-"):
            if marker in column:
                services.add(column.split(marker, 1)[0])
        if "_container-" in column:
            resource_components.add(column.split("_container-", 1)[0])
        for suffix in online_suffixes:
            if column.endswith(suffix):
                services.add(column[: -len(suffix)])
                if suffix in ("_cpu", "_mem"):
                    resource_components.add(column[: -len(suffix)])
                break
    return {
        "metric_entities": sorted(
            service for service in services if service and service != "time"
        ),
        "resource_components": sorted(
            service
            for service in resource_components
            if service and service != "time"
        ),
    }


def profile_rcaeval(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    root = Path(spec["path"])
    faults = []
    cases = []
    all_services: set[str] = set()
    resource_components: set[str] = set()
    target_services: set[str] = set()
    fault_types_seen: set[str] = set()
    unreadable: list[dict[str, str]] = []
    data_profiles = []
    simple_profiles = []

    fault_dirs = sorted(path for path in root.iterdir() if path.is_dir())
    for fault_dir in fault_dirs:
        target, fault_type = parse_fault_dir(fault_dir.name, spec["fault_types"])
        target_services.add(target)
        if fault_type:
            fault_types_seen.add(fault_type)
        runs = sorted(
            (path for path in fault_dir.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )
        faults.append(
            {
                "scenario": fault_dir.name,
                "target_service": target,
                "fault_type": fault_type,
                "replicates": len(runs),
            }
        )
        for run in runs:
            case = {
                "case_id": f"{fault_dir.name}/{run.name}",
                "target_service": target,
                "fault_type": fault_type,
                "replicate": run.name,
            }
            inject_path = run / "inject_time.txt"
            try:
                case["inject_time_epoch_s"] = int(
                    inject_path.read_text(encoding="utf-8").strip()
                )
            except (OSError, ValueError) as exc:
                case["inject_time_epoch_s"] = None
                unreadable.append({"path": str(inject_path), "error": str(exc)})

            data_path = run / "data.csv"
            if data_path.is_file():
                try:
                    profile = scan_csv_times(data_path)
                    data_profiles.append(profile)
                    inferred = infer_rcaeval_services(profile["column_names"])
                    all_services.update(inferred["metric_entities"])
                    resource_components.update(inferred["resource_components"])
                    case["data"] = {
                        key: profile[key]
                        for key in (
                            "rows",
                            "columns",
                            "start_epoch_s",
                            "end_epoch_s",
                            "duration_s",
                            "positive_time_delta_counts",
                        )
                    }
                    if case["inject_time_epoch_s"] is not None:
                        case["data"]["inject_offset_from_start_s"] = (
                            case["inject_time_epoch_s"] - profile["start_epoch_s"]
                        )
                        case["data"]["coverage_after_injection_s"] = (
                            profile["end_epoch_s"] - case["inject_time_epoch_s"]
                        )
                except (OSError, csv.Error, ValueError) as exc:
                    unreadable.append({"path": str(data_path), "error": str(exc)})
            else:
                unreadable.append({"path": str(data_path), "error": "missing"})

            simple_path = run / "simple_data.csv"
            if simple_path.is_file():
                try:
                    simple = scan_csv_times(simple_path)
                    simple_profiles.append(simple)
                    case["simple_data"] = {
                        key: simple[key]
                        for key in (
                            "rows",
                            "columns",
                            "start_epoch_s",
                            "end_epoch_s",
                            "duration_s",
                            "positive_time_delta_counts",
                        )
                    }
                except (OSError, csv.Error, ValueError) as exc:
                    unreadable.append({"path": str(simple_path), "error": str(exc)})
            cases.append(case)

    duration_stats = describe(
        profile["duration_s"]
        for profile in data_profiles
        if profile["duration_s"] is not None
    )
    row_stats = describe(profile["rows"] for profile in data_profiles)
    column_stats = describe(profile["columns"] for profile in data_profiles)
    resolutions: Counter[float] = Counter()
    duration_counts: Counter[float] = Counter()
    column_counts: Counter[int] = Counter()
    schema_families: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for profile in data_profiles:
        duration_counts[float(profile["duration_s"])] += 1
        column_counts[int(profile["columns"])] += 1
        schema_families[tuple(profile["column_names"])].append(profile["path"])
        for item in profile["positive_time_delta_counts"]:
            resolutions[item["delta_s"]] += item["count"]

    inject_offsets = [
        case["data"]["inject_offset_from_start_s"]
        for case in cases
        if case.get("data", {}).get("inject_offset_from_start_s") is not None
    ]
    post_inject = [
        case["data"]["coverage_after_injection_s"]
        for case in cases
        if case.get("data", {}).get("coverage_after_injection_s") is not None
    ]

    return {
        "name": name,
        "kind": spec["kind"],
        "path": str(root),
        "exists": root.is_dir(),
        "inventory": file_inventory(root),
        "modalities": {
            "metrics": {
                "present": bool(data_profiles),
                "format": "wide CSV; first column is Unix epoch seconds; remaining columns are metric series",
            },
            "logs": {
                "present": False,
                "format": None,
                "evidence": "No log-named or log-schema file found in the complete inventory.",
            },
            "traces": {
                "present": False,
                "format": None,
                "evidence": "Istio request/latency columns are aggregate metrics, not spans; no trace/span file exists.",
            },
        },
        "fault_scenarios": len(faults),
        "case_count": len(cases),
        "replicates_per_scenario": dict(
            sorted(Counter(item["replicates"] for item in faults).items())
        ),
        "fault_types": sorted(fault_types_seen),
        "fault_target_services": sorted(target_services),
        "observed_component_count": len(all_services),
        "observed_components": sorted(all_services),
        "resource_component_count": len(resource_components),
        "resource_components": sorted(resource_components),
        "component_count_note": (
            "resource_component_count uses CPU/memory or container-resource prefixes; "
            "observed_component_count also includes request/workload/proxy aliases."
        ),
        "schema_family_count": len(schema_families),
        "schema_families": sorted(
            (
                {
                    "schema_sha256": hashlib.sha256(
                        json.dumps(header, ensure_ascii=False).encode("utf-8")
                    ).hexdigest(),
                    "columns": len(header),
                    "case_count": len(paths),
                    "example_path": paths[0],
                }
                for header, paths in schema_families.items()
            ),
            key=lambda item: (-item["case_count"], item["columns"]),
        ),
        "time": {
            "coverage_duration_s": duration_stats,
            "rows_per_case": row_stats,
            "columns_per_case": column_stats,
            "positive_time_delta_counts": [
                {"delta_s": delta, "count": count}
                for delta, count in resolutions.most_common(10)
            ],
            "coverage_duration_counts": [
                {"duration_s": duration, "case_count": count}
                for duration, count in duration_counts.most_common()
            ],
            "column_count_distribution": [
                {"columns": columns, "case_count": count}
                for columns, count in column_counts.most_common()
            ],
            "injection_offset_from_start_s": describe(inject_offsets),
            "coverage_after_injection_s": describe(post_inject),
            "interpretation": "Rows are regularly sampled metric snapshots; resolution is the dominant positive time delta.",
        },
        "ground_truth": {
            "fault_target_and_type": "Encoded in the scenario directory name <service>_<fault_type>.",
            "injection_time": "Stored as Unix epoch seconds in inject_time.txt for every run.",
            "separate_label_file": False,
        },
        "topology": {
            "available": False,
            "reason": "No span-level trace or explicit edge list is present; the wide metrics retain per-component aggregates but not caller-callee edges.",
        },
        "full_metric_schema": data_profiles[0]["column_names"] if data_profiles else [],
        "derived_simple_csv_present": bool(simple_profiles),
        "cases": cases,
        "read_errors": unreadable,
    }


def parquet_time_profile(path: Path) -> dict[str, Any]:
    parquet = pq.ParquetFile(path)
    schema = parquet.schema_arrow
    result: dict[str, Any] = {
        "path": str(path),
        "rows": parquet.metadata.num_rows,
        "row_groups": parquet.metadata.num_row_groups,
        "schema": [{"name": field.name, "type": str(field.type)} for field in schema],
    }
    if "time" in schema.names and parquet.metadata.num_rows:
        column = pq.read_table(path, columns=["time"])["time"].combine_chunks()
        bounds = pc.min_max(column).as_py()
        start = bounds["min"]
        end = bounds["max"]
        result.update(
            {
                "start_time": start.isoformat(),
                "end_time": end.isoformat(),
                "duration_s": (end - start).total_seconds(),
            }
        )
    return result


def metric_cadence(path: Path) -> Counter[float]:
    table = pq.read_table(path, columns=["time", "metric", "service_name"])
    groups: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for timestamp, metric, service in zip(
        table["time"].to_pylist(),
        table["metric"].to_pylist(),
        table["service_name"].to_pylist(),
        strict=True,
    ):
        if timestamp is not None:
            groups[(service or "", metric or "")].append(timestamp)
    counts: Counter[float] = Counter()
    for timestamps in groups.values():
        unique = sorted(set(timestamps))
        for prior, current in zip(unique, unique[1:]):
            delta = (current - prior).total_seconds()
            if delta > 0:
                counts[round(delta, 3)] += 1
    return counts


def distinct_values(path: Path, column: str) -> set[str]:
    schema = pq.ParquetFile(path).schema_arrow
    if column not in schema.names:
        return set()
    values = pq.read_table(path, columns=[column])[column].to_pylist()
    return {str(value) for value in values if value not in (None, "")}


def profile_ops_lite(name: str, spec: dict[str, Any]) -> dict[str, Any]:
    root = Path(spec["path"])
    cases_root = root / "cases"
    case_dirs = sorted(path for path in cases_root.iterdir() if path.is_dir())
    cases = []
    read_errors: list[dict[str, str]] = []
    services: set[str] = set()
    fault_types: Counter[str] = Counter()
    ground_truth_services: set[str] = set()
    file_profiles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cadence: Counter[float] = Counter()
    graph_nodes: list[int] = []
    graph_edges: list[int] = []
    label_counts: Counter[str] = Counter()
    benchmark_counts: Counter[str] = Counter()
    injection_durations: list[float] = []

    expected_parquet = (
        "normal_metrics.parquet",
        "abnormal_metrics.parquet",
        "normal_traces.parquet",
        "abnormal_traces.parquet",
        "abnormal_logs.parquet",
    )
    for case_dir in case_dirs:
        case: dict[str, Any] = {"case_id": case_dir.name, "files": {}}
        injection_path = case_dir / "injection.json"
        try:
            injection = json.loads(injection_path.read_text(encoding="utf-8"))
            case["injection"] = {
                key: injection.get(key)
                for key in (
                    "id",
                    "name",
                    "fault_type",
                    "category",
                    "pre_duration",
                    "start_time",
                    "end_time",
                    "state",
                    "status",
                    "benchmark_name",
                    "source",
                    "groundtruth_source",
                )
            }
            case["injection"]["engine_config_summary"] = injection.get(
                "engine_config_summary", []
            )
            case["injection"]["ground_truth"] = injection.get("ground_truth", [])
            if injection.get("fault_type"):
                fault_types[injection["fault_type"]] += 1
            if injection.get("benchmark_name"):
                benchmark_counts[injection["benchmark_name"]] += 1
            if injection.get("start_time") and injection.get("end_time"):
                start = datetime.fromisoformat(injection["start_time"])
                end = datetime.fromisoformat(injection["end_time"])
                injection_durations.append((end - start).total_seconds())
            for truth in injection.get("ground_truth", []):
                ground_truth_services.update(truth.get("service", []))
        except (OSError, json.JSONDecodeError) as exc:
            read_errors.append({"path": str(injection_path), "error": str(exc)})

        label_path = case_dir / "label.txt"
        try:
            label = label_path.read_text(encoding="utf-8").strip()
            case["label"] = label
            label_counts[label] += 1
        except OSError as exc:
            read_errors.append({"path": str(label_path), "error": str(exc)})

        graph_path = case_dir / "causal_graph.json"
        try:
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
            nodes = len(graph.get("nodes", []))
            edges = len(graph.get("edges", []))
            graph_nodes.append(nodes)
            graph_edges.append(edges)
            case["causal_graph"] = {
                "nodes": nodes,
                "edges": edges,
                "root_resolution_method": graph.get("root_resolution_method"),
                "root_causes": graph.get("root_causes", []),
            }
            services.update(graph.get("component_to_service", {}).values())
        except (OSError, json.JSONDecodeError) as exc:
            read_errors.append({"path": str(graph_path), "error": str(exc)})

        for filename in expected_parquet:
            path = case_dir / filename
            try:
                profile = parquet_time_profile(path)
                file_profiles[filename].append(profile)
                case["files"][filename] = {
                    key: value for key, value in profile.items() if key != "schema"
                }
                services.update(distinct_values(path, "service_name"))
                if filename.endswith("metrics.parquet"):
                    cadence.update(metric_cadence(path))
            except (OSError, ValueError) as exc:
                read_errors.append({"path": str(path), "error": str(exc)})
        cases.append(case)

    modality_files = {
        "metrics": ["normal_metrics.parquet", "abnormal_metrics.parquet"],
        "traces": ["normal_traces.parquet", "abnormal_traces.parquet"],
        "logs": ["abnormal_logs.parquet"],
    }
    modalities = {}
    for modality, filenames in modality_files.items():
        schemas = {
            tuple((item["name"], item["type"]) for item in profile["schema"])
            for filename in filenames
            for profile in file_profiles[filename]
        }
        modalities[modality] = {
            "present": all(file_profiles[filename] for filename in filenames),
            "expected_case_count": len(case_dirs),
            "complete_case_count": sum(
                all(filename in case["files"] for filename in filenames)
                for case in cases
            ),
            "complete_for_all_cases": all(
                all(filename in case["files"] for filename in filenames)
                for case in cases
            ),
            "valid_files_by_name": {
                filename: len(file_profiles[filename]) for filename in filenames
            },
            "files": filenames,
            "format": "Parquet, long/event table",
            "schemas_consistent_across_cases": len(schemas) == 1,
            "schema": file_profiles[filenames[0]][0]["schema"]
            if file_profiles[filenames[0]]
            else [],
            "rows_per_file": describe(
                profile["rows"]
                for filename in filenames
                for profile in file_profiles[filename]
            ),
            "coverage_duration_s": describe(
                profile["duration_s"]
                for filename in filenames
                for profile in file_profiles[filename]
                if profile.get("duration_s") is not None
            ),
        }
    modalities["logs"]["normal_interval_available"] = False
    modalities["logs"]["note"] = (
        "Only abnormal_logs.parquet is supplied; there is no normal_logs.parquet."
    )
    modalities["traces"]["sampling"] = "Event-driven spans; no fixed sampling cadence is encoded."
    modalities["logs"]["sampling"] = "Event-driven records; no fixed sampling cadence is encoded."
    modalities["metrics"]["sampling"] = {
        "definition": "Positive deltas within each (service_name, metric) series, rounded to milliseconds.",
        "dominant_delta_counts": [
            {"delta_s": delta, "count": count}
            for delta, count in cadence.most_common(20)
        ],
    }

    complete_cases = [
        case["case_id"]
        for case in cases
        if case.get("injection")
        and case.get("label") is not None
        and case.get("causal_graph")
        and all(filename in case["files"] for filename in expected_parquet)
    ]

    return {
        "name": name,
        "kind": spec["kind"],
        "path": str(root),
        "exists": root.is_dir(),
        "inventory": file_inventory(root),
        "case_count": len(case_dirs),
        "complete_case_count": len(complete_cases),
        "complete_case_ids": complete_cases,
        "modalities": modalities,
        "fault_types": dict(sorted(fault_types.items())),
        "benchmark_names": dict(sorted(benchmark_counts.items())),
        "injection_duration_s": describe(injection_durations),
        "labels": dict(sorted(label_counts.items())),
        "ground_truth": {
            "source": "injection.json: engine_config(_summary), start/end times, and ground_truth service/pod/container/function fields.",
            "services": sorted(ground_truth_services),
        },
        "observed_service_count": len(services),
        "observed_services": sorted(services),
        "topology": {
            "available": True,
            "sources": [
                "normal_traces.parquet and abnormal_traces.parquet contain trace_id/span_id/parent_span_id",
                "causal_graph.json contains explicit nodes and directed source/target edges",
            ],
            "causal_graph_nodes_per_case": describe(graph_nodes),
            "causal_graph_edges_per_case": describe(graph_edges),
        },
        "cases": cases,
        "read_errors": read_errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config, config_path = load_config(args.config)
    datasets = {}
    for name, spec in config["datasets"].items():
        if spec["kind"] == "rcaeval_csv":
            datasets[name] = profile_rcaeval(name, spec)
        elif spec["kind"] == "ops_lite_parquet":
            datasets[name] = profile_ops_lite(name, spec)
        else:
            raise ValueError(f"Unsupported dataset kind: {spec['kind']}")

    profile = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "datasets": datasets,
    }
    output = Path(config["paths"]["work_dir"]) / "data_profile.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(profile, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(output)


if __name__ == "__main__":
    main()
