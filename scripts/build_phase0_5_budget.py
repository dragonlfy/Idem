#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "work"
RESULTS = PROJECT_ROOT / "results"


def load_json(name: str) -> dict[str, Any]:
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def scenario_budget(
    name: str,
    values: dict[str, Any],
    base: dict[str, Any],
    probe: dict[str, Any],
) -> dict[str, Any]:
    logical_per_window = sum(layer["logical_artifact_count"] for layer in probe["layers"])
    physical_per_window = probe["full_oracle_window"]["call_count"]
    gpu_hours_per_window = probe["full_oracle_window"]["generation_gpu_hours"]
    retry_factor = physical_per_window / logical_per_window
    gpu_hours_per_physical_call = gpu_hours_per_window / physical_per_window
    gpu_hours_per_logical_artifact = gpu_hours_per_window / logical_per_window

    repositories = int(values["code_repositories"])
    commits = int(values["commits_per_repository"])
    code_initial_per_repo = (
        int(base["source_files_per_repository"])
        + int(base["modules_per_repository"])
        + 2
    )
    code_incremental_per_commit = (
        int(base["changed_files_per_commit"])
        + int(base["modules_per_commit"])
        + 2
    )
    code_cache_miss_artifacts = repositories * (
        code_initial_per_repo + commits * code_incremental_per_commit
    )
    code_nominal_full_oracle_calls = repositories * (commits + 1) * code_initial_per_repo
    code_exact_cache_hits = code_nominal_full_oracle_calls - code_cache_miss_artifacts
    code_gpu_hours = (
        code_cache_miss_artifacts
        * gpu_hours_per_logical_artifact
        * float(base["code_prompt_gpu_cost_multiplier"])
    )
    code_gpu_hours_without_cache = (
        code_nominal_full_oracle_calls
        * gpu_hours_per_logical_artifact
        * float(base["code_prompt_gpu_cost_multiplier"])
    )

    window_seconds = int(values["window_size_s"])
    ops_windows = (
        int(base["ops_lite_complete_cases"])
        * int(base["ops_lite_intervals_per_case"])
        * math.ceil(int(base["ops_lite_interval_seconds"]) / window_seconds)
    )
    sensitivity_cases = int(values.get("ops_window_sensitivity_cases", 0))
    sensitivity_window = int(
        values.get("ops_window_sensitivity_window_size_s", window_seconds)
    )
    sensitivity_windows = (
        sensitivity_cases
        * int(base["ops_lite_intervals_per_case"])
        * math.ceil(int(base["ops_lite_interval_seconds"]) / sensitivity_window)
    )
    ops_total_windows = ops_windows + sensitivity_windows
    ops_logical_artifacts = ops_total_windows * logical_per_window
    ops_gpu_hours = ops_total_windows * gpu_hours_per_window

    rca_cases = int(values["rcaeval_cases_per_system"])
    rca_logical_artifacts = 0
    rca_windows_by_system = []
    for duration, services in zip(
        base["rcaeval_case_duration_seconds"],
        base["rcaeval_service_counts"],
        strict=True,
    ):
        windows = math.ceil(int(duration) / window_seconds)
        logical_per_rca_window = 2 * int(services) + 2
        rca_windows_by_system.append(windows)
        rca_logical_artifacts += rca_cases * windows * logical_per_rca_window
    rca_gpu_hours = rca_logical_artifacts * gpu_hours_per_logical_artifact

    candidate_artifacts = (
        code_cache_miss_artifacts + ops_logical_artifacts + rca_logical_artifacts
    )
    proxy_gpu_hours = (
        candidate_artifacts
        * gpu_hours_per_logical_artifact
        * float(base["proxy_gpu_cost_ratio_to_9b"])
    )
    main_judge_calls = (
        candidate_artifacts * float(base["judge_ambiguous_fraction"])
        + int(values["judge_consistency_pairs"])
        * int(base["judge_consistency_repeats"])
    )
    main_judge_gpu_hours = (
        main_judge_calls
        * gpu_hours_per_logical_artifact
        * float(base["judge_gpu_cost_ratio_to_9b"])
    )

    code_multiplier = float(base["code_prompt_gpu_cost_multiplier"])
    ablation_artifacts = int(values["model_ablation_artifacts"])
    scale_components = {
        model: (
            ablation_artifacts
            * gpu_hours_per_logical_artifact
            * code_multiplier
            * float(ratio)
        )
        for model, ratio in base["size_ablation_gpu_cost_ratios_to_9b"].items()
    }
    model_change_artifacts = int(values["model_change_artifacts"])
    change_components = {
        model: (
            model_change_artifacts
            * gpu_hours_per_logical_artifact
            * code_multiplier
            * float(ratio)
        )
        for model, ratio in base["model_change_gpu_cost_ratios_to_9b"].items()
    }
    model_judge_calls = (
        (
            len(scale_components) * ablation_artifacts
            + len(change_components) * model_change_artifacts
        )
        * float(base["judge_ambiguous_fraction"])
    )
    model_judge_gpu_hours = (
        model_judge_calls
        * gpu_hours_per_logical_artifact
        * code_multiplier
        * float(base["judge_gpu_cost_ratio_to_9b"])
    )
    conversion_gpu_hours = (
        int(values["cost_conversion_artifacts"])
        * gpu_hours_per_logical_artifact
        * code_multiplier
        * float(base["cost_conversion_gpu_cost_ratio_to_9b"])
    )

    components = [
        {"name": "代码仓库 oracle 精确缓存 miss", "gpu_hours": code_gpu_hours, "parallel_gpu_devices": 8},
        {"name": "ops-lite oracle", "gpu_hours": ops_gpu_hours, "parallel_gpu_devices": 8},
        {"name": "RCAEval 四层 oracle", "gpu_hours": rca_gpu_hours, "parallel_gpu_devices": 8},
        {"name": "0.8B 代理估计器", "gpu_hours": proxy_gpu_hours, "parallel_gpu_devices": 8},
        {"name": "27B 主 judge", "gpu_hours": main_judge_gpu_hours, "parallel_gpu_devices": 4},
    ]
    for model, gpu_hours in scale_components.items():
        parallel = 4 if model == "Qwen3.5-27B" else 8
        components.append(
            {"name": f"规模消融 {model}", "gpu_hours": gpu_hours, "parallel_gpu_devices": parallel}
        )
    for model, gpu_hours in change_components.items():
        parallel = 4 if model in {"Qwen3.6-27B", "Qwen3.5-35B-A3B"} else 8
        components.append(
            {"name": f"模型变更 {model}", "gpu_hours": gpu_hours, "parallel_gpu_devices": parallel}
        )
    components.extend(
        [
            {"name": "模型变更/规模 judge", "gpu_hours": model_judge_gpu_hours, "parallel_gpu_devices": 4},
            {"name": "122B 成本换算", "gpu_hours": conversion_gpu_hours, "parallel_gpu_devices": 4},
        ]
    )

    base_gpu_hours = sum(component["gpu_hours"] for component in components)
    contingency_fraction = float(base["budget_contingency_fraction"])
    contingency_multiplier = 1.0 + contingency_fraction
    total_gpu_hours = base_gpu_hours * contingency_multiplier
    no_code_cache_base_gpu_hours = (
        base_gpu_hours - code_gpu_hours + code_gpu_hours_without_cache
    )
    no_code_cache_total_gpu_hours = no_code_cache_base_gpu_hours * contingency_multiplier
    base_saturated_wall_hours = sum(
        component["gpu_hours"] / component["parallel_gpu_devices"]
        for component in components
    )
    saturated_wall_hours = base_saturated_wall_hours * contingency_multiplier
    blackwell_only_gpu_hours = sum(
        component["gpu_hours"]
        for component in components
        if component["parallel_gpu_devices"] == 4
    )
    theoretical_resource_lower_bound_wall_hours = max(
        total_gpu_hours / 8,
        blackwell_only_gpu_hours * contingency_multiplier / 4,
    )
    effective_parallelism = (
        probe["full_oracle_window"]["generation_gpu_seconds"]
        / probe["full_oracle_window"]["sequential_stage_wall_seconds"]
    )
    base_conservative_wall_hours = sum(
        component["gpu_hours"]
        / (
            effective_parallelism
            if component["parallel_gpu_devices"] == 8
            else component["parallel_gpu_devices"]
        )
        for component in components
    )
    conservative_wall_hours = base_conservative_wall_hours * contingency_multiplier

    return {
        "name": name,
        "inputs": values,
        "measured_unit_cost": {
            "logical_artifacts_per_ops_window": logical_per_window,
            "physical_calls_per_ops_window": physical_per_window,
            "retry_factor": retry_factor,
            "gpu_hours_per_physical_call": gpu_hours_per_physical_call,
            "gpu_hours_per_logical_artifact_including_repair": gpu_hours_per_logical_artifact,
            "measured_effective_parallelism": effective_parallelism,
        },
        "counts": {
            "code_initial_artifacts_per_repository": code_initial_per_repo,
            "code_incremental_artifacts_per_commit": code_incremental_per_commit,
            "code_nominal_full_oracle_calls": code_nominal_full_oracle_calls,
            "code_exact_cache_hits": code_exact_cache_hits,
            "code_cache_miss_artifacts": code_cache_miss_artifacts,
            "code_gpu_hours_without_cache": code_gpu_hours_without_cache,
            "ops_windows": ops_windows,
            "ops_sensitivity_windows": sensitivity_windows,
            "ops_logical_artifacts": ops_logical_artifacts,
            "rcaeval_windows_per_case_by_system": rca_windows_by_system,
            "rcaeval_logical_artifacts": rca_logical_artifacts,
            "candidate_artifacts": candidate_artifacts,
            "main_judge_calls": main_judge_calls,
            "model_judge_calls": model_judge_calls,
        },
        "components": components,
        "base_gpu_hours": base_gpu_hours,
        "contingency_fraction": contingency_fraction,
        "contingency_gpu_hours": total_gpu_hours - base_gpu_hours,
        "total_gpu_hours": total_gpu_hours,
        "no_code_cache_base_gpu_hours": no_code_cache_base_gpu_hours,
        "no_code_cache_total_gpu_hours": no_code_cache_total_gpu_hours,
        "theoretical_resource_lower_bound_wall_hours": theoretical_resource_lower_bound_wall_hours,
        "saturated_capacity_aware_wall_hours": saturated_wall_hours,
        "conservative_shared_node_wall_hours": conservative_wall_hours,
        "under_gpu_hour_limit": total_gpu_hours <= float(base["gpu_hour_limit"]),
    }


def format_range(summary: dict[str, Any]) -> str:
    return (
        f"{summary['min']:,} / {summary['median']:,} / "
        f"{summary['p95']:,} / {summary['max']:,}"
    )


def main() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    dp_gate = load_json("determinism_dp8_results.json")
    probe = load_json("ops_lite_prompt_probe.json")
    base = config["phase0_5"]["budget"]

    assert dp_gate["aggregate"]["per_input_unanimity_rate"] == 1.0
    assert dp_gate["aggregate"]["instance_exact_match_rate"] == 1.0
    assert dp_gate["design"]["num_instances"] == 8
    assert dp_gate["design"]["total_physical_generations"] == 20_000
    assert all(layer["final_invalid_json_outputs"] == 0 for layer in probe["layers"])
    assert all(layer["hit_max_output_tokens"] == 0 for layer in probe["layers"])

    full_values = {
        "code_repositories": base["code_repositories"],
        "commits_per_repository": base["commits_per_repository"],
        "window_size_s": base["window_size_s"],
        "rcaeval_cases_per_system": base["rcaeval_cases_per_system"],
        "model_ablation_artifacts": base["model_ablation_artifacts"],
        "model_change_artifacts": base["model_change_artifacts"],
        "judge_consistency_pairs": base["judge_consistency_pairs"],
        "cost_conversion_artifacts": base["cost_conversion_artifacts"],
        "ops_window_sensitivity_cases": 0,
        "ops_window_sensitivity_window_size_s": base["window_size_s"],
    }
    scenarios = [scenario_budget("完整矩阵", full_values, base, probe)]
    for name, values in base["reduction_plans"].items():
        scenarios.append(scenario_budget(name, values, base, probe))

    output_data = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase0_5_gate": dp_gate["aggregate"],
        "prompt_probe_file": str(WORK / "ops_lite_prompt_probe.json"),
        "scenarios": scenarios,
    }
    (WORK / "phase0_5_budget.json").write_text(
        json.dumps(output_data, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    layer_rows = []
    token_total_rows = []
    prompt_manifest_rows = []
    exact_prompt_sections = []
    for layer in probe["layers"]:
        retry_input_tokens = layer["retry"]["input_tokens"]["total"] if layer["retry"] else 0
        retry_output_tokens = layer["retry"]["output_tokens"]["total"] if layer["retry"] else 0
        layer_rows.append(
            "| {layer} | {logical} | {calls} | {input_tokens} | {output_tokens} | "
            "{retry} | {wall:.1f} | {gpu:.4f} |".format(
                layer=layer["layer"],
                logical=layer["logical_artifact_count"],
                calls=layer["call_count"],
                input_tokens=format_range(layer["input_tokens"]),
                output_tokens=format_range(layer["output_tokens"]),
                retry=layer["retry_call_count"],
                wall=layer["stage_wall_seconds"],
                gpu=layer["stage_gpu_seconds"] / 3600,
            )
        )
        token_total_rows.append(
            f"| {layer['layer']} | {layer['input_tokens']['total']:,} | "
            f"{retry_input_tokens:,} | "
            f"{layer['input_tokens']['total'] + retry_input_tokens:,} | "
            f"{layer['output_tokens']['total']:,} | {retry_output_tokens:,} | "
            f"{layer['output_tokens']['total'] + retry_output_tokens:,} |"
        )
        exemplar = layer["calls"][0]
        response = exemplar["initial_response"]
        prompt_manifest_rows.append(
            f"| {layer['layer']} | `{exemplar['request']['request_id']}` | "
            f"`{response['rendered_prompt_sha256']}` | {response['input_tokens']:,} | "
            f"{response['output_tokens']:,} |"
        )
        exact_prompt_sections.append(
            "### "
            + layer["layer"]
            + " exact instantiated messages\n\n"
            + f"Request ID: `{exemplar['request']['request_id']}`  \n"
            + f"Rendered prompt SHA-256: `{response['rendered_prompt_sha256']}`  \n"
            + f"Measured input/output: {response['input_tokens']:,}/{response['output_tokens']:,} tokens\n\n"
            + "```json\n"
            + json.dumps(exemplar["request"]["messages"], ensure_ascii=False, indent=2)
            + "\n```"
        )
    total_initial_input_tokens = sum(layer["input_tokens"]["total"] for layer in probe["layers"])
    total_retry_input_tokens = sum(
        layer["retry"]["input_tokens"]["total"] if layer["retry"] else 0
        for layer in probe["layers"]
    )
    total_initial_output_tokens = sum(layer["output_tokens"]["total"] for layer in probe["layers"])
    total_retry_output_tokens = sum(
        layer["retry"]["output_tokens"]["total"] if layer["retry"] else 0
        for layer in probe["layers"]
    )
    token_total_rows.append(
        f"| **总计** | **{total_initial_input_tokens:,}** | "
        f"**{total_retry_input_tokens:,}** | "
        f"**{total_initial_input_tokens + total_retry_input_tokens:,}** | "
        f"**{total_initial_output_tokens:,}** | "
        f"**{total_retry_output_tokens:,}** | "
        f"**{total_initial_output_tokens + total_retry_output_tokens:,}** |"
    )
    scenario_rows = []
    for scenario in scenarios:
        scenario_rows.append(
            f"| {scenario['name']} | {scenario['base_gpu_hours']:.1f} | "
            f"{scenario['total_gpu_hours']:.1f} | "
            f"≥{scenario['theoretical_resource_lower_bound_wall_hours']:.1f} h | "
            f"{scenario['saturated_capacity_aware_wall_hours']:.1f} h | "
            f"{scenario['conservative_shared_node_wall_hours']:.1f} h | "
            f"{'通过' if scenario['under_gpu_hour_limit'] else '超过'} |"
        )
    full = scenarios[0]
    recommended = scenarios[1]
    hard = scenarios[2]
    full_component_rows = "\n".join(
        f"| {item['name']} | {item['gpu_hours']:.1f} | {item['parallel_gpu_devices']} |"
        for item in full["components"]
    )

    report = f"""# SVM Phase 0.5：8 卡确定性与实验预算

## 结论

**8 卡固定路由确定性门禁通过，但原始完整矩阵不可直接执行。** Qwen3.5-9B 在 8 个独立实例上对 200 个输入各执行 100 次，同一输入通过 `SHA-256(request_id) mod eligible_instances` 固定路由：200/200 输入逐输入全一致，20,000/20,000 输出文本与 token IDs 精确匹配。完整矩阵基础外推为 {full['base_gpu_hours']:.1f} GPU·小时；加入 20% 未实测项预留后为 **{full['total_gpu_hours']:.1f} GPU·小时**，超过 400 GPU·小时阈值。允许 Ada 上的9B任务与 Blackwell 上的大模型任务完美重叠时，资源理论下界为 {full['theoretical_resource_lower_bound_wall_hours']:.1f} 小时；模型组不重叠的容量感知计划值为 {full['saturated_capacity_aware_wall_hours']:.1f} 小时；按本次共享节点与 DAG 屏障测得的保守值为 {full['conservative_shared_node_wall_hours']:.1f} 小时。

建议采用下述“推荐缩减矩阵”：保留全部基线、全部模型变更轴和全部五个规模点，但减少样本量并把主窗口从 60 s 扩为 120 s。基础预算为 {recommended['base_gpu_hours']:.1f} GPU·小时，含 20% 预留为 **{recommended['total_gpu_hours']:.1f} GPU·小时**，低于阈值；理论墙钟不少于 {recommended['theoretical_resource_lower_bound_wall_hours']:.1f} 小时，非重叠计划值 {recommended['saturated_capacity_aware_wall_hours']:.1f} 小时，共享节点保守值 {recommended['conservative_shared_node_wall_hours']:.1f} 小时。Phase 0.5 到此停止，未进入 Phase 1，也未联网获取代码仓库。

## 1. 已采纳的 workload 与模型决策

- 主力昂贵算子固定为 Qwen3.5-9B；`config.yaml` 未提升到 27B。
- 主 workload 为代码仓库；ops-lite 为 kill switch 与 case study；RCAEval 三套只承担可扩展性和跨系统泛化。
- RCAEval 明确使用四层流水线：L2=`unavailable`，不生成、不推断、不引入外部静态拓扑。L3 仅依赖 L1 与该服务 metric，L4/L5 保持全局聚合。
- Qwen3.5-27B 仅用于 judge/规模消融子集；按决定，BF16 27B 预算只使用 4 张 Blackwell、TP=2、两个实例。大模型部分没有在 Phase 0.5 实跑，其倍率属于显式外推假设。

## 2. 8 卡数据并行确定性门禁

### 实现

- 8 个独立进程，每张 GPU 一个 Qwen3.5-9B 实例；不使用 tensor parallel。
- 路由为稳定 SHA-256，而不是会受 Python hash seed 影响的内置 `hash()`。路由清单与 assignment SHA-256 保存在 `work/determinism_dp8_routing.json`。
- 每实例固定 8 个 CPU threads、1 个 interop thread。第一次未限线程的预跑导致 8×约32线程超卖 96 个物理核，首轮达 58–71 s；该预跑已终止，不计入门禁。
- 正式配置继续使用纯 PyTorch GDN、eager attention、BF16、deterministic algorithms、TF32 off、thinking off、固定 seed/max tokens，缓存旁路。

### 结果与边界

| 指标 | 结果 |
|---|---:|
| 固定路由逐输入一致 | 200/200（100%） |
| 实例精确匹配 | 20,000/20,000（100%） |
| 正式墙钟 | {dp_gate['timing']['wall_seconds']:.1f} s |
| worker 有效 load+generation | {dp_gate['timing']['worker_load_plus_generation_gpu_hours']:.4f} GPU·h |
| 8 卡整段占用 | {dp_gate['timing']['eight_device_allocated_gpu_hours']:.4f} GPU·h |

跨配置检查只有 {dp_gate['cross_config_reference_comparison']['exact_match_inputs']}/200（{100 * dp_gate['cross_config_reference_comparison']['exact_match_rate']:.1f}%）与 Phase 0 单卡、batch=200 的 reference 相同。差异来自 batch composition/GPU 架构下的浮点边界，不违反“同一输入固定路由到同一实例”的门禁，但它确立了一个生产不变量：**请求不能因负载均衡、重试或扩缩容在实例间漂移；模型/后端/batch/routing 版本变更必须使旧缓存失效。**

另一个真实限制是长上下文：L4 的 10,043-token pilot 在 45 GiB Ada 上 OOM，而在 Blackwell 上成功。因此最终容量感知路由为：≤8K 可在 8 卡固定哈希；>8K 只在 GPU 4–7 Blackwell 固定哈希。仍是一请求一固定实例，不在失败时临时迁移。

## 3. ops-lite 五层真实 prompt 与实测

### 样本与数据边界

代表案例为 `{probe['source']['case_id']}`：49 个观测服务；选择的异常窗口为 {probe['source']['window']['start']} 至 {probe['source']['window']['end']}（60 s）。窗口含 {probe['source']['source_rows']['logs_window']:,} 条 log、{probe['source']['source_rows']['metrics_window']:,} 条 metric、{probe['source']['source_rows']['traces_window']:,} 条 trace。故障注入真值未进入任何 prompt。

### Prompt 契约

所有层共同 system prompt：

```text
You are a deterministic component in the SVM AIOps workflow. Use only the supplied evidence, preserve unavailable modalities as unavailable, and return exactly one valid compact JSON object without Markdown or prose.
```

- **L1**：逐服务总结直接观测到的 log/metric/trace；禁止推断拓扑或根因。输出 `service, window, health, signals, data_quality, confidence`；signals 最多 5 条、按诊断价值排序、evidence ≤80 字符。
- **L2**：只从 supplied trace-derived edges 总结 `nodes, edges, global_patterns, data_quality`；每条输出边必须有输入 trace edge 支撑，禁止领域知识补边。
- **L3**：输入该服务 L1、全局 L2、直接 metric 与局部 trace edges；输出 `anomalous, severity, anomaly_types, evidence, affected_neighbors, confidence`，禁止全局根因排序。
- **L4**：输入所有 L3 与 L2，排序 `hypotheses`，要求 supporting evidence/counterevidence/confidence；明确禁止读取或猜测 injection label。
- **L5**：仅从 L4 生成 `actions` 与 `operator_warnings`，优先可逆诊断，逐项包含 target/action/rationale/validation/rollback。

每个实际实例化 prompt、序列化证据、输出文本、token IDs 和路由 GPU 均保存在 `work/ops_lite_prompt_probe.json`，不是用模板 token 数代替实测。

下表给出每层一个实际实例的稳定标识；五个**完整、未省略、包含真实序列化证据**的 messages 原文列于附录 A，不以占位符替代。

| 层 | request_id | rendered prompt SHA-256 | 输入 tokens | 输出 tokens |
|---|---|---|---:|---:|
{chr(10).join(prompt_manifest_rows)}

### Token 与运行时间

表中 token 为 `min / median / p95 / max`；调用数包含 JSON syntax-repair。

| 层 | 逻辑产物 | 物理调用 | 输入 tokens | 初次输出 tokens | repair | 墙钟 s | GPU·h |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(layer_rows)}

| 层 | 初次输入总 tokens | repair 输入 | 物理输入合计 | 初次输出总 tokens | repair 输出 | 物理输出合计 |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(token_total_rows)}

单窗合计：101 个逻辑产物；L1 初次有 4 个无效 JSON，经 4 次专用 syntax-repair 全部修复，因此为 **105 次物理调用**。最终 101/101 JSON 有效、零输出触顶。生成消耗 **{probe['full_oracle_window']['generation_gpu_hours']:.4f} GPU·小时**；五层 DAG 稳态墙钟 {probe['full_oracle_window']['sequential_stage_wall_seconds']:.1f} s；含 8 次模型加载的端到端墙钟 {probe['full_oracle_window']['end_to_end_wall_seconds_including_eight_model_loads']:.1f} s。模型加载是 worker 生命周期一次性成本，未按每窗重复外推。

## 4. 单次全量 oracle 的解释

对该 49-service、60 s ops-lite 窗口：

`calls = 49(L1) + 1(L2) + 49(L3) + 1(L4) + 1(L5) + 4(repair) = 105`。

平均每物理调用 {probe['full_oracle_window']['generation_gpu_seconds'] / probe['full_oracle_window']['call_count']:.3f} GPU·s；平均每逻辑产物（含实测 repair 摊销）{probe['full_oracle_window']['generation_gpu_seconds'] / 101:.3f} GPU·s。层间差异很大，尤其 L4 为约 10K→774 tokens，不能用短 L1 的延迟替代。

## 5. 完整实验矩阵预算

### 外推口径

- 代码仓库尚未在本阶段联网取得，因此每库 200 个源文件、20 个模块，每 commit 改 3 文件并影响 2 模块是**估算假设**。每个 revision 的从头全量 oracle 逻辑上有 `200+20+architecture+issue=222` 次调用；完整矩阵共 {full['counts']['code_nominal_full_oracle_calls']:,} 次逻辑调用。预算执行时只允许由 `(model_id, model_revision, tokenizer_revision, exact serialized prompt, decoding params, backend/routing version)` 完全相同触发的确定性磁盘缓存，因此预计 {full['counts']['code_exact_cache_hits']:,} 次精确命中、{full['counts']['code_cache_miss_artifacts']:,} 次实际 GPU cache miss。这里没有用语义相似缓存，也没有把“7次 miss”伪装为全量调用数。代码 prompt 的 miss 单价以 ops-lite 单价×1.5 外推。该命中率成立还要求 commit SHA/时间戳等易变 provenance 留在 artifact metadata、不要进入对未变文件/模块的 prompt；否则 prompt hash 会改变。当前 Phase 0 缓存键只实现了 `(model_id,prompt_hash,gen_params_hash)`，正式运行前必须把 revision/tokenizer/backend/routing 指纹并入 model/params 维度。
- **关闭代码精确缓存的反事实**：仅代码 oracle 即为 {full['counts']['code_gpu_hours_without_cache']:.1f} GPU·小时；整个完整矩阵基础成本 {full['no_code_cache_base_gpu_hours']:.1f} GPU·小时，含20%预留为 {full['no_code_cache_total_gpu_hours']:.1f} GPU·小时。因此推荐预算是“确定性门禁持续成立且精确缓存工程正确”的条件预算，不是无条件上界。
- ops-lite 完整矩阵：16 个完整案例，normal/abnormal 两段各约300 s，60 s 窗，共160窗，直接使用本次单窗实测，不按平均调用价重算。
- RCAEval：每系统20案例，60 s 窗；服务实体口径13/19/65；四层每窗调用 `2S+2`，无 L2。
- 所有 B0–B9、调度器、阈值扫描、图表和多数敏感性实验复用已落盘 oracle，不重复收费。论文中的 B0 调用节省分母仍使用全量逻辑调用，不能用 cache miss 数替换。代理估计器按所有发生输入/依赖变化的候选产物一次；judge 假设仅10%无法由结构化层判定，并另计200对×20次 judge 自洽测试。
- 规模消融与模型变更各10,000产物；共享并复用 Qwen3.5-9B/27B baseline cache。模型倍率按参数/活跃参数与部署容量保守假设，**尚非实测**：0.8B/2B/4B/27B 为0.089/0.222/0.444/3×，27B-FP8 1.5×，GPTQ 0.75×，35B-A3B 0.6×，27B judge 4.5×，122B成本换算4×。
- 总预算统一加入20%预留，覆盖代码 prompt 单价、120/300 s窗口输入长度、共享节点干扰和大模型倍率尚未实测的误差。ops-lite prompt 使用有界 top-k 证据，窗口变长不应按时长线性放大 token，但该假设仍须在正式运行前抽样复测。

| 组成 | GPU·h | 可同时占用 GPU 数 |
|---|---:|---:|
{full_component_rows}

| 矩阵 | 基础 GPU·h | 含20%预留 GPU·h | 资源理论下界 | 非重叠计划墙钟 | 共享节点保守墙钟 | 400 GPU·h |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(scenario_rows)}

墙钟不能简单写成 `GPU·h/8`：27B BF16 与 judge 只在4张 Blackwell上按TP=2运行，122B成本换算也只按4张 Blackwell；小模型/9B部分才可使用8卡。“资源理论下界”是 `max(总GPU·h/8, Blackwell-only GPU·h/4)`，允许两类任务完美重叠；“非重叠计划”把各模型组依次跑完；“共享节点保守值”把本次五层探针的有效并发 {full['measured_unit_cost']['measured_effective_parallelism']:.3f} 张卡用于所有8卡部分。实际墙钟受跨窗口填充、外部负载及27B/122B未实测吞吐共同影响，不能把理论下界当作交付时间承诺。

## 6. 具体缩减方案及论文影响

### 推荐方案：{recommended['total_gpu_hours']:.1f} GPU·小时（含20%预留）

1. 代码仓库由12×400 commits降到**10×300**：仍满足原定10–15仓库、每库300–500 commits的下界。影响是跨仓库异质性和长期演化覆盖下降，但主 workload 结论仍可成立；选择时必须按语言/规模/依赖深度分层。
2. 主窗口由60 s增到**120 s**：ops-lite与RCAEval窗口数下降。影响是短暂异常与 semantic delta 的时间定位变粗，可能低估更新频率；因此保留4个ops-lite案例的60 s敏感性复跑（已计入预算），用来量化方向和效应大小是否改变。
3. RCAEval每系统由20降到**10案例**：它们已降为扩展性/泛化辅助证据。影响是每系统置信区间变宽，不再支持细粒度 fault-type 分层显著性；主 kill switch 不依赖它们。
4. 规模消融和模型变更子集由10,000降到**2,000产物**，但不删除任何模型点/变更轴。最坏比例0.5时二项标准误约1.12%（95%约±2.2%）；对1%事件率标准误约0.22%。影响是极稀有变化和细分层交互的统计功效下降，但总体趋势与方向仍可检验。
5. Judge自洽样本由200对降到**50对**，仍保持每对20 repeats；成本换算从10,000降到2,000产物。影响主要落在 judge 方差估计和成本外推置信度，不改变主调用节省/陈旧率结果。

### 硬上限方案：{hard['total_gpu_hours']:.1f} GPU·小时（含20%预留，不推荐作主论文矩阵）

6仓库×200 commits、300 s窗口、RCAEval每系统5案例、模型子集500、judge自洽25对。它能在预算紧急时保留端到端可运行性，但仓库数低于原要求，300 s窗口会显著平滑短时语义变化，500样本难以可靠估计罕见模型变更；因此只适合作为工程预跑或失败恢复方案，不能替代推荐矩阵的主结论。

## 7. 问题与风险清单

- 8实例未限CPU线程时发生严重CPU超卖；最终固定8 threads/实例。
- 第一次五层探针误用系统Python，spawn worker缺Transformers；该轮在模型加载前失败。
- L4实际输入约10K tokens，原8K上限错误；提升到16K后又在Ada OOM，最终引入Blackwell-only长上下文固定路由。
- 初始L1自由枚举导致输出截断；收紧signals/evidence边界后零截断。
- 即使有JSON schema文字约束，L1仍有4/49语法错误；一次计费syntax-repair将最终失败降到0/101。后续每层都必须保留parser gate，不能假设贪心解码等于合法JSON。
- ops-lite目录只有16个完整案例，低于原 kill-switch 设计的20案例下限。本预算诚实使用全部16例，不把损坏案例补数；进入 Phase 2 前须获得/修复至少4个有效案例，或书面下调该门禁并说明统计功效损失。
- 代码 workload 尚未下载/画像；代码调用数和1.5×token成本是本报告最大不确定项。进入下一阶段后应先用3个已选仓库的真实历史做小样本重估，若单价偏差>20%，重算矩阵后再批量运行。
- 精确缓存命中率尚未由真实代码历史实测；若 prompt 意外包含 commit 标识或非 canonical 序列化，预算会向“无缓存反事实”恶化。进入正式代码 oracle 前必须用连续 commits 做 prompt-hash 命中审计，并把 cache miss 率作为预算门禁。
- 大模型倍率与TP吞吐未实测，且TP会重新引入确定性风险；任何27B/122B实验开始前必须单独做小规模确定性与吞吐门禁。

## 8. 产物与停止点

- `results/phase0_5_budget.md`（本报告）
- `work/phase0_5_budget.json`（全部公式中间量）
- `work/determinism_dp8_results.json`、`work/determinism_dp8_routing.json`
- `work/ops_lite_prompt_source.json`、`work/ops_lite_prompt_probe.json`
- `src/svm/inference.py`、`src/svm/local_dp.py`、`src/svm/ops_prompts.py`
- `scripts/run_dp_determinism_probe.py`、`scripts/run_ops_lite_prompt_probe.py`

**停止点：Phase 0.5 完成后停止。未进入 Phase 1，未联网，未下载代码仓库。**

## 附录 A：五层完整实例化 prompt（各一例）

以下是 `work/ops_lite_prompt_probe.json` 中实际送入 tokenizer 的 messages；rendered prompt 的精确字节可用上列 SHA-256 复核。L3–L5 已包含上游真实模型输出，故长度明显高于静态模板。

{chr(10).join(exact_prompt_sections)}
"""
    (RESULTS / "phase0_5_budget.md").write_text(report, encoding="utf-8")
    print(RESULTS / "phase0_5_budget.md")


if __name__ == "__main__":
    main()
