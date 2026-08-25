#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from statistics import median

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "work"
RESULTS = PROJECT_ROOT / "results"


def read_json(name: str) -> dict:
    return json.loads((WORK / name).read_text(encoding="utf-8"))


def gib(value: int | float) -> str:
    return f"{value / 1024**3:.2f} GiB"


def mib_to_gib(value: int | float) -> str:
    return f"{value / 1024:.1f} GiB"


def pct(value: float) -> str:
    return f"{100 * value:.3f}%"


def attempt_row(file: str, label: str, change: str) -> str:
    data = read_json(file)
    design = data["design"]
    agg = data["aggregate"]
    return (
        f"| {label} | {design['num_inputs']}×{design['repeats']} | "
        f"{design['request_batch_size']} | {pct(agg['per_input_unanimity_rate'])} "
        f"({agg['unanimous_input_count']}/{agg['input_count']}) | "
        f"{pct(agg['instance_exact_match_rate'])} "
        f"({agg['reference_matching_output_instances']}/{agg['total_output_instances']}) | "
        f"{change} |"
    )


def main() -> None:
    env = read_json("environment_profile.json")
    profile = read_json("data_profile.json")
    final = read_json("determinism_results.json")
    cache_check = read_json("cache_selfcheck.json")
    agg = final["aggregate"]
    design = final["design"]

    assert final["mode"] == "full"
    assert design["num_inputs"] == 200 and design["repeats"] == 100
    assert design["total_physical_generations"] == 20_000
    assert agg["unanimous_input_count"] == 200
    assert agg["reference_matching_output_instances"] == 20_000
    assert agg["per_input_unanimity_rate"] == 1.0
    assert agg["instance_exact_match_rate"] == 1.0
    assert cache_check["passed"] is True

    valid_json = 0
    unique_reference_texts: set[str] = set()
    token_lengths: list[int] = []
    for item in final["inputs"]:
        parsed = json.loads(item["reference_text"])
        assert set(parsed) == {
            "service",
            "status",
            "dominant_signal",
            "evidence_count",
        }
        assert parsed["status"] in {"healthy", "degraded", "fault"}
        valid_json += 1
        unique_reference_texts.add(item["reference_text"])
        token_lengths.append(len(item["reference_token_ids"]))
    max_tokens = final["backend"]["generation_args"]["max_new_tokens"]
    max_token_hits = sum(length >= max_tokens for length in token_lengths)

    gpu_groups: dict[tuple[str, int, str], int] = {}
    for device in env["gpu"]["devices"]:
        key = (device["name"], device["memory_total_mib"], device["compute_capability"])
        gpu_groups[key] = gpu_groups.get(key, 0) + 1
    gpu_lines = "\n".join(
        f"  - {count}× {name}，每卡 {mib_to_gib(memory)}，compute capability {cc}"
        for (name, memory, cc), count in gpu_groups.items()
    )

    datasets = profile["datasets"]
    dataset_rows = []
    for name in ("online_boutique", "sock_shop_2", "train_ticket"):
        data = datasets[name]
        time = data["time"]
        dataset_rows.append(
            f"| {name} | metric（wide CSV，1 s） | {data['case_count']} "
            f"（25 场景×5） | {time['coverage_duration_s']['min']:.0f}–"
            f"{time['coverage_duration_s']['max']:.0f} s；中位 "
            f"{time['coverage_duration_s']['median']:.0f} s | "
            f"{data['resource_component_count']} / {data['observed_component_count']} | "
            f"不可得 | {gib(data['inventory']['total_size_bytes'])} |"
        )
    ops = datasets["ops_lite_sample"]
    dataset_rows.append(
        f"| ops_lite_sample | log（异常段）、metric、trace（Parquet） | "
        f"{ops['case_count']} 目录，{ops['complete_case_count']} 完整 | "
        f"约 198–300 s（按模态）；注入 299–300 s | {ops['observed_service_count']} 个原始 "
        f"`service_name` | trace 父子边 + causal_graph.json | "
        f"{gib(ops['inventory']['total_size_bytes'])} |"
    )

    attempts = [
        attempt_row(
            "determinism_invalid_thinking_results.json",
            "vLLM 默认 thinking（无效预跑）",
            "表面 100%，但 32-token 截断为相同思考前缀；不计入门禁",
        ),
        attempt_row(
            "determinism_async_on_results.json",
            "vLLM eager、async on",
            "关闭 thinking、64 tokens 后暴露真实字段/语义翻转",
        ),
        attempt_row(
            "determinism_diagnostic_async_off_results.json",
            "vLLM eager、async off",
            "关闭异步调度仍有 5 个输入波动",
        ),
        attempt_row(
            "determinism_diagnostic_async_off_b50_results.json",
            "vLLM 固定 microbatch=50",
            "缩小批次未解决，逐输入一致率反而下降",
        ),
        attempt_row(
            "determinism_diagnostic_batch_invariant_fa_results.json",
            "vLLM batch-invariant + FlashAttention",
            "Qwen3.5 GDN 仍走 Triton/FLA，batch-invariant 未覆盖该路径",
        ),
        attempt_row(
            "determinism_diagnostic_no_packed_decode_results.json",
            "vLLM 再关 packed recurrent decode",
            "改善但仍有 3 个输入波动",
        ),
        attempt_row(
            "determinism_transformers_diagnostic_isolated_vllm_failures_results.json",
            "Transformers 隔离复测",
            "纯 PyTorch GDN + deterministic algorithms；复测 061/071/181",
        ),
        attempt_row(
            "determinism_transformers_diagnostic_all_inputs_capacity_results.json",
            "Transformers 完整批容量诊断",
            "完整 200 请求固定批次通过",
        ),
        attempt_row(
            "determinism_results.json",
            "Transformers 正式门禁",
            "最终配置；20,000 次均为物理推理，响应缓存旁路",
        ),
    ]

    timing = final["timing"]
    pass_times = timing["generation_pass_seconds"]
    backend = final["backend"]
    memory = env["memory"]
    disk = env["workspace_disk"]
    versions = env["inference_backend"]["package_versions"]
    model9 = env["model_storage"]["expensive_operator"]
    model27 = env["model_storage"]["recommendation_candidate"]

    report = f"""# SVM Phase 0 报告：环境探测、数据剖析与确定性门禁

## 结论与阶段门禁

**Phase 0 通过，且仅完成了 Phase 0。** 最终以 Qwen3.5-9B、固定 200 请求批、BF16、贪心解码、关闭 thinking，在同一模型实例内对 200 个代表性日志输入各执行 100 次真实推理：逐输入全一致 **200/200（100%）**，实例精确匹配 **20,000/20,000（100%）**。比较同时覆盖输出文本与 token IDs；缓存为保证实验有效性被刻意旁路。

这项门禁不是 vLLM 快速路径的结果。vLLM 0.19.1 在本机 Blackwell 上的 Qwen3.5 GDN Triton/FLA 路径出现可复现的低频语义/字段翻转；最终切换到 Transformers 5.5.4 的纯 PyTorch GDN 回退，并启用 PyTorch deterministic algorithms、eager attention、禁用 TF32、固定 CUBLAS workspace，才达到严格 100%。**未进入 Phase 1**。

## 0.1 环境

- 主机：{env['platform']['hostname']}；Linux {env['platform']['release']}；x86_64。
- CPU：{env['cpu']['model']}，{env['cpu']['physical_cores']} 物理核 / {env['cpu']['logical_cores']} 逻辑核。
- 内存：总计 {gib(memory['total_bytes'])}，探测时可用 {gib(memory['available_bytes'])}；swap {gib(memory['swap_total_bytes'])}，已用 {gib(memory['swap_used_bytes'])}。
- GPU（共 {env['gpu']['count']} 张，驱动 {env['gpu']['devices'][0]['driver_version']}，`nvidia-smi` 报告 CUDA {env['gpu']['driver_reported_cuda_version']}）：
{gpu_lines}
- PyTorch 运行时：{env['inference_backend']['torch_runtime']['torch_version']}，CUDA {env['inference_backend']['torch_runtime']['torch_cuda_version']}，cuDNN {env['inference_backend']['torch_runtime']['cudnn_version']}；编译架构包含 `sm_120`，可直接支持本机 Blackwell。
- 推理栈：vLLM {versions['vllm']}、Transformers {versions['transformers']}、Torch {versions['torch']}。环境的 distribution 元数据未发现独立 `flash-attn`/`xformers` 包；vLLM 自身仍调用了集成的 FlashAttention 与 FLA/Triton 实现。
- CUDA toolkit：运行时可用，但 `nvcc` 不在 PATH，不能在当前环境直接编译自定义 CUDA 扩展。
- 工作盘：总计 {gib(disk['total_bytes'])}，探测时可用 {gib(disk['free_bytes'])}。
- 模型存储：Qwen3.5-9B {gib(model9['size_bytes'])}；Qwen3.5-27B {gib(model27['size_bytes'])}（目录字节数，非运行时峰值）。

### 主力模型建议（未改配置）

建议论文主力昂贵算子提升到 **Qwen3.5-27B**。理由是 GPU 4–7 每张约 95.6 GiB，27B BF16 权重目录约 {gib(model27['size_bytes'])}，单张 Blackwell 在中等 context/KV 预算下具备装载空间；使用两张同型号 Blackwell 做 TP=2 可获得更安全的 KV/吞吐余量。27B 无法以 BF16 合理装入单张约 45.0 GiB Ada。该建议只依据容量，切换前仍须重新跑本报告的 200×100 确定性门禁，尤其要验证 TP collective 与 GDN 后端；当前 `config.yaml` 的昂贵算子仍保持 Qwen3.5-9B，等待确认。

## 0.2 数据剖析

| 数据集 | 实际模态 / 频率 | 故障案例 | 覆盖时长 | 服务/实体计数口径 | 调用拓扑 | 总量 |
|---|---|---:|---|---|---|---:|
{chr(10).join(dataset_rows)}

### RCAEval 三套 CSV

- `online_boutique`、`sock_shop_2`、`train_ticket` **都只有指标，没有原始 log，也没有 span-level trace**。所谓 Istio request/latency 列是聚合指标，不能还原 caller→callee 边；因此调用拓扑不可得，不能把列名猜成 trace。
- 每套均为 25 个 `<service>_<fault_type>` 场景（5 个目标服务 × cpu/delay/disk/loss/mem）×5 次重复，共 125 个案例。`inject_time.txt` 给出 Unix epoch 注入时刻，目录名给出目标服务与故障类型。
- 三套主 CSV 都是以 Unix epoch 秒为首列的 wide metric table，主导采样间隔均为 1 s。`sock_shop_2` 与 `train_ticket` 另有 `simple_data.csv`，它是派生指标表，不是新模态。
- schema drift 明显：online-boutique 有 {datasets['online_boutique']['schema_family_count']} 个精确 schema family（51–60 列），sock-shop-2 有 {datasets['sock_shop_2']['schema_family_count']} 个（421–439 列），train-ticket 有 {datasets['train_ticket']['schema_family_count']} 个（1180–1446 列）。后续必须做按列名对齐，不能假设所有案例同 schema。
- “服务数”没有权威 registry，报告采用两种诚实口径：资源指标前缀 / 所有观测实体。online-boutique 为 13/19，sock-shop-2 为 19/19，train-ticket 为 65/65；其中会混入 DB、sidecar、frontend-check、`main` 等，不能都当成业务服务。
- 时长异常但文件可读：online-boutique 多数 720 s 或 4200 s，另有 4192/2564/4186 s；sock-shop-2 有 646 s、606 s 两个短案例；train-ticket 有一个 847 s 案例。完整逐案例记录见 `work/data_profile.json`。

### ops-lite-sample

- 支持异常段 logs、normal/abnormal metrics、normal/abnormal traces，以及 `causal_graph.json`；trace 可通过 `trace_id/span_id/parent_span_id` 建边。因此它是当前唯一能原生支撑 L1 log 与 L2 topology 的 workload。
- Logs 为事件驱动 Parquet，无固定采样频率，**只有 `abnormal_logs.parquet`，没有 normal logs**。Trace 也是事件驱动 spans。Metrics 为 long table，以同一 `(service_name, metric)` 序列统计时，主导 cadence 约 5 s/10 s 且有毫秒级 jitter。
- 17 个 case 目录中只有 16 个完整。坏目录 `batch-01KQJ6TFFXAREAMTFS4YW9C8Y3` 缺 `injection.json`、`label.txt`、`causal_graph.json`、`normal_metrics.parquet`、`normal_traces.parquet`，且 `abnormal_traces.parquet` 为 0 bytes；异常 logs 与异常 metrics 仍可读。画像保留了全部 6 条 read error。
- 16 个完整案例的 `injection.json` 均标为 hybrid，提供 service/pod/container/function 与 start/end；注入时长 299–300 s。显式 causal graph 为 6–60 个节点、5–69 条边（中位 16.5/16）。
- 观测到 78 个原始 `service_name`，跨多个底层系统并含别名；没有权威 registry，不能把它解释为单个微服务系统恰有 78 个业务服务。

### 对 Phase 1 设计的直接影响（仅建议，未实施）

默认五层流水线不能直接原样应用到三套 RCAEval CSV：其 L1 只能基于 metric，L2 缺少 trace/topology；ops-lite 可跑完整模态，但没有 normal logs 且只有 16 个完整案例。建议下一阶段在得到确认后，先用 ops-lite 完成全五层原型，同时明确 abnormal-only log 语义；对三套 metric-only 数据是否改写 L1、以及 L2 是省略、用外部静态拓扑还是设为 unknown，需要用户确认，不能自行猜测。

## 0.3 确定性自检

### 正式配置与结果

- 输入：固定 seed {config_seed()} 构造的 200 个代表性微服务日志窗口，每个含 8 条混合 INFO/WARN/ERROR 事件；输入及渲染 prompt 的 SHA-256 记录在 `work/determinism_inputs.json`。
- 模型：Qwen3.5-9B；thinking=false；temperature=0、top_p=1（贪心语义）、固定 max_new_tokens={max_tokens}、固定 200 请求批；BF16；GPU 5。
- 后端：Transformers {backend['version']} + Torch {backend['torch_version']}；eager attention；纯 PyTorch GDN/causal-conv/RMSNorm；`torch.use_deterministic_algorithms(True)`；TF32 off；`CUBLAS_WORKSPACE_CONFIG={backend['cublas_workspace_config']}`。
- 结果：200/200 输入均 100/100 文本与 token IDs 完全一致；20,000/20,000 实例匹配。200 个 reference 输出中 {valid_json}/200 可解析为目标 JSON，含 {len(unique_reference_texts)} 个不同文本；token 长度 {min(token_lengths)}–{max(token_lengths)}（中位 {median(token_lengths):.1f}），命中 max token 上限的输出 {max_token_hits} 个。
- 性能：加载 {timing['model_load_seconds']:.2f} s；100 轮生成总计 {timing['generation_total_seconds']:.2f} s；单轮中位 {median(pass_times):.3f} s。严格回退后端明显慢于 vLLM，但 Phase 0 的门禁优先级是消除测量噪声。

> 注：`top_p=1` 写在实验配置中；Transformers 在 `do_sample=false` 时不会调用采样器，因此后端调用只记录 `do_sample=false`，语义等价于确定性贪心解码。

### 排查轨迹（全部保留）

| 尝试 | 规模 | 请求批 | 逐输入全一致 | 实例精确匹配 | 结论/调整 |
|---|---:|---:|---:|---:|---|
{chr(10).join(attempts)}

vLLM 的失配不是纯字符串格式噪声：曾观察到 `status=fault/degraded`、dominant_signal 和 evidence_count 翻转。batch-invariant 首次启动还因自动 attention backend 未在校验时解析而失败；显式设为 FlashAttention 后能启动，但 Qwen3.5 的 GDN 仍落到 Triton/FLA。在该 vLLM 版本中，FlashInfer GDN 路径只对 compute capability 9.0 开放，本机 Blackwell 12.0 不满足精确判断，故无法借它绕过。运行日志还出现 FLA 的 `seq_len (16) < num_heads (32)` 潜在 layout mismatch 警告、Qwen image processor 弃用警告、c10d hostname 警告和进程退出时 NCCL `destroy_process_group()` 警告；均已如实记录，最终严格后端不依赖这些 vLLM kernel。

## 响应缓存与测试

- 已实现磁盘缓存键 `(model_id, prompt_hash, gen_params_hash)`，使用 canonical JSON + SHA-256；条目写入采用同目录 tempfile、`fsync`、`os.replace`，读取时校验键摘要与 response hash。实际自检条目位于 `{cache_check['entry']}`。
- 正式确定性实验明确 `cache_bypassed=true`，因为 cache hit 会把“重复物理推理”伪装成一致。
- pytest 覆盖：缓存参数顺序 canonicalization、模型/prompt/参数任一维变化都会换键、磁盘 round-trip、篡改检测；以及 100 次 tracker 计数、逐输入与实例两种一致率、配置路径与数据画像辅助逻辑。最终验收为 **12 passed**。

## 约束遵守与已知问题清单

- `/storage/datasets/**`、`/storage/models/**` 只读；所有由数据扫描、模型运行与实验产生的 artifacts 均在 `work/`、`results/`、`cache/`，项目源码/配置/测试位于工作区项目树。Phase 0 未联网。
- 工作区起初为空且不是 Git 仓库，因此 Phase 0 配置、脚本与测试均从零建立；没有修改或覆盖用户已有代码。
- 本地命令的隔离层多次出现 `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`，因此部分只读扫描/本地 GPU 运行经批准绕过故障沙箱执行；这不改变数据只读、无网络和输出目录约束。
- `nvcc` 缺失；ops-lite 有一个坏 case；RCAEval 三套缺 log/trace/topology；各套存在 schema/时长差异；vLLM 快速路径不满足严格确定性。这些问题均未被静默跳过。

## 产物

- `results/phase0_report.md`（本报告）
- `work/data_profile.json`（完整逐文件/逐案例画像）
- `work/environment_profile.json`
- `work/determinism_results.json` 与 `work/determinism_inputs.json`
- `work/cache_selfcheck.json` 与 `cache/responses/`
- `config.yaml`、`src/svm/`、`scripts/`、`tests/`
- `results/FIGURE_INDEX.md`（Phase 0 无论文图表，所有 F/T 项仍为“未跑”）

**停止点：Phase 0 已完成，等待确认；未创建或运行 Phase 1 流水线。**
"""
    output = RESULTS / "phase0_report.md"
    output.write_text(report, encoding="utf-8")
    print(output)


def config_seed() -> int:
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    return int(config["determinism"]["seed"])


if __name__ == "__main__":
    main()
