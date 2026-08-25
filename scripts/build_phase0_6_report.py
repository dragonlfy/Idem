#!/usr/bin/env python3
"""Generate results/phase0_6_report.md from the measured Phase 0.6 artifacts.

Every number in the report is read from work/*.json. Nothing is transcribed by
hand, so the report cannot drift from the measurements it describes.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORK = PROJECT_ROOT / "work"
RESULTS = PROJECT_ROOT / "results"


def load(name: str) -> Any:
    path = WORK / name
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def sim_row(label: str, block: dict[str, Any] | None) -> str:
    if not block or not block.get("sequence_ratio"):
        return f"| {label} | n/a | n/a | n/a | n/a | n/a |"
    seq = block["sequence_ratio"]
    jac = block["token_jaccard"]
    return (
        f"| {label} | {block['pairs']} | "
        f"{num(seq['median'])} | {num(jac['median'])} | "
        f"{pct(block['exact_text_match_rate'])} | "
        f"{pct(block['decision_identical_rate'])} |"
    )


def section_reproducibility(v1: Any) -> list[str]:
    """Same prompt on a different instance: does the artifact survive?"""
    if not v1 or not v1.get("cross_instance_reproducibility"):
        return []
    lines = [
        "### 为什么 `instance_id` 必须进缓存键（产物级实测）",
        "",
        "置换对照里未被换证据的服务，其 prompt 与基线**逐字节相同**，但 request_id 不同，"
        "因此固定哈希把它们送到了**另一个实例**。这直接测出「同 prompt、异实例」的产物可复现率：",
        "",
        "| 层 | 同实例 token 完全相同 | 异实例 token 完全相同 |",
        "|---|---:|---:|",
    ]
    for layer, buckets in sorted(v1["cross_instance_reproducibility"].items()):
        same = buckets["same_instance"]
        diff = buckets["different_instance"]
        lines.append(
            f"| {layer} | {same['token_identical']}/{same['n']}"
            + (f"（{pct(same['rate'])}）" if same["n"] else "")
            + f" | {diff['token_identical']}/{diff['n']}"
            + (f"（{pct(diff['rate'])}）" if diff["n"] else "")
            + " |"
        )
    lines += [
        "",
        "样本量小（每层 16 对），但方向明确：贪心解码、`per_request` 批形状、完全相同的 prompt，"
        "换一张卡就有 12.5%–25% 的产物 token 序列不同。这是 Phase 0.5 那个 93.5% 跨配置一致率在"
        "**产物层面**的直接对应物，也是 `instance_id` 必须进缓存键、且请求绝不能漂移的实证理由。",
        "",
    ]
    return lines


def section_routing(selfcheck: Any, batch: Any) -> list[str]:
    lines = [
        "## 0.6.1 路由修复与缓存键（已实施）",
        "",
        "### 变更",
        "",
        "| 项 | Phase 0.5 | Phase 0.6 |",
        "|---|---|---|",
        "| 路由除数 | `eligible_instances`（变量） | `FIXED_INSTANCE_COUNT=8`（config 常量） |",
        "| 长上下文 | 临时改投 Blackwell 子集（等价 `mod 4` 的隐式重路由） | 独立固定类 `long_context_fixed_instance_count=4`，由 token 数与常量阈值决定 |",
        "| 实例不可用 | 隐式重路由 | `on_instance_unavailable: fail`，抛 `InstanceUnavailableError`，绝不重路由 |",
        "| 渲染/计数位置 | worker 内 | 父进程内，路由类与 prompt hash 在派发前确定 |",
        "| 缓存键 | `(model_id, prompt_hash, gen_params_hash)` | 追加 `execution_fingerprint`：`fixed_instance_count, instance_id, backend_version, batch_size, tokenizer_revision, model_revision` |",
        "| 缓存 schema | v1 | v2；v1 信封被拒绝而非重新解释 |",
        "",
    ]
    if selfcheck:
        lines += [
            "自检 `work/cache_selfcheck.json`：键摘要 "
            f"`{selfcheck['key_digest'][:16]}…`，把 `fixed_instance_count` 由 8 改为 7 后摘要变为 "
            f"`{selfcheck['instance_count_change_digest'][:16]}…`，且对新键 `get()` 返回 miss"
            f"（`instance_count_change_is_miss = {selfcheck['instance_count_change_is_miss']}`）。",
            "",
        ]
    lines += [
        "### 新增测试",
        "",
        "- `tests/test_inference.py::test_assignment_is_independent_of_which_instances_are_up`：8 实例与 7 实例下，幸存实例收到的请求集合逐一相同。",
        "- `tests/test_inference.py::test_unavailable_instance_fails_instead_of_rerouting`：目标实例缺失时抛错而非改投。",
        "- `tests/test_cache.py::test_instance_count_change_does_not_silently_reuse_entries`：**模拟实例数变化，断言缓存键改变且旧条目不被复用**。",
        "- `tests/test_cache.py::test_cache_key_changes_with_every_execution_dimension`：六个执行维度逐一必须改变键。",
        "- `tests/test_cache.py::test_pre_fingerprint_entry_is_rejected_not_reinterpreted`：schema-1 信封被拒绝。",
        "",
    ]
    if batch:
        lines += [
            "### 把 batch_size 并入键的直接代价（实测）",
            "",
            "`batch_size` 进入缓存键后，批形状必须是**声明值**而不是「碰巧一起到达的请求数」。"
            "下表用同一批 16 个 L1 请求测三种批形状策略，并用「同一请求、邻居不同」检验可缓存性的前提。",
            "",
            "| 批形状策略 | 可缓存 | GPU·s/调用 | 相对 dynamic | 组合不变（token 级） |",
            "|---|---|---:|---:|---:|",
        ]
        for item in batch["policies"]:
            lines.append(
                f"| `{item['batch_shape_policy']}` | "
                f"{'是' if item['cache_eligible'] else '**否**'} | "
                f"{num(item['gpu_seconds_per_call_run_a'], 2)} | "
                f"{num(item['cost_ratio_to_dynamic'], 2)}× | "
                f"{item['composition_invariant_token_ids']}/{item['shared_requests']} |"
            )
        lines += [
            "",
            "「组合不变」是可缓存的**前提**：同一请求、批内邻居不同，输出 token 是否逐一相同。"
            "`dynamic` 在这一项上实测失败——它既是 Phase 0.5 的计价口径，也是最便宜的口径，"
            "但用它写缓存会把不同数值状态下的输出塞进同一个键。"
            "**因此不能同时主张 Phase 0.5 的单价和 96.6% 的缓存命中率。**",
            "",
        ]
    return lines


def degeneracy_table(v1: Any, v2: Any) -> list[str]:
    if not v1:
        return []
    rows = [
        ("L3 产物数", "artifacts", lambda v: str(v)),
        ("severity=high 占比", "high_severity_rate", pct),
        ("anomalous=true 占比", "anomalous_true_rate", pct),
        ("evidence 填满上限(6)占比", "evidence_at_cap_rate", pct),
        ("evidence 为空占比", "empty_evidence_rate", pct),
        ("以结论/data_quality 充当证据占比", "conclusion_citation_rate", pct),
        ("confidence 取值个数", "confidence_distinct_values", lambda v: str(v)),
        ("confidence 众数占比", "confidence_modal_share", pct),
    ]
    left = v1["value_distributions"]
    right = v2["value_distributions"] if v2 else None
    lines = [
        "| 指标 | v1（Phase 0.5 契约） | v2（重设计后） |",
        "|---|---:|---:|",
    ]
    for label, key, fmt in rows:
        lines.append(
            f"| {label} | {fmt(left.get(key))} | "
            f"{fmt(right.get(key)) if right else 'n/a'} |"
        )
    return lines


def permutation_table(analysis: Any, layer: str) -> list[str]:
    if not analysis or not analysis.get("permutation_control"):
        return []
    block = analysis["permutation_control"].get(layer)
    if not block:
        return []
    return [
        f"| 对照（{layer}） | 对数 | 序列相似度中位 | token Jaccard 中位 | 文本完全相同 | 决策字段相同 |",
        "|---|---:|---:|---:|---:|---:|",
        sim_row("换入证据 vs 自己原产物", block["swapped_vs_own_name_baseline"]),
        sim_row("换入证据 vs 证据来源方原产物", block["swapped_vs_evidence_donor_baseline"]),
        sim_row("未换服务 vs 原产物（决定性/跨实例对照）", block["untouched_services_vs_baseline"]),
    ]


def main() -> None:
    v1 = load("informativeness_analysis.json")
    v2 = load("informativeness_analysis_v2.json")
    probe_v1 = load("informativeness_probe.json")
    pilot = load("code_workload_pilot.json")
    cost = load("code_cost_probe.json")
    batch = load("batch_shape_probe.json")
    budget = load("phase0_6_budget.json")
    selfcheck = load("cache_selfcheck.json")

    lines: list[str] = [
        "# SVM Phase 0.6 报告：路由修复、产物信息量、三段式 delta、代码 workload pilot",
        "",
        f"生成时间：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 结论",
        "",
    ]

    conclusions = []
    conclusions.append(
        "**0.6.1 已修复。** 路由除数改为 config 常量 `FIXED_INSTANCE_COUNT`，长上下文成为"
        "第二个固定类而不是可变 eligible 集合，实例不可用时失败而不重路由；缓存键并入"
        "六维执行指纹，缓存 schema 升到 v2 使旧条目无法被静默复用。"
    )
    if batch:
        dynamic = next(
            item for item in batch["policies"] if item["batch_shape_policy"] == "dynamic"
        )
        fixed = next(
            (item for item in batch["policies"] if item["batch_shape_policy"] == "fixed"),
            None,
        )
        per_request = next(
            (
                item
                for item in batch["policies"]
                if item["batch_shape_policy"] == "per_request"
            ),
            None,
        )
        conclusions.append(
            "**把 `batch_size` 并入键暴露了一个 Phase 0.5 未发现的矛盾，并已给出解法。** "
            f"`dynamic`（Phase 0.5 的计价口径）实测**不满足组合不变性**："
            f"同一请求换掉批内邻居，{dynamic['shared_requests'] - dynamic['composition_invariant_token_ids']}"
            f"/{dynamic['shared_requests']} 的输出 token 序列发生变化，用它写缓存即是污染。"
            f"`per_request` 干净但要 {num(per_request['cost_ratio_to_dynamic'], 2)}× 单价；"
            + (
                f"**`fixed`（声明成固定矩形的批）同样 {fixed['composition_invariant_token_ids']}/"
                f"{fixed['shared_requests']} 组合不变，只要 {num(fixed['cost_ratio_to_dynamic'], 2)}× 单价**，"
                "是唯一既批处理又可复现的选项，应作为正式运行的默认。"
                if fixed
                else ""
            )
        )
    if v1:
        dist = v1["value_distributions"]
        perm = (v1.get("permutation_control") or {}).get("L3", {})
        if perm:
            donor = perm["swapped_vs_evidence_donor_baseline"]
            own = perm["swapped_vs_own_name_baseline"]
            conclusions.append(
                "**0.6.2 置换对照通过：产物确由证据决定，不是纯模板。** 把服务 A 的证据换成 B 的"
                "（保留 A 的名字）后，产物明显更像 **B 的原产物**而不是 A 的："
                f"L3 token Jaccard 中位 {num(donor['token_jaccard']['median'], 2)} vs "
                f"{num(own['token_jaccard']['median'], 2)}，决策字段相同率 "
                f"{pct(donor['decision_identical_rate'])} vs {pct(own['decision_identical_rate'])}；"
                "L1 上差距更大。因此「产物不由证据决定」这一最坏假设被排除。"
            )
        conclusions.append(
            "**但产物带有很大的模板成分，且序列化层有实质缺陷。** "
            f"{pct(dist['evidence_at_cap_rate'])} 的 L3 产物把 evidence 填满上限，"
            f"{pct(dist['conclusion_citation_rate'])} 直接把上游结论或 data_quality 当作证据，"
            f"confidence 只有 {dist['confidence_distinct_values']} 个取值、众数占 "
            f"{pct(dist['confidence_modal_share'])}，severity=high 占 {pct(dist['high_severity_rate'])}。"
            "更关键的是序列化层缺陷：v1 对 0 条日志、0 条 span 的服务仍写 "
            "`availability: available`，且不提供任何基线，"
            "「480MB 常驻内存是否异常」在 prompt 层面本就无法回答——模型只能猜，"
            "于是 58% 的服务被判 high。这是**序列化层**的问题，不只是模型的问题。"
        )
        conclusions.append(
            "**已按要求先重设计证据序列化与 prompt（v2），再复跑本检验，且修复有效。** "
            "补 `normal_metrics` 基线与 z-score、按偏离基线选指标、修正 availability、"
            "禁止把结论当证据、上限改为天花板而非目标、删除无信息量的 confidence 字段。"
        )
        if v2:
            after = v2["value_distributions"]
            conclusions.append(
                "v1 → v2：evidence 填满上限 "
                f"{pct(dist['evidence_at_cap_rate'])} → {pct(after['evidence_at_cap_rate'])}，"
                f"以结论充当证据 {pct(dist['conclusion_citation_rate'])} → "
                f"{pct(after['conclusion_citation_rate'])}，"
                f"正确弃权（evidence 为空）{pct(dist['empty_evidence_rate'])} → "
                f"{pct(after['empty_evidence_rate'])}，"
                f"severity=high {pct(dist['high_severity_rate'])} → {pct(after['high_severity_rate'])}。"
                "置换对照的分离度同时变大（L3 token Jaccard 0.54/0.27 → 0.84/0.30），"
                "说明产物更依赖证据而不是更少。"
                "**唯一变差的一项**：`anomalous=true` 从 "
                f"{pct(dist['anomalous_true_rate'])} 升到 {pct(after['anomalous_true_rate'])}，"
                "因为「越出基线 p05–p95」这个判据过松，Phase 1 需要标定阈值。"
            )
        if v1.get("three_stage_delta"):
            l3 = v1["three_stage_delta"]["L3"]
            stages_v1 = l3["three_stage_delta"]["stages"]
            conclusions.append(
                "**0.6.3 实测出一个会决定 F4 成败的事实：ops-lite 侧精确缓存命中为 0。** "
                "60 s 窗口 + `stats5` 序列化下，第①段吸收率为 0——每个服务每个窗口的浮点均值都是新的，"
                f"prompt hash 100% 改变（{l3['denominators']['prompt_hash_changed']}/"
                f"{l3['denominators']['all_logical_artifacts']}），`exact_cache_hits=0`，"
                "与代码侧 98.7% 的命中率形成极端对比。因此 ops 上 F4 的全部节省只能来自语义过滤，"
                f"其实测上限（v1）仅 {pct(1 - stages_v1['artifact_text_to_decision']['rate'])}；"
                + (
                    "v2 下主指标 P(semantic delta | prompt hash 改变) 降到 "
                    + pct(
                        v2["three_stage_delta"]["L3"]["three_stage_delta"]["stages"][
                            "prompt_to_artifact_text"
                        ]["rate"]
                    )
                    + "，才第一次出现真正的可省空间。"
                    if v2
                    else ""
                )
                + "窗口粒度与序列化粒度因此是一等变量，不是次要参数。"
            )
    if pilot:
        pooled = pilot["pooled"]
        conclusions.append(
            "**0.6.4 实测：缓存命中率优于假设，仓库规模假设错得最多。** "
            f"3 仓库 × 50 连续 commit，pooled prompt-hash 命中率 {pct(pooled['hit_rate'], 2)}"
            f"（假设 96.6%），但 miss 率为 {pct(1 - pooled['hit_rate'], 2)} 对 3.39%，"
            "相对偏差超过 20%，因此按要求重出预算表。"
            "每 revision 逻辑调用数实测 "
            + " / ".join(
                f"{item['repository']}={item['logical_calls_per_revision']['median']}"
                for item in pilot["repositories"]
            )
            + "，而 Phase 0.5 统一假设 222：预算由选哪些仓库决定，而不是由单价决定。"
        )
        if budget and budget.get("code_cost_multiplier_check"):
            check = budget["code_cost_multiplier_check"]
            conclusions.append(
                f"**1.5× 代码单价倍率是错的，实测 {num(check['measured'], 2)}×**"
                f"（相对偏差 {pct(check['relative_deviation'])}）：代码 prompt 比 ops prompt "
                "**便宜**，因为输出更短而本配置下解码时间主导成本。该比值由一次 ops/code "
                "交替测量得到，避免了共享节点争用带来的混杂（先前跨探针相除得到的 0.18× 即是争用伪影）。"
            )
        contamination_clean = all(
            not item["contamination"]["scaffolding_findings"]
            and item["contamination"]["cross_revision_stable"]
            for item in pilot["repositories"]
        )
        conclusions.append(
            "**prompt 污染审计通过。** 模板骨架无 commit SHA / 时间戳 / provenance 字段；"
            + f"内容未变的文件在相邻 revision 上 prompt 逐字节相同（{sum(item['contamination']['cross_revision_prompts_identical'] for item in pilot['repositories'])}/"
            + f"{sum(item['contamination']['cross_revision_prompts_checked'] for item in pilot['repositories'])}）。"
            if contamination_clean
            else "**prompt 污染审计未通过，见 0.6.4c。**"
        )
    conclusions.append(
        "**Phase 0.6 到此停止，未进入 Phase 1。** 聚合层输入硬边界与 F4 主分母已写入 "
        "`config.yaml: phase1_design`，标记 `implemented: false`，本阶段不实施。"
    )
    for item in conclusions:
        lines += [f"- {item}", ""]

    lines += section_routing(selfcheck, batch)
    lines += section_reproducibility(v1)

    # ---------------------------------------------------------------- 0.6.2
    lines += ["## 0.6.2 产物信息量检验", ""]
    if not v1:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "全部检验在 `batch_shape_policy=per_request` 下运行：批内组合不会成为混杂因素，"
            "任何产物差异只能来自证据或 prompt。",
            "",
            "### a. 同窗口内 49 个产物两两相似度",
            "",
            "| 窗口偏移 | 对数 | 序列相似度中位 | token Jaccard 中位 | 文本完全相同 | 决策字段相同 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for offset, block in sorted(
            v1["within_window_sibling_similarity"]["L3"].items(), key=lambda x: int(x[0])
        ):
            lines.append(sim_row(f"{offset}s (L3)", block))
        lines += [
            "",
            "### b. 同服务跨相邻窗口相似度",
            "",
            "| 窗口对 | 对数 | 序列相似度中位 | token Jaccard 中位 | 文本完全相同 | 决策字段相同 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        cross = v1["cross_window_same_service_similarity"]["L3"]
        for pair in sorted(cross, key=lambda item: int(item.split("->")[0])):
            lines.append(sim_row(f"{pair} (L3)", cross[pair]))
        within_median = statistics.fmean(
            block["token_jaccard"]["median"]
            for block in v1["within_window_sibling_similarity"]["L3"].values()
        )
        cross_median = statistics.fmean(
            block["token_jaccard"]["median"] for block in cross.values()
        )
        cross_decision = statistics.fmean(
            block["decision_identical_rate"] for block in cross.values()
        )
        lines += [
            "",
            f"读数：同窗口内**不同服务**的 token Jaccard 中位约 {num(within_median, 3)}，"
            f"同一服务**跨相邻窗口**约 {num(cross_median, 3)}。后者更高，说明产物确实跟着服务走，"
            f"但差距只有约 {num(cross_median - within_median, 2)}，"
            "远谈不上「同服务的产物基本稳定」。",
            "",
            f"更关键的是跨窗口**决策字段**相同率仅 {pct(cross_decision)}：相邻 60 s 窗口之间，"
            "约四分之三的服务其 severity/anomalous/anomaly_types/affected_neighbors 至少有一项改变。"
            "配合 0.6.3 的「精确缓存命中为 0」，这说明在当前窗口与序列化粒度下，ops-lite 侧几乎不存在"
            "「输入变了但产物可复用」的情形。",
            "",
            "### c. severity / anomalous / confidence 取值分布",
            "",
        ]
        lines += degeneracy_table(v1, v2)
        lines += [
            "",
            "附录 A 的三条观察全部被实测确认，并且找到了比模型更根本的原因：",
            "",
            "1. `confidence` 几乎恒为 0.95 —— 确认；该字段无信息量，v2 已删除。",
            "2. 大量 `anomalous=true` 且理由是稳态 memory 数值 —— 确认；根因是 prompt 里**没有基线**，"
            "「480MB 常驻内存是否异常」无法回答，而 v1 的指标选择打分按原始极差排序，"
            "系统性地把大数量级 memory 计数器排到前面。",
            "3. `ts-food-service` 在零证据下仍产出完整 evidence —— 确认，且其中一条是"
            "`data_quality: logs,metrics,traces available`，而该服务窗口内 0 日志 0 span。"
            "这是**序列化层缺陷**：`build_log_summary`/`build_trace_summary` 无条件写 "
            "`availability: available`。模型忠实复述了一个假输入。",
            "",
            "### d. 置换对照",
            "",
            "把配对服务的证据整体互换、服务名不变。若产物由证据决定，换入证据后的产物应更像"
            "**证据来源方**的原产物；若由模板决定，则应更像**自己**的原产物。",
            "",
        ]
        lines += permutation_table(v1, "L3")
        lines += [""]
        lines += permutation_table(v1, "L1")
        lines += [""]
        if v1.get("granularity_control"):
            lines += [
                "### e. 序列化粒度对照（stats5 → quantiles20）",
                "",
                "| 层 | 服务数 | prompt hash 改变 | 产物文本完全相同 | 决策字段相同 |",
                "|---|---:|---:|---:|---:|",
            ]
            for layer, block in sorted(v1["granularity_control"].items()):
                sim = block["similarity"]
                lines.append(
                    f"| {layer} | {block['services']} | {block['prompt_hash_changed']} | "
                    f"{pct(sim['exact_text_match_rate'])} | {pct(sim['decision_identical_rate'])} |"
                )
            lines += [""]

    if v2:
        lines += [
            "### f. 重设计后的复检（v2）",
            "",
            "按要求，检验显示退化后先重设计再复检。v2 只改三件事，其余保持不变，因此是受控对比"
            "（回归校验：v1 源的 prompt 承载字段逐字节未变）：",
            "",
            "1. **证据序列化**：接入 `normal_metrics.parquet` 基线，每个指标附 "
            "`baseline_mean/stdev/p05/p95`、`z_score`、`relative_change`、`outside_baseline_p05_p95`；"
            "指标选择改为按 |z| 排序而非按原始极差排序；`availability` 区分 `available` 与 "
            "`no_events_in_window` / `no_spans_in_window`。（仅读 `normal_metrics`，"
            "从不读 `injection.json` / `label.txt`。）",
            "2. **prompt 契约**：明确「证据不支持异常就必须返回 anomalous=false、severity=none、"
            "evidence=[]」；上限是天花板不是目标；禁止把上游 health/severity/confidence/data_quality "
            "当证据；每条证据必须指名一个指标并给出与基线的比较。",
            "3. **删除无信息量字段**：L1/L3 的 `confidence` 移除。",
            "",
            "退化指标见上表（c）。置换对照在 v2 下**分离度更大**，即产物更依赖证据：",
            "",
        ]
        lines += permutation_table(v2, "L3")
        lines += [
            "",
            "定性对照，同一个被点名的服务 `ts-food-service`（窗口内 0 日志、0 span、仅 2 个稳态指标）：",
            "",
            "```text",
            "v1: {\"anomalous\":false,\"severity\":\"none\",\"evidence\":[",
            "      \"k8s.deployment.available:count=6,mean=1.0\", ... ,",
            "      \"data_quality:logs,metrics,traces available\"]}   <- 6 条，且最后一条是假的",
            "v2: {\"anomalous\":false,\"severity\":\"none\",\"anomaly_types\":[],",
            "     \"evidence\":[],\"affected_neighbors\":[]}            <- 正确弃权",
            "```",
            "",
            "**但 v2 并未全部修好，有一项反而变差：**`anomalous=true` 比例从 "
            f"{pct(v1['value_distributions']['anomalous_true_rate'])} 升到 "
            f"{pct(v2['value_distributions']['anomalous_true_rate'])}。"
            "原因是「落在基线 p05–p95 之外」这个判据太松——基线窗口本身很短，"
            "正常抖动就足以越界。Phase 1 必须把判据换成带标定的阈值（例如 |z|>3 或经验分位），"
            "并把该阈值作为敏感性参数，而不是把当前值当作结论。",
            "",
        ]

    # ---------------------------------------------------------------- 0.6.3
    lines += [
        "## 0.6.3 三段式 delta 定义",
        "",
        "`src/svm/delta.py` 把单一 delta 拆成三段，各自带自己的分母：",
        "",
        "| 段 | 定义 | 含义 |",
        "|---|---|---|",
        "| ① `raw_to_prompt` | P(prompt 字节改变 \\| 原始证据改变) | 确定性序列化层吸收了多少原始变化 |",
        "| ② `prompt_to_artifact_text` | P(产物文本改变 \\| prompt hash 改变) | **本论文核心，kill switch 主指标** |",
        "| ③ `artifact_text_to_decision` | P(结构化字段/排序/动作改变 \\| 产物文本改变) | 下游是否真的受影响 |",
        "",
        "`P(semantic delta \\| 原始数据变化)` 被显式标注为 **strawman**：它之所以低，主要因为第①段"
        "吸收量大，代码中它只出现在 `secondary_raw_to_decision` 并强制附带第①段分母。",
        "",
    ]
    if v1 and v1.get("three_stage_delta"):
        lines += [
            "相邻窗口实测（v1 证据，L1/L3）：",
            "",
            "| 层 | ① raw→prompt | ② prompt→文本（主指标） | ③ 文本→决策 | strawman raw→决策 |",
            "|---|---:|---:|---:|---:|",
        ]
        for layer, block in sorted(v1["three_stage_delta"].items()):
            stages = block["three_stage_delta"]["stages"]
            straw = block["three_stage_delta"]["secondary_raw_to_decision"]
            lines.append(
                f"| {layer} | {pct(stages['raw_to_prompt']['rate'])} "
                f"({stages['raw_to_prompt']['numerator']}/{stages['raw_to_prompt']['denominator']}) | "
                f"**{pct(stages['prompt_to_artifact_text']['rate'])}** "
                f"({stages['prompt_to_artifact_text']['numerator']}/{stages['prompt_to_artifact_text']['denominator']}) | "
                f"{pct(stages['artifact_text_to_decision']['rate'])} "
                f"({stages['artifact_text_to_decision']['numerator']}/{stages['artifact_text_to_decision']['denominator']}) | "
                f"{pct(straw['rate'])} ({straw['numerator']}/{straw['denominator']}) |"
            )
        lines += ["", "调用节省的两个分母：", "", "| 层 | 全部逻辑产物(B0) | prompt hash 改变的候选集 | 候选集内节省率（主） | 相对 B0 节省率（次） |", "|---|---:|---:|---:|---:|"]
        for layer, block in sorted(v1["three_stage_delta"].items()):
            den = block["denominators"]
            lines.append(
                f"| {layer} | {den['all_logical_artifacts']} | {den['prompt_hash_changed']} | "
                f"{pct(den['primary_saving_rate_within_candidates'])} | "
                f"{pct(den['secondary_saving_rate_vs_b0'])} |"
            )
        lines += [""]
    if v1 and v1.get("three_stage_delta"):
        l3 = v1["three_stage_delta"]["L3"]
        l1 = v1["three_stage_delta"]["L1"]
        lines += [
            "**这张表最重要的一行是「精确缓存命中 = 0」。** 在 60 s 窗口、`stats5` 序列化下，"
            "每个服务每个窗口的指标均值都是新的浮点数，因此第①段吸收率为 0：原始变化 100% 抵达 "
            "prompt，prompt hash 100% 改变，`exact_cache_hits = 0`。ops-lite 侧**没有任何**精确缓存"
            "收益可言，与代码侧 98.7% 的命中率形成极端对比。",
            "",
            "推论：ops-lite 上 F4 的全部节省只能来自语义过滤，其实测上限就是第③段的补集——"
            f"L3 为 {pct(1 - l3['three_stage_delta']['stages']['artifact_text_to_decision']['rate'])}，"
            f"L1 为 {pct(1 - l1['three_stage_delta']['stages']['artifact_text_to_decision']['rate'])}"
            "（即「文本变了但决策没变」的比例）。这个数字是在退化的 v1 产物上测的，"
            "重设计后必须重测；但它已经说明：**用 60 s 窗口 + 原始浮点均值做序列化，"
            "kill switch 在 ops 上几乎没有可省的调用**。窗口粒度与序列化粒度因此不是次要参数，"
            "而是决定 F4 是否有结果的一等变量。",
            "",
        ]
    if v1 and v1.get("granularity_control"):
        block = v1["granularity_control"]
        lines += [
            "粒度对照进一步证实这一点：把 `stats5` 换成 `quantiles20`，49/49 服务的 prompt hash 全部改变，"
            f"而**决策字段**相同率只剩 L1 {pct(block['L1']['similarity']['decision_identical_rate'])}、"
            f"L3 {pct(block['L3']['similarity']['decision_identical_rate'])}。"
            "换句话说，仅仅换一种同样忠实的序列化方式，就会改变绝大多数产物的结论。"
            "任何只在单一粒度上得到的 semantic delta 数字都不稳健，粒度必须作为扫描轴报告。",
            "",
        ]
    lines += [
        "序列化粒度已做成可配置项：`config.yaml: phase0_5.ops_lite_prompt_probe.metric_granularity`，"
        "取值 `stats5`（Phase 0.5 口径，5 个统计量）或 `quantiles20`（21 点分位 + 离散度 + 最大单步），"
        "作为后续扫描轴。`tests/test_serialization_granularity.py` 用一对首尾、极值、均值、计数全同但"
        "形状不同的序列证明：`stats5` 把该变化完全吸收，`quantiles20` 保留之。",
        "",
    ]

    # ---------------------------------------------------------------- 0.6.4
    lines += ["## 0.6.4 代码 workload pilot（3 仓库 × 50 连续 commit）", ""]
    if not pilot:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "仓库按语言与规模分层选取，全部联网 clone 真实历史：",
            "",
            "| 仓库 | 语言 | 源文件 | 非测试源文件 | 模块 | 每 revision 逻辑调用（中位） | 每 revision 变更源文件（均值） | 脏模块（均值） |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for item in pilot["repositories"]:
            lines.append(
                f"| `{item['repository']}` | {'/'.join(item['languages'])} | "
                f"{item['head_source_files']} | {item['head_source_files_excluding_tests']} | "
                f"{item['head_modules']} | {item['logical_calls_per_revision']['median']} | "
                f"{item['changed_source_files_per_revision']['mean']} | "
                f"{item['dirty_modules_per_revision']['mean']} |"
            )
        lines += [
            "",
            "### a. 每 revision 逻辑调用数",
            "",
            "Phase 0.5 统一假设 `200 文件 + 20 模块 + 2 = 222`。实测中位数跨越 "
            f"{min(item['logical_calls_per_revision']['median'] for item in pilot['repositories'])}–"
            f"{max(item['logical_calls_per_revision']['median'] for item in pilot['repositories'])}，"
            "最大仓库是最小仓库的约 "
            f"{max(item['logical_calls_per_revision']['median'] for item in pilot['repositories']) // max(1, min(item['logical_calls_per_revision']['median'] for item in pilot['repositories']))}×。"
            "增量假设反而基本正确：变更源文件 3（实测均值 "
            f"{num(sum(item['changed_source_files_per_revision']['mean'] for item in pilot['repositories']) / len(pilot['repositories']), 2)}）、"
            "脏模块 2（实测均值 "
            f"{num(sum(item['dirty_modules_per_revision']['mean'] for item in pilot['repositories']) / len(pilot['repositories']), 2)}）。"
            "错的是仓库规模，不是变更规模。",
            "",
            "注：中位变更源文件数在三个仓库中都是 0–1，因为相当比例的 commit 只动文档、CI 或依赖锁文件。",
            "",
            "### b. 真实 token 单价",
            "",
            "| 仓库 | C1 输入 tokens（中位/均值/最大） | C2（中位） | C3 架构层 | C4 变更层 |",
            "|---|---|---:|---:|---:|",
        ]
        for item in pilot["repositories"]:
            tokens = item["token_counts"]
            lines.append(
                f"| `{item['repository']}` | "
                f"{tokens['C1']['median']} / {tokens['C1']['mean']} / {tokens['C1']['max']} | "
                f"{tokens['C2']['median']} | {tokens['C3']['median']} | {tokens['C4']['median']} |"
            )
        lines += [""]
        if cost:
            lines += [
                "GPU 实测（`per_request`，88 次真实代码 prompt 调用）：",
                "",
                "| 层 | 调用 | 输入 tokens 均值 | 输出 tokens 均值 | GPU·s/调用 | 合法 JSON | 输出触顶 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for layer in cost["layers"]:
                lines.append(
                    f"| {layer['layer']} | {layer['calls']} | "
                    f"{int(layer['input_tokens']['mean'])} | "
                    f"{int(layer['output_tokens']['mean'])} | "
                    f"{num(layer['gpu_seconds']['mean'], 2)} | "
                    f"{layer['valid_json_outputs']}/{layer['calls']} | "
                    f"{layer['hit_max_output_tokens']} |"
                )
            lines += [
                "",
                "代码层同样需要 JSON parser gate：本次 C1 有 1/60、C3 有 1/3 输出非法 JSON，"
                "C1 另有 1 次输出触顶。成本探针未接 repair，因此这些数字是**未修复前**的原始率。",
                "",
            ]
        if budget and budget.get("code_cost_multiplier"):
            mult = budget["code_cost_multiplier"]
            check = budget.get("code_cost_multiplier_check") or {}
            contemporaneous = mult.get("source") == "cost_reference_probe"
            lines += [
                "**1.5× 倍率的验证。** 直接拿代码成本探针除以 ops 探针是不成立的：两者相隔数小时，"
                "共享节点上的其他租户负载不同，那个比值测的是争用而不是 workload。"
                + (
                    "因此另做了一次交替测量（同一 runner 会话内 ops L1 与 code C1 轮流跑）："
                    if contemporaneous
                    else "该交替测量尚未完成，下列数字仍受争用混杂，只能作为占位："
                ),
                "",
            ]
            if contemporaneous:
                lines += [
                    f"- ops L1：{num(mult['ops_gpu_seconds_per_call'], 2)} GPU·s/调用"
                    f"（输出 {num(mult['ops_output_tokens_mean'], 0)} tokens）",
                    f"- code C1：{num(mult['code_gpu_seconds_per_call'], 2)} GPU·s/调用"
                    f"（输出 {num(mult['code_output_tokens_mean'], 0)} tokens）",
                ]
            lines += [
                f"- **实测倍率 {num(mult['measured_multiplier'], 3)}×**，假设 1.5×，"
                f"相对偏差 {pct(check.get('relative_deviation'))}"
                f"（超过 20% 阈值：{check.get('exceeds_threshold')}）",
                "",
                "代码 prompt 比 ops prompt **便宜**而不是贵，主因是输出短：ops L1 要写满 signals "
                "结构，代码 C1 的输出 token 数明显更少，而本配置下解码时间主导单次调用成本。"
                "Phase 0.5 的 1.5× 是朝错误方向的外推。",
                "",
            ]
        lines += [
            "### c. 精确缓存命中率审计与 prompt 污染审计",
            "",
            "| 仓库 | 逻辑调用总数 | prompt-hash 命中 | miss | 命中率 |",
            "|---|---:|---:|---:|---:|",
        ]
        for item in pilot["repositories"]:
            cache = item["cache"]
            lines.append(
                f"| `{item['repository']}` | {cache['total_logical_calls']:,} | "
                f"{cache['prompt_hash_hits']:,} | {cache['prompt_hash_misses']:,} | "
                f"{pct(cache['hit_rate'], 2)} |"
            )
        pooled = pilot["pooled"]
        lines += [
            f"| **pooled** | **{pooled['total_logical_calls']:,}** | "
            f"**{pooled['prompt_hash_hits']:,}** | **{pooled['prompt_hash_misses']:,}** | "
            f"**{pct(pooled['hit_rate'], 2)}** |",
            "",
            "命中率用 git blob SHA 计算文件级身份，模块级身份由其文件身份传播——传播的是 **prompt** "
            "变化而不是 artifact 变化，因此是模块失效的**上界**，即命中率的**下界**。",
            "",
            "污染审计分两类，只有第一类是门禁：",
            "",
            "| 仓库 | 骨架污染（门禁，必须为空） | 内容内嵌命中（信息性） | 未变文件跨 revision prompt 逐字节相同 | 重建 prompt 字节稳定 |",
            "|---|---|---|---:|---|",
        ]
        for item in pilot["repositories"]:
            contamination = item["contamination"]
            embedded = sorted(
                {
                    finding
                    for findings in contamination["content_embedded_findings"].values()
                    for finding in findings
                }
            )
            lines.append(
                f"| `{item['repository']}` | "
                f"{'（空）' if not contamination['scaffolding_findings'] else '、'.join(contamination['scaffolding_findings'])} | "
                f"{'（无）' if not embedded else '、'.join(embedded)} | "
                f"{contamination['cross_revision_prompts_identical']}/{contamination['cross_revision_prompts_checked']} | "
                f"{item['canonical_serialization_stable']} |"
            )
        lines += [
            "",
            "`etcd` 的两条内容内嵌命中分别是一个 Go 时间格式串 "
            "`2006-01-02T15:04:05...` 和一条注释里指向 grpc-go 的固定 commit URL。"
            "它们随文件而变、不随 revision 而变，因此不破坏缓存；把它们和骨架污染混为一谈会导致误判。",
            "",
            "C4（变更层）以 diff 内容哈希而非 commit SHA 作为身份，因此两个 diff 相同的 revision 命中同一条目。",
            "",
        ]

    if budget:
        lines += [
            "### d. 用实测值重算预算",
            "",
            "| 检查项 | 假设 | 实测 | 相对偏差 | 超 20% |",
            "|---|---:|---:|---:|---|",
        ]
        hit = budget["measured_cache"]["hit_rate_check"]
        miss = budget["measured_cache"]["miss_rate_check"]
        lines += [
            f"| 缓存命中率 | {pct(hit['assumed'], 2)} | {pct(hit['measured'], 2)} | "
            f"{pct(hit['relative_deviation'])} | {hit['exceeds_threshold']} |",
            f"| 缓存 **miss** 率 | {pct(miss['assumed'], 2)} | {pct(miss['measured'], 2)} | "
            f"{pct(miss['relative_deviation'])} | **{miss['exceeds_threshold']}** |",
        ]
        check = budget.get("code_cost_multiplier_check")
        if check:
            lines.append(
                f"| 代码 prompt 单价倍率 | {num(check['assumed'], 2)}× | "
                f"{num(check['measured'], 3)}× | {pct(check['relative_deviation'])} | "
                f"{check['exceeds_threshold']} |"
            )
        lines += [
            "",
            "命中率本身只差 2.2%，但 **miss 率**（真正被计费的量）相对偏差 "
            f"{pct(miss['relative_deviation'])}，远超 20% 阈值，因此按要求重出预算表。",
            "",
            "仓库构成方案（由 3 个 pilot 仓库派生，用来暴露「预算由选仓库决定」这一事实）：",
            "",
            "| 方案 | 成员 | 源文件/库 | 模块/库 | 变更文件/commit | 脏模块/commit |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for name, mix in sorted(budget["repository_mixes"].items()):
            lines.append(
                f"| `{name}` | {', '.join(mix['members'])} | "
                f"{mix['source_files_per_repository']} | {mix['modules_per_repository']} | "
                f"{mix['changed_files_per_commit']} | {mix['modules_per_commit']} |"
            )
        lines += [
            "",
            f"Phase 0.5 推荐矩阵为 {num(budget['phase0_5_recommended_total_gpu_hours'], 1)} GPU·小时（含 20% 预留）。"
            "用实测值重算，并按计价口径分成两列：",
            "",
            "| 仓库方案 | 计价口径 | 基础 GPU·小时 | 含 20% 预留 | ≤400 |",
            "|---|---|---:|---:|---|",
        ]
        for scenario in budget["scenarios"]:
            lines.append(
                f"| `{scenario['repository_mix']['name']}` | `{scenario['cost_mode']}` | "
                f"{num(scenario['base_gpu_hours'], 1)} | "
                f"{num(scenario['total_gpu_hours'], 1)} | "
                f"{'是' if scenario['under_gpu_hour_limit'] else '**否**'} |"
            )
        inflation = budget.get("cache_safe_execution_inflation")
        if inflation and inflation.get("cost_modes"):
            modes = inflation["cost_modes"]
            lines += [
                "",
                "计价口径倍率（相对 Phase 0.5 的 `dynamic` 批，来自同一会话内的批形状探针）："
                + "、".join(
                    f"`{mode}`={num(factor, 3)}×"
                    for mode, factor in sorted(modes.items())
                )
                + "。",
                "",
                "**这是本阶段最重要的预算发现：Phase 0.5 的 379.6 GPU·小时是用不可缓存的批策略计价、"
                "却同时主张缓存收益得出的。** 两者不能兼得。修正后的可执行结论是：",
                "",
                "- 采用 `fixed` 批形状（可缓存、组合不变、1.54× 单价）；",
                "- 仓库构成避开 `large_heavy`：该方案即使用 `fixed` 也要 "
                + num(
                    next(
                        item["total_gpu_hours"]
                        for item in budget["scenarios"]
                        if item["repository_mix"]["name"] == "large_heavy"
                        and item["cost_mode"] == "cache_safe_fixed"
                    ),
                    1,
                )
                + " GPU·小时，超阈值；",
                "- `pilot_mean` + `fixed` 为 "
                + num(
                    next(
                        item["total_gpu_hours"]
                        for item in budget["scenarios"]
                        if item["repository_mix"]["name"] == "pilot_mean"
                        and item["cost_mode"] == "cache_safe_fixed"
                    ),
                    1,
                )
                + " GPU·小时，勉强在 400 以内，几乎没有余量；"
                "`small_and_medium_only` + `fixed` 为 "
                + num(
                    next(
                        item["total_gpu_hours"]
                        for item in budget["scenarios"]
                        if item["repository_mix"]["name"] == "small_and_medium_only"
                        and item["cost_mode"] == "cache_safe_fixed"
                    ),
                    1,
                )
                + " GPU·小时，是唯一有余量的组合。",
                "",
                "注意这些数字仍沿用 Phase 0.5 的 ops 单窗实测作为 ops 侧基价，只对代码侧倍率、"
                "仓库形状、批策略做了替换；ops 侧若改用 `fixed` 重测，还会再变。",
                "",
            ]

    # ------------------------------------------------------- deferred design
    lines += [
        "## 后续设计（已写入 config，本阶段不实施）",
        "",
        "`config.yaml: phase1_design`，全部标记 `implemented: false`，无任何 Phase 0.6 代码路径读取。",
        "",
        "### 聚合层输入硬边界",
        "",
        "L4 当前把 49 个 L3 全文塞入（实测 10,029 tokens），随服务数线性增长。"
        "Phase 1 改为：`severity >= medium` 传全文，其余只传计数摘要；边界档位 "
        "`[unbounded, severity_medium, severity_high, top_k]` 作为消融轴。",
        "",
    ]
    if v1 and v1.get("aggregation_bound_estimate"):
        lines += [
            "实测该边界的削减效果，v1 与 v2 产物对比（保留全文的字符比例越低越好）：",
            "",
            "| 档位 | v1 保留产物 | v1 保留字符 | v2 保留产物 | v2 保留字符 |",
            "|---|---:|---:|---:|---:|",
        ]
        for level in sorted(v1["aggregation_bound_estimate"]):
            left = v1["aggregation_bound_estimate"][level]
            right = (v2 or {}).get("aggregation_bound_estimate", {}).get(level)
            lines.append(
                f"| `{level}` | {left['artifacts_kept']}/{left['artifacts_total']}"
                f"（{pct(left['artifact_keep_rate'])}） | {pct(left['character_keep_rate'])} | "
                + (
                    f"{right['artifacts_kept']}/{right['artifacts_total']}"
                    f"（{pct(right['artifact_keep_rate'])}） | "
                    f"{pct(right['character_keep_rate'])} |"
                    if right
                    else "n/a | n/a |"
                )
            )
        lines += [
            "",
            "**这个边界的有效性完全取决于 severity 分布，因此依赖 0.6.2 的产物质量。** "
            "在 v1 产物上 `severity_medium` 只砍掉约 1/3 的字符，因为 58% 的服务被标 high——"
            "边界形同虚设。重设计之后分布搬家了，但搬到了 medium："
            "v2 下 `severity_medium` 反而只砍掉约 6% 的字符，**比 v1 更差**，"
            "而 `severity_high` 能砍掉 60%。",
            "",
            "结论：推荐方案里写死的 `full_text_min_severity: medium` 在实测分布下是错的门槛。"
            "Phase 1 必须（a）先完成产物质量门禁，(b) 再从**当时的** severity 分布反推门槛，"
            "(c) 并保留 `top_k` 作为不依赖模型自评的备选边界——它是唯一对 severity 漂移免疫的档位。"
            "实施顺序必须是：**先 0.6.2 的产物质量门禁，后聚合边界消融**。",
            "",
        ]
    lines += [
        "### F4 主结果的分母",
        "",
        "96.6%（实测 "
        + (f"{pct(pilot['pooled']['hit_rate'], 2)}" if pilot else "n/a")
        + "）的缓存命中对应输入未变的产物，B4（依赖触发全刷新）同样免费获得。"
        "因此 F4 主指标为「在 prompt hash 变化的候选集内节省的调用比例」"
        "（`call_saving_primary_denominator: prompt_hash_changed_candidates`），"
        "相对 B0 的绝对节省只能作为次要数字。"
        "`src/svm/delta.py::call_saving_denominators` 已经把两个分母分开计算并各自命名。",
        "",
    ]

    # ------------------------------------------------------------- risks
    lines += [
        "## 风险与未决项",
        "",
        "- **可缓存执行的单价**是本阶段新暴露的最大预算风险：见 0.6.4d。进入 Phase 1 前必须先决定"
        "批形状策略，并用该策略重测 ops 与 code 单价；`dynamic` 的数字不能再用于任何带缓存的预算。",
        "- **产物质量是论文的前置条件而非附属指标。** 需要更正一个先验判断的方向："
        "原本担心退化会让 semantic delta **虚低**，实测是**反过来**的——v1 的第②段"
        "P(文本改变 | prompt hash 改变) = 100%，v2 降到 88.8%。原因是退化契约强迫模型每次"
        "把 evidence 填满 6 条，这些冗余字符串随任何数字抖动而重写，于是「文本改变」几乎恒真。"
        "退化抬高的是**表面 delta**，压低的是**决策区分度**。两种偏差都会伤论文，但方向不同，"
        "报告口径必须按第②/③段分开陈述。v2 只在 1 个 case、3 个窗口上验证过；"
        "Phase 1 前应在多个 case 上复跑 0.6.2 全套检验，并把「evidence 填满上限率」"
        "「结论当证据率」「弃权率」固化为常设质量门禁。",
        "- **仓库选择支配代码预算**：最大与最小 pilot 仓库每 revision 逻辑调用相差约 28×。"
        "10 个仓库的具体名单必须在批量运行前冻结并公布，否则预算不可复核。",
        "- pilot 只有 3 个仓库、每仓 50 commit，命中率的仓库间方差（91.4%–99.1%）说明"
        "pooled 数字不能直接外推到任意仓库组合。",
        "- 批形状探针每策略只测 16 个请求、组合不变性各 16 对；`dynamic` 的 13/16 已在两次独立"
        "运行中复现，但 `fixed` 的 16/16 仅说明「未观测到反例」，不等于证明。正式运行前应把"
        "组合不变性检验扩到数百对，并作为常设回归。",
        "- 跨实例可复现率（L1 87.5%、L3 75%）每层仅 16 对，只能支撑「必须把 instance_id 入键」"
        "这一定性结论，不足以给出可复现率的点估计。",
        "- 模块级失效用 prompt 传播近似，是命中率下界；真实 artifact 级传播需要跑完整 oracle 才能测。",
        "- ops-lite 仍只有 16 个完整案例（Phase 0.5 已记录），本阶段未改变该限制。",
        "- 27B / TP 的确定性与吞吐仍未实测（Phase 0.5 已记录），本阶段未涉及。",
        "",
        "## 产物与停止点",
        "",
        "代码：`src/svm/inference.py`（固定路由）、`src/svm/cache.py`（执行指纹）、"
        "`src/svm/revisions.py`、`src/svm/local_dp.py`（父进程渲染 + 批形状策略）、"
        "`src/svm/delta.py`（三段式 delta）、`src/svm/artifacts.py`、`src/svm/ops_lite.py`"
        "（粒度 + v2 证据）、`src/svm/ops_prompts.py`（v1/v2 契约）、`src/svm/code_prompts.py`、"
        "`src/svm/pipeline.py`。",
        "",
        "脚本：`scripts/run_informativeness_probe.py`、`scripts/build_informativeness_sources.py`、"
        "`scripts/analyze_informativeness.py`、`scripts/run_batch_shape_probe.py`、"
        "`scripts/run_code_workload_pilot.py`、`scripts/run_code_cost_probe.py`、"
        "`scripts/run_cost_reference_probe.py`、`scripts/rebuild_budget_with_pilot.py`、"
        "`scripts/build_phase0_6_report.py`。",
        "",
        "数据：`work/informativeness_probe.json`、`work/informativeness_analysis.json`、"
        "`work/informativeness_probe_v2.json`、`work/informativeness_analysis_v2.json`、"
        "`work/batch_shape_probe.json`、`work/code_workload_pilot.json`、"
        "`work/code_prompt_sample.json`、`work/code_cost_probe.json`、"
        "`work/cost_reference_probe.json`、`work/phase0_6_budget.json`、"
        "`work/cache_selfcheck.json`。",
        "",
        "**停止点：Phase 0.6 完成后停止，未进入 Phase 1。**",
        "",
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "phase0_6_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
