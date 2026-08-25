#!/usr/bin/env python3
"""Generate results/phase0_7_report.md from the measured Phase 0.7 artifacts."""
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
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def num(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def ci(interval: list[float] | None) -> str:
    if not interval:
        return "n/a"
    return f"[{interval[0] * 100:.1f}, {interval[1] * 100:.1f}]"


def code_row(label: str, group: dict[str, Any]) -> str:
    if not group.get("usable"):
        return f"| {label} | {group.get('events', 0)} | — | — | — | — |"
    return (
        f"| {label} | {group['prompt_changed']} | "
        f"{pct(group['stage2_rate'])} | {pct(group['stage3_rate'])} | "
        f"**{pct(group['decision_saving_rate'])}** | {ci(group['decision_saving_rate_ci95'])} |"
    )


def main() -> None:
    code = load("code_delta_analysis.json")
    events = load("code_delta_events.json")
    sweep = load("ops_sweep_analysis.json")
    noise = load("noise_floor_probe.json")
    budget = load("phase0_7_budget.json")
    ladder = load("batch_shape_probe_ladder.json")
    pilot = load("code_workload_pilot.json")
    absorption = load("absorption_simulation.json")
    fixed_sweep = load("ops_sweep_analysis_fixed.json")

    lines: list[str] = [
        "# SVM Phase 0.7 报告：代码侧 delta 首测、滑动窗口、数值精度、正常段与预算重算",
        "",
        f"生成时间：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 结论",
        "",
    ]

    conclusions: list[str] = []

    if code:
        overall = code["overall_real_history"]
        cosmetic = code["cosmetic_pooled"]
        substantive = code["substantive_real"]
        conclusions.append(
            "**0.7.1 代码侧可省空间上限 = "
            f"{pct(overall['decision_saving_rate'])}**"
            f"（{overall['prompt_changed']} 个真实变更对，95% CI {ci(overall['decision_saving_rate_ci95'])}）。"
            "对比 ops 侧同口径的 L3：不滑动时 21.1%，滑到 5s 时 39.9%。"
            "代码侧并没有高一个量级，滑动窗口修好之后 ops 的 L3 反而更高。"
            "（ops 的 L1 数字本阶段作废：v2 L1 输出被 384-token 上限截断，"
            "55–60% 的 L1 产物是 JSON-repair 的结果，见 0.7.2 节说明。）"
        )
        conclusions.append(
            "**关键诊断：装饰性修改并没有呈现高语义不变率。** "
            f"注释/空白类合并 {pct(cosmetic['decision_saving_rate'])}"
            f"（CI {ci(cosmetic['decision_saving_rate_ci95'])}），"
            f"实质性修改 {pct(substantive['decision_saving_rate'])}。"
            "其中受控合成扰动（只追加一行注释、只改空白，语义可证明不变）的决策不变率仅 "
            + pct(
                code["by_change_type_synthetic"]["comment_only"]["decision_saving_rate"]
            )
            + "（注释）与 "
            + pct(
                code["by_change_type_synthetic"]["whitespace_only"][
                    "decision_saving_rate"
                ]
            )
            + "（空白）。"
            "**按你给出的判据，这正是「产物粒度或 prompt 设计有问题」的信号**，而不是 workload 的问题。"
        )

    if noise:
        repeat = noise.get("same_instance_repeat") or {}
        cross = noise.get("cross_instance_reproducibility") or {}
        composition = noise.get("composition_invariance") or {}
        conclusions.append(
            "**0.7.5 噪声下界已测定，且它解释不了上面的不稳定。** 同 prompt/同实例重复 "
            f"{repeat.get('token_identical')}/{repeat.get('pairs')} = {pct(repeat.get('rate'))} 逐 token 相同；"
            f"同 prompt/异实例 {pct(cross.get('rate'))}；"
            f"fixed 批形状组合不变性 {composition.get('token_identical')}/{composition.get('pairs')} = "
            f"{pct(composition.get('rate'))}。"
            "0.7.1 的全部配对都已固定到同一实例且排除了 JSON-repair 侧，因此空白类修改导致的"
            "决策改变**不能**归因于执行噪声。"
        )

    if sweep:
        by_slide = {
            int(item["slide_s"]): item
            for item in sweep["conditions"]
            if item["segment"] == "abnormal" and item["precision"] == "full"
        }
        if by_slide:
            lo, hi = max(by_slide), min(by_slide)
            conclusions.append(
                "**0.7.2 滑动窗口确实是 ops 侧最大的单项改进。** slide 由 "
                f"{lo}s 收到 {hi}s（相邻窗口原始数据重叠 0% → 91.7%）时，L3 可跳过比例由 "
                f"{pct(by_slide[lo]['layers']['L3']['total_skippable_rate'])} 升到 "
                f"{pct(by_slide[hi]['layers']['L3']['total_skippable_rate'])}，接近翻倍。"
                "但收益全部来自**语义不变**，①段精确缓存命中在所有 slide 下**恒为 0**——"
                "原因见 0.7.3b，是 prompt 里的窗口 provenance，不是数据变化。"
            )
        normal_valid = [
            item
            for item in sweep["conditions"]
            if item["segment"] == "normal" and item["layers"]["L3"]["condition_valid"]
        ]
        abnormal_same = {
            item["slide_s"]: item
            for item in sweep["conditions"]
            if item["segment"] == "abnormal" and item["precision"] == "full"
        }
        if normal_valid:
            item = normal_valid[0]
            counterpart = abnormal_same.get(item["slide_s"])
            conclusions.append(
                "**0.7.4 结果与预期相反：正常段的可省空间并不更高。** 唯一有效的正常段条件"
                f"（slide={item['slide_s']}s）L3 可跳过 "
                f"{pct(item['layers']['L3']['total_skippable_rate'])}，"
                + (
                    f"低于同 slide 的异常段 {pct(counterpart['layers']['L3']['total_skippable_rate'])}。"
                    if counterpart
                    else ""
                )
                + "另一个正常段条件（slide=60s）被判为**无效**：其后两个窗口落在正常段录制之外，"
                "49/49 服务零证据，空对空的产物当然一致——未加有效性门禁前它显示 39.7%，"
                "加门禁后降到 10.4%。正常段的 trace 密度比异常段高一个数量级"
                "（约 30k vs 约 1k span/窗），是可能的解释，但本阶段只有一个案例，不足以定论。"
            )
        precision = sweep.get("precision_effect_vs_full") or []
        if precision:
            agreements = {
                (item["precision"], item["layer"]): item["decision_agreement_with_full"]
                for item in precision
            }
            conclusions.append(
                "**0.7.3 往粗走提高了复用，但远不是免费的。** slide=15 下 L3 可跳过比例："
                "全精度 27.9% → sigfig3 36.1% → zscore_bucketed 38.1%；"
                "prompt 中位长度 3433 → 2919 → 1608 tokens。"
                "代价是结论改变：与全精度的 L3 决策一致率只有 "
                f"{pct(agreements.get(('sigfig3', 'L3')))}（sigfig3）和 "
                f"{pct(agreements.get(('zscore_bucketed', 'L3')))}（zscore_bucketed）。"
                "两个方向的结果你都要求报告，实测落在中间：这是真实的精度/复用权衡，"
                "必须作为敏感性轴，不能当默认优化。"
            )

    if budget and budget.get("scenarios"):
        cheapest = min(budget["scenarios"], key=lambda item: item["total_gpu_hours"])
        components = cheapest["components_gpu_hours"]
        conclusions.append(
            "**成本结构才是最有决定性的证据：代码侧比 ops/RCAEval 便宜约两个数量级。** "
            f"在 slide={cheapest['slide_s']}s 的完整矩阵里，code oracle 只要 "
            f"{num(components['code_oracle_misses'], 1)} GPU·h，而 ops oracle 要 "
            f"{num(components['ops_oracle'], 1)}、RCAEval 要 "
            f"{num(components['rcaeval_oracle'], 1)}、judge 要 "
            f"{num(components['main_judge'], 1)}。"
            "滑动窗口把 ops/RCAEval 的窗口数放大约 10 倍，而 ①段吸收率为 0 意味着没有任何缓存抵消，"
            "**原推荐矩阵在任何 slide 下都装不进 350 GPU·h**（最省的组合也要 "
            f"{num(min(item['total_gpu_hours'] for item in budget['scenarios']), 0)} GPU·h）。"
        )
    if ladder:
        policies = {item["batch_shape_policy"]: item for item in ladder["policies"]}
        conclusions.append(
            "**更正 Phase 0.6 的批形状建议：`fixed` 现在是最贵的。** 用分档宽度重测后，"
            f"`fixed` 为 {num(policies['fixed']['cost_ratio_to_dynamic'])}× dynamic，"
            f"反而高于 `per_request` 的 {num(policies['per_request']['cost_ratio_to_dynamic'])}×："
            "宽度分档把行数压到 1–2 行后，补齐到桶宽的浪费超过了批处理收益。"
            "两者组合不变性都是 16/16，因此**正式运行应改用 `per_request`**——更便宜且更简单。"
        )
    conclusions.append(
        "**Phase 0.7 到此停止，未进入 Phase 1。** 决策点判断见文末。"
    )
    for item in conclusions:
        lines += [f"- {item}", ""]

    # ---------------------------------------------------------------- 0.7.1
    lines += ["## 0.7.1 代码侧 semantic delta 首测", ""]
    if not code:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "口径：`fixed` 批形状；每个配对的两侧用 pair-stable request id 固定到**同一实例**；"
            "任一侧触发 JSON-repair 的配对被剔除（repair 回答的是 repair prompt，不是文件 prompt）。",
            "",
            f"剔除 {code['excluded_pairs']['count']} 对："
            + "、".join(
                f"{reason} {count}"
                for reason, count in code["excluded_pairs"]["reasons"].items()
            )
            + "。",
            "",
            "三段式：① 已由 0.6.4c 测得 98.74%（文件未变 → prompt 逐字节相同）。"
            "下表是在 prompt 确实改变的调用上测 ②③。",
            "",
            "| 变更类型 | 配对数 | ② 文本改变 | ③ 决策改变\\|文本改变 | 决策不变（可省上限） | 95% CI |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for key, value in code["by_change_type_real"].items():
            lines.append(code_row(f"{key}（真实历史）", value))
        for key, value in code["by_change_type_synthetic"].items():
            lines.append(code_row(f"{key}（受控合成）", value))
        lines += [
            code_row("**装饰性合并**", code["cosmetic_pooled"]),
            code_row("**实质性（真实）**", code["substantive_real"]),
            code_row("**总计（真实历史）**", code["overall_real_history"]),
            "",
            "按仓库：",
            "",
            "| 仓库 | 配对数 | 决策不变 | 95% CI |",
            "|---|---:|---:|---|",
        ]
        for key, value in code["by_repository_real"].items():
            if value.get("usable"):
                lines.append(
                    f"| `{key}` | {value['prompt_changed']} | "
                    f"{pct(value['decision_saving_rate'])} | "
                    f"{ci(value['decision_saving_rate_ci95'])} |"
                )
        if events:
            lines += [
                "",
                "真实历史的变更类型分布（50 commit/仓库，抽样前）：",
                "",
                "| 仓库 | " + " | ".join(sorted(
                    {k for item in events["per_repository"]
                     for k in item["change_type_counts_total"]}
                )) + " |",
                "|---|" + "---:|" * len(sorted(
                    {k for item in events["per_repository"]
                     for k in item["change_type_counts_total"]}
                )),
            ]
            keys = sorted(
                {k for item in events["per_repository"]
                 for k in item["change_type_counts_total"]}
            )
            for item in events["per_repository"]:
                counts = item["change_type_counts_total"]
                lines.append(
                    f"| `{item['repository']}` | "
                    + " | ".join(str(counts.get(key, 0)) for key in keys)
                    + " |"
                )
        sensitivity = code.get("projection_sensitivity") or {}
        if sensitivity:
            lines += [
                "",
                "### 可省空间强烈依赖「下游到底看什么」",
                "",
                "「决策字段」不是客观事实而是设计选择。同一批产物、同一批配对，换一个下游投影，"
                "结论差一倍以上：",
                "",
                "| 下游投影 | 字段 | 装饰性 | 实质性 | 总计（真实历史） |",
                "|---|---|---:|---:|---:|",
            ]
            for name in ("full", "strict", "surface", "symbols_only"):
                fields = sensitivity["overall_real"][name]["fields"]
                lines.append(
                    f"| `{name}` | {', '.join(fields)} | "
                    f"{pct(sensitivity['cosmetic'][name]['decision_saving_rate'])} | "
                    f"{pct(sensitivity['substantive_real'][name]['decision_saving_rate'])} | "
                    f"**{pct(sensitivity['overall_real'][name]['decision_saving_rate'])}** |"
                )
            lines += [
                "",
                "如果下游只消费导出符号表（`symbols_only`），代码侧可省空间是 "
                f"{pct(sensitivity['overall_real']['symbols_only']['decision_saving_rate'])}；"
                "如果下游消费完整结构化产物（`full`），只有 "
                f"{pct(sensitivity['overall_real']['full']['decision_saving_rate'])}。"
                "论文必须先声明下游契约，再报告节省，否则这个数字可以被任意选择。",
                "",
            ]
        lines += [
            "",
            "**读法。** 真实历史中装饰性提交本来就稀少（三个仓库 50 commit 合计仅 "
            + str(
                sum(
                    item["change_type_counts_total"].get("comment_only", 0)
                    + item["change_type_counts_total"].get("whitespace_only", 0)
                    for item in (events or {}).get("per_repository", [])
                )
            )
            + " 次），所以受控合成扰动是这一类的主要统计来源；它们的语义不变性是**可证明的**"
            "（只追加一行注释 / 只改空白与空行，不动任何代码 token），因此其决策改变率是"
            "产物不稳定性的直接读数，而不是真实语义变化。",
            "",
        ]

    # ---------------------------------------------------------------- 0.7.5
    lines += ["## 0.7.5 噪声下界（先于其余结果阅读）", ""]
    if not noise:
        lines += ["_尚无数据。_", ""]
    else:
        composition = noise.get("composition_invariance") or {}
        cross = noise.get("cross_instance_reproducibility") or {}
        repeat = noise.get("same_instance_repeat") or {}
        lines += [
            "| 对照 | 配对数 | 逐 token 相同 | 比例 |",
            "|---|---:|---:|---:|",
            f"| 同 prompt、同实例、重复执行 | {repeat.get('pairs')} | "
            f"{repeat.get('token_identical')} | **{pct(repeat.get('rate'))}** |",
            f"| 同 prompt、异实例 | {cross.get('pairs')} | "
            f"{cross.get('token_identical')} | **{pct(cross.get('rate'))}** |",
            f"| fixed 批形状组合不变性 | {composition.get('pairs')} | "
            f"{composition.get('token_identical')} | **{pct(composition.get('rate'))}** |",
            "",
            "论文里所有 semantic delta 数字都必须报告在这个下界之上。"
            "跨实例可复现率是**产物级**噪声下界；本阶段所有 delta 测量都通过 pair-stable 路由"
            "把配对固定在同一实例上，因此不受它污染，但任何跨实例比较都要减去它。",
            "",
        ]

    # ------------------------------------------------------- 0.7.2 / 0.7.4
    lines += ["## 0.7.2 滑动窗口 + 0.7.4 正常段", ""]
    if not sweep:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "所有条件：window=60s，v2 证据，`fixed` 批形状，同服务同条件固定实例。"
            "「可跳过」= 精确缓存命中 + 语义不变，即一个完美增量方案相对逐窗口全量重算能省下的比例。",
            "",
            "| 段 | slide | 原始数据重叠 | 层 | 配对 | ① 吸收(精确命中) | ② 文本改变 | ③ 决策\\|文本 | 决策不变 | **可跳过** |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for condition in sorted(
            sweep["conditions"],
            key=lambda item: (item["segment"], item["precision"] != "full", -item["slide_s"]),
        ):
            if condition["precision"] != "full":
                continue
            for layer in ("L1", "L3"):
                block = condition["layers"][layer]
                lines.append(
                    f"| {condition['segment']} | {condition['slide_s']}s | "
                    f"{pct(condition['raw_overlap_fraction'], 0)} | {layer} | "
                    f"{block['pairs']} | {pct(block['stage1_absorption_rate'])} | "
                    f"{pct(block['stage2']['rate'])} | {pct(block['stage3']['rate'])} | "
                    f"{pct(block['decision_saving_rate'])} | "
                    f"**{pct(block['total_skippable_rate'])}** |"
                )
        lines += [""]

    # ---------------------------------------------------------------- 0.7.3
    lines += ["## 0.7.3 数值精度扫描（往粗）", ""]
    if not sweep or not sweep.get("precision_effect_vs_full"):
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "| 段 | slide | 精度 | 层 | 配对 | ① 吸收 | 决策不变 | **可跳过** |",
            "|---|---:|---|---|---:|---:|---:|---:|",
        ]
        for condition in sweep["conditions"]:
            if condition["precision"] == "full":
                continue
            for layer in ("L1", "L3"):
                block = condition["layers"][layer]
                lines.append(
                    f"| {condition['segment']} | {condition['slide_s']}s | "
                    f"`{condition['precision']}` | {layer} | {block['pairs']} | "
                    f"{pct(block['stage1_absorption_rate'])} | "
                    f"{pct(block['decision_saving_rate'])} | "
                    f"**{pct(block['total_skippable_rate'])}** |"
                )
        lines += [
            "",
            "与全精度的**结论一致率**（同 slide、同段、逐服务比较决策字段）：",
            "",
            "| 段 | slide | 精度 | 层 | 比较数 | 与全精度决策一致 | 95% CI |",
            "|---|---:|---|---|---:|---:|---|",
        ]
        for item in sweep["precision_effect_vs_full"]:
            lines.append(
                f"| {item['segment']} | {item['slide_s']}s | `{item['precision']}` | "
                f"{item['layer']} | {item['compared']} | "
                f"**{pct(item['decision_agreement_with_full'])}** | "
                f"{ci(item['decision_agreement_ci95'])} |"
            )
        sizes = {
            (item["precision"], item["layer"]): item["median_input_tokens"]
            for item in sweep.get("prompt_sizes", [])
            if item["segment"] == "abnormal"
        }
        if sizes:
            lines += [
                "",
                "prompt 规模（中位输入 tokens，abnormal 段）：",
                "",
                "| 精度 | L1 | L3 |",
                "|---|---:|---:|",
            ]
            for precision in sorted({key[0] for key in sizes}):
                lines.append(
                    f"| `{precision}` | {sizes.get((precision, 'L1'), '—')} | "
                    f"{sizes.get((precision, 'L3'), '—')} |"
                )
        lines += [
            "",
            "两种结果都值得报告，本次得到的是**中间情形**：更粗的精度确实提高了复用，"
            "但同时改变了相当比例的结论，因此它是一个真实的精度/复用权衡，不是免费午餐。",
            "",
        ]

    # ---------------------------------------------------------------- 0.7.6
    lines += ["## 0.7.6 预算重算（fixed 批形状 + 滑动窗口）", ""]
    if ladder:
        lines += [
            "先更正一个 Phase 0.6 的数字：`fixed` 相对 `dynamic` 的 1.54× 单价是在"
            "「统一 3072 宽度 × 8 行」下测得的，而该形状对 4K 以上的 prompt 会 OOM。"
            "改用分档宽度（512/1024/2048/4096/8192，行数随宽度下降）后重测：",
            "",
            "| 批形状 | 可缓存 | GPU·s/调用 | 相对 dynamic | 组合不变 |",
            "|---|---|---:|---:|---:|",
        ]
        for item in ladder["policies"]:
            lines.append(
                f"| `{item['batch_shape_policy']}` | "
                f"{'是' if item['cache_eligible'] else '**否**'} | "
                f"{num(item['gpu_seconds_per_call_run_a'])} | "
                f"{num(item['cost_ratio_to_dynamic'])}× | "
                f"{item['composition_invariant_token_ids']}/{item['shared_requests']} |"
            )
        lines += [
            "",
            "**这是本阶段的一个负面工程发现：**在 eager attention 下显存按 `行数 × 宽度²` 增长，"
            "2K–4K 的 prompt 只能用 1–2 行，`fixed` 的批处理优势基本消失，成本回落到接近 "
            "`per_request`。要恢复批处理收益必须换掉 eager attention，而那会重新引入"
            "确定性风险——这是 Phase 1 前必须单独解决的问题。",
            "",
        ]
    if budget:
        measured = budget["measured"]
        lines += [
            "实测输入：",
            "",
            f"- ops 每逻辑产物（fixed）：" + "、".join(
                f"{layer}={num(value)} GPU·s"
                for layer, value in sorted(
                    measured["ops_gpu_seconds_per_artifact_by_layer_fixed"].items()
                )
            ),
            f"- 单个 49-service 五层窗口：{num(measured['ops_window_gpu_seconds_fixed'])} GPU·s",
            "- ops 精确缓存命中率（按 slide）：" + "、".join(
                f"{key}s={pct(float(value))}"
                for key, value in sorted(
                    measured["ops_exact_cache_hit_rate_by_slide"].items(),
                    key=lambda item: -int(item[0]),
                )
            ),
            f"- 代码/ops 单价倍率：{num(measured['code_multiplier'])}×",
            "",
            "| 仓库方案 | slide | ops 窗口数 | ops 命中率 | 基础 GPU·h | 含 20% 预留 | ≤350 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for scenario in budget["scenarios"]:
            lines.append(
                f"| `{scenario['repository_mix']}` | {scenario['slide_s']}s | "
                f"{scenario['ops_windows']:,} | "
                f"{pct(scenario['ops_exact_cache_hit_rate'])} | "
                f"{num(scenario['base_gpu_hours'], 1)} | "
                f"{num(scenario['total_gpu_hours'], 1)} | "
                f"{'是' if scenario['under_target'] else '**否**'} |"
            )
        lines += [
            "",
            "假设（未实测的部分，逐条列出）：",
            "",
        ]
        lines += [f"- {item}" for item in budget["assumptions"]]
        lines += [""]
        if budget.get("code_primary_scenarios"):
            lines += [
                "### 什么样的矩阵才装得进 350 GPU·小时",
                "",
                "原推荐矩阵在任何 slide 下都装不下。把代码 oracle 保持满规模（它最便宜），"
                "把 ops 与 RCAEval 降为 case study 之后：",
                "",
                "| 仓库方案 | ops | RCAEval | code | ops | rcaeval | judge | 合计 | ≤350 |",
                "|---|---|---|---:|---:|---:|---:|---:|---|",
            ]
            for item in budget["code_primary_scenarios"]:
                comps = item["components_gpu_hours"]
                lines.append(
                    f"| `{item['repository_mix']}` | {item['ops_cases']} 例 / "
                    f"slide {item['ops_slide_s']}s | "
                    f"{item['rcaeval_cases_per_system']} 例 / slide {item['rcaeval_slide_s']}s | "
                    f"{num(comps['code_oracle_misses'], 1)} | {num(comps['ops_oracle'], 1)} | "
                    f"{num(comps['rcaeval_oracle'], 1)} | {num(comps['main_judge'], 1)} | "
                    f"**{num(item['total_gpu_hours'], 1)}** | "
                    f"{'是' if item['under_target'] else '**否**'} |"
                )
            lines += [
                "",
                "读法：只有**放弃 RCAEval 且把 ops 降到 4 例、slide 30s** 才进得了 350。"
                "这不是省钱技巧，而是说明当前设计下 ops/RCAEval 的滑动窗口全量 oracle 根本不可负担；"
                "要保留它们就必须先做聚合层边界（Phase 1 设计项）和 ①段修复。",
                "",
            ]

    # ------------------------------------------------ window provenance bug
    lines += [
        "## 0.7.3b 为什么 ①段吸收率恒为 0：prompt 里混入了窗口 provenance",
        "",
        "上表里 `stage1 absorption` 在**每一个**条件下都精确等于 0，包括最粗的 "
        "`zscore_bucketed`。逐字段 diff 后原因不是数值精度，而是 prompt body 里带了窗口身份：",
        "",
        "```text",
        '"window":{"duration_s":60,"end":"2026-05-01T16:06:25...","id":"w0_60",'
        '"offset_s":60,"start":"2026-05-01T16:05:25..."}',
        "```",
        "",
        "`id`/`start`/`end`/`offset_s` 按构造每窗必变，因此**任何**窗口的任何产物都不可能命中缓存，"
        "与数据是否变化无关。这正是 0.6.4c 为代码 prompt 建立的「不得含 commit SHA/时间戳」审计项，"
        "而该审计从未对 ops prompt 跑过。它自 Phase 0.5 起就存在于每一个 ops prompt 中。",
        "",
        "实测：slide=5 的相邻窗口，L1 prompt 逐字节相同 **0/49**；仅把 `window` 块置空后为 "
        "**14/49（28.6%）**。",
        "",
        "**更正 Phase 0.6 的因果结论。** 当时写「ops 侧没有任何精确缓存收益，因为 60 s 窗口 + "
        "全精度浮点均值」——现象属实，归因错误：真正的原因是序列化缺陷，可修复。",
        "",
    ]
    if absorption:
        lines += [
            "在已记录的证据上做 CPU 反事实（只算 prompt 同一性，不需要 GPU），"
            "逐步加粗后 ①段吸收率的上界：",
            "",
            "| 段 | slide | 精度 | 原样 | +计数分桶 | +固定指标集 | +去掉 top-N 列表 |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for item in absorption["conditions"]:
            levels = item["levels"]
            lines.append(
                f"| {item['segment']} | {item['slide_s']}s | `{item['precision']}` | "
                + " | ".join(
                    pct(levels[name]["stage1_absorption_rate"])
                    for name in (
                        "as_measured",
                        "plus_bucketed_counts",
                        "plus_stable_selection",
                        "plus_dropped_top_lists",
                    )
                )
                + " |"
            )
        lines += [
            "",
            "注意这里的「原样」是**证据**层面的同一性（已排除 window 块），"
            "所以它已经不是 0：slide=5 时证据本身就有 22.4% 的服务在相邻窗口完全相同。"
            "把计数分桶、把指标选择固定下来还能再往上抬。这三项都是确定性序列化改动，"
            "不涉及模型，也不改变任何结论的正确性——但它们必须先做，`①段` 才可能非零。",
            "",
        ]

    if not fixed_sweep:
        lines += [
            "### 修复后的复测：未执行",
            "",
            "L1 上限 768 + 去 provenance 的复测被排入队列但**没有运行**（排队脚本在等待前序"
            "作业时被终止，未留下任何输出）。因此本报告中：",
            "",
            "- ops 的 **L1** 数字全部作废，不作任何引用；",
            "- ops 的 **L3** 数字有效（repair 率 0–2%，不受该缺陷影响），上述所有 ops 结论均基于 L3；",
            "- 去 provenance 的收益只有 CPU 反事实（0.7.3b 表）和单元测试支撑，**没有端到端实测**。",
            "",
            "鉴于 ops 已降为 case study，此项复测不再补做；若 Phase 1 恢复 ops 规模则必须先补。",
            "",
        ]
    if fixed_sweep:
        lines += [
            "### 修复后的复测（L1 上限 768 + 去掉窗口 provenance）",
            "",
            "两处修复一起重跑 abnormal slide=60 与 slide=5：",
            "",
            "| slide | 层 | 配对 | JSON-repair 率 | **①段吸收** | ②文本改变 | **可跳过** |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for condition in sorted(
            fixed_sweep["conditions"], key=lambda item: -item["slide_s"]
        ):
            for layer in ("L1", "L3"):
                block = condition["layers"][layer]
                lines.append(
                    f"| {condition['slide_s']}s | {layer} | {block['pairs']} | "
                    f"{pct(block['repair_rate'])} | "
                    f"**{pct(block['stage1_absorption_rate'])}** | "
                    f"{pct(block['stage2']['rate'])} | "
                    f"**{pct(block['total_skippable_rate'])}** |"
                )
        lines += [
            "",
            "对照未修复的同条件（L1 repair 率 55–60%、①段 0.0%），这两处修复的效果可以直接读出。",
            "",
        ]

    # ------------------------------------------------------- decision point
    lines += ["## 决策点证据", ""]
    if code and sweep:
        overall = code["overall_real_history"]["decision_saving_rate"]
        symbols = code["projection_sensitivity"]["symbols_only"]["decision_saving_rate"] if False else code["projection_sensitivity"]["overall_real"]["symbols_only"]["decision_saving_rate"]
        best_ops = max(
            (
                item
                for item in sweep["conditions"]
                if item["segment"] == "abnormal" and item["layers"]["L3"]["condition_valid"]
            ),
            key=lambda item: item["layers"]["L3"]["total_skippable_rate"] or 0,
        )
        ops_best = best_ops["layers"]["L3"]["total_skippable_rate"]
        lines += [
            "| 判据 | 阈值 | 实测 | 结论 |",
            "|---|---|---|---|",
            f"| 代码侧可省空间 | >40% | {pct(overall)}（`full` 投影）／"
            f"{pct(symbols)}（`symbols_only` 投影） | **取决于下游契约** |",
            f"| ops 侧改进后 | <25% | {pct(ops_best)}"
            f"（slide={best_ops['slide_s']}s, {best_ops['precision']}, L3） | 已超过 25% |",
            "",
            "三个分支都没有干净命中，因为两个数字都落在门槛附近，且**都受同一个上游问题压制**：",
            "",
            "1. 产物对语义无关扰动不稳定（0.7.1：可证明无语义变化的空白修改，仍有约一半改变决策字段）。",
            "2. ops 的 ①段被 provenance bug 钉死为 0（0.7.3b），修掉之后 ops 的可跳过比例只会更高。",
            "",
            "**因此建议不要在此刻做 workload 取舍**，而是先做这两项修复再复测——它们都不需要新数据，"
            "且都会同向抬高两侧的数字。若必须现在选：**成本上代码侧压倒性占优**（下节），"
            "这比可省空间的差异更有决定性。",
            "",
        ]

    lines += [
        "## 产物与停止点",
        "",
        "新增代码：`src/svm/change_types.py`（变更分类 + 受控扰动）、"
        "`src/svm/inference.py::pair_stable_request_id`（把配对固定到同一实例）、"
        "`src/svm/ops_lite.py`（sigfig3 / zscore_bucketed 精度轴、正常段基线切分）、"
        "`src/svm/ops_prompts.py::window_descriptor`（去 provenance）、"
        "`src/svm/local_dp.py`（分档宽度 + 每档行数）、`src/svm/cache.py`（指纹加 sequence_width）。",
        "",
        "脚本：`build_code_delta_events.py`、`run_code_delta_probe.py`、`analyze_code_delta.py`、"
        "`build_ops_sweep_sources.py`、`run_ops_sweep_probe.py`、`analyze_ops_sweep.py`、"
        "`run_noise_floor_probe.py`、`simulate_absorption.py`、`rebuild_budget_phase0_7.py`、"
        "`build_phase0_7_report.py`。",
        "",
        "数据：`work/code_delta_{events,probe,analysis}.json`、"
        "`work/ops_sweep_{sources,probe,analysis}.json`、`work/ops_sweep_probe_fixed.json`、"
        "`work/noise_floor_probe.json`、`work/batch_shape_probe_ladder.json`、"
        "`work/absorption_simulation.json`、`work/phase0_7_budget.json`。",
        "",
        "测试：87 项通过，含变更分类器（写测试时抓出 3 个真 bug）、精度轴、pair-stable 路由、"
        "以及 `tests/test_window_provenance.py`（证明去 provenance 后同证据的相邻窗口 prompt 逐字节相同）。",
        "",
        "**停止点：Phase 0.7 完成后停止，未进入 Phase 1。**",
        "",
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "phase0_7_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
