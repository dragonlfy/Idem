#!/usr/bin/env python3
"""Generate results/phase0_8_report.md from the measured Phase 0.8 artifacts."""
from __future__ import annotations

import json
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
    return "n/a" if not interval else f"[{interval[0] * 100:.1f}, {interval[1] * 100:.1f}]"


def main() -> None:
    normalization = load("normalization_measurement.json")
    projections = load("projection_analysis.json")
    calibration = load("anomaly_threshold_calibration.json")
    budget = load("phase0_8_budget.json")

    lines: list[str] = [
        "# SVM Phase 0.8 报告：输入规范化、投影设计、F4 曲线与预算收口",
        "",
        f"生成时间：{datetime.now(timezone.utc).isoformat()}",
        "",
        "## 结论",
        "",
    ]
    conclusions: list[str] = []

    if normalization:
        strict = normalization["levels"]["whitespace_comments"]
        light = normalization["levels"]["whitespace"]
        conclusions.append(
            "**0.8.1 规范化达成目标且未损失保真度。** `whitespace_comments` 档下，真实历史中的"
            f"注释类与空白类修改吸收率 {pct(strict['cosmetic_absorption_rate'])}，"
            f"而实质性修改被吸收 {strict['substantive_absorbed']}/{strict['substantive_events']}"
            "——即**零误吸收**。全部文件都走了带证明的变换"
            f"（proof-backed {pct(strict['proof_backed_rate'])}）：Python 用 AST 等价证明，"
            "brace 语言用「字符串外 token 序列不变」证明，证明不成立就退回保守变换并如实标注。"
        )
        conclusions.append(
            "**规范化把装饰性修改从「预测问题」变成了「消除问题」。** 这些修改不再进入候选集，"
            "也就不再消耗任何调用；0.7.1 里「空白修改有一半改变决策」的问题在这一档下不再出现，"
            "因为那类配对已经不存在了。代价是 `whitespace` 档（保留注释）只吸收 "
            f"{pct(light['cosmetic_absorption_rate'])}，若下游需要注释信息则需另行权衡。"
        )

    if projections:
        report = projections["projections"]
        selected = projections["selected_projection"]
        best = report[selected]
        baseline = report["P0_full"]
        conclusions.append(
            "**0.8.2 的结论推翻了我自己的设计假设。** 按你的 P1 方案把 `complexity` 换成可计数 "
            "rubric、把职责计数换成区间，这两个字段确实稳住了（不稳定率 9.7% / 11.3%），"
            "但**整体几乎没有改善**（P1/P2/P3 稳定性 51.6–53.2%，与 P0 的 53.2% 无差别）。"
            "逐字段诊断给出原因：主导项是 `external_dependencies`（32.3%），不是那两个标量判断。"
        )
        conclusions.append(
            "**而依赖正是你指出的、硬保证层需要且静态可确定的东西。** 把它从模型产物移到 "
            "import 图静态计算（P5）后，三个轴同时变好，没有取舍："
            f"合并检出率 {pct(best.get('combined_information'))} vs P0 的 "
            f"{pct(baseline.get('combined_information'))}（**更高**），"
            f"稳定性 {pct(best['stability'])} vs {pct(baseline['stability'])}，"
            f"可省空间 {pct(best['decision_saving_rate'])} vs {pct(baseline['decision_saving_rate'])}。"
            "这不是「用信息换稳定」，而是把一个 32% 噪声的通道换成一个精确通道。"
        )
        conclusions.append(
            "稳定性用**可证明无语义变化的局部变量改名**测量：规范化之后装饰性扰动已在 ①段被吸收，"
            "不能再用来探测投影稳定性；局部改名仍然改变字节与 AST，但确定不改变导出面、依赖、"
            "分支数与副作用。"
        )
        gate = projections["gate"]
        conclusions.append(
            ("**0.8.3 门禁通过。**" if gate["passes"] else "**0.8.3 门禁未通过。**")
            + f" 选定投影 `{selected}` 在 5% 陈旧率下相对 B4 的调用节省为 "
            f"**{num(gate['value'])}×**（门槛 2.0×）。"
            f"注意若沿用 P0 投影则只有 "
            f"{num(next(point['call_reduction_vs_b4'] for point in projections['f4_curves']['P0_full'] if point['staleness_budget'] == 0.05))}×，"
            "**是否通过完全取决于投影设计**，而不是取决于 workload 或模型。"
            + (
                ""
                if gate["passes"]
                else "按你的约定，这需要我们一起判断是否继续。"
            )
        )

    if calibration:
        conclusions.append(
            "**0.8.4 anomalous 判据无法靠换阈值修好——这是负面结果。** 在正常段上滚动窗口测假阳性率："
            f"p05–p95 带 {pct(calibration['p05_p95_band']['false_positive_rate'])}，"
            f"|z|>3 为 {pct(calibration['abs_z_thresholds']['3.0']['false_positive_rate'])}，"
            f"|z|>5 仍有 {pct(calibration['abs_z_thresholds']['5.0']['false_positive_rate'])}；"
            "改用稳健的 median/MAD 统计量也没有改善"
            f"（>3 时 {pct((calibration.get('robust_mad_thresholds') or {}).get('3.0', {}).get('false_positive_rate'))}）。"
            f"正常数据上偏离分数的 p99 高达 {num(calibration['abs_z_quantiles']['p99'])}σ，"
            "说明短基线下这些指标根本不平稳，**任何单指标阈值都达不到 1% 的假阳性预算**。"
        )

    conclusions.append("**Phase 0.8 到此停止，未进入 Phase 1。**")
    for item in conclusions:
        lines += [f"- {item}", ""]

    # ---------------------------------------------------------------- 0.8.1
    lines += ["## 0.8.1 输入规范化", ""]
    if not normalization:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "规范化是确定性预处理，和去掉 window provenance 属于同一类操作：装饰性修改不应该"
            "靠模型预测，而应该在进入 prompt 之前消失。风险是**误吸收真实变化**，因此每个规范化器"
            "都配了一个证明，证明不成立就退回保守变换：",
            "",
            "| 语言 | 变换 | 证明 |",
            "|---|---|---|",
            "| Python（保留注释） | tokenize 重排缩进/间距/引号 | `ast.dump` 完全相同 |",
            "| Python（剥离注释） | `ast.unparse(去 docstring 的 AST)` | 去 docstring 后 `ast.dump` 相同 |",
            "| Go/JS/TS 等 | 按括号深度重排 + 折叠 token 间空白 | 字符串/注释外 token 序列不变 |",
            "| 任意（退化） | 行尾空白/制表符/空行清理 | 不重排、不改缩进 |",
            "",
            "**Python 缩进是语义的**，所以缩进由 tokenizer 的 INDENT/DEDENT 深度重建，而不是"
            "按列数折叠；2 空格与 4 空格缩进收敛到同一形式，但把语句移出循环的缩进改动不会被吸收。",
            "",
            "| 档位 | 真实注释类 | 真实空白类 | 合成注释 | 合成空白 | **实质性误吸收** | 带证明比例 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for level in ("none", "whitespace", "whitespace_comments"):
            item = normalization["levels"][level]
            real = item["real_history_by_type"]
            synthetic = item["synthetic_absorption"]
            lines.append(
                f"| `{level}` | {pct(real.get('comment_only', {}).get('absorption_rate'))} | "
                f"{pct(real.get('whitespace_only', {}).get('absorption_rate'))} | "
                f"{pct(synthetic.get('comment_only', {}).get('absorption_rate'))} | "
                f"{pct(synthetic.get('whitespace_only', {}).get('absorption_rate'))} | "
                f"**{item['substantive_absorbed']}/{item['substantive_events']}** | "
                f"{pct(item['proof_backed_rate'])} |"
            )
        lines += [
            "",
            "### 保真度消融（规范化**必须不能**吸收的反例）",
            "",
            "`tests/test_normalize.py` 里每一条都是真实变化，断言规范化后仍然不同：",
            "",
            "- Python：把语句从循环体内 dedent 到循环外（AST 不同，必须保留）",
            "- Python：字符串字面量内部的空格",
            "- Go：struct tag 内的空格（`json:\"a\" xml:\"b\"`，反射按字符串解析）",
            "- Go：rune 字面量 `'a'` 的引号**永不**改写（Go 中单引号是 rune 不是 string）",
            "- JS：模板字面量内部空白",
            "- 注释档下的纯代码改动",
            "",
            "另外两个在实现过程中由测试抓出的真实缺陷：Python 三引号 docstring 被引号规范化破坏"
            "（`'''doc'''` → `\"''doc''\"`，值被改变）；f-string 在 Python 3.12 下按 START/MIDDLE/END "
            "分片，重排会把空格插进字面量内部——AST 证明捕获了它，修复方式是原样拷贝 f-string 源码片段。",
            "",
        ]
        residual = normalization["levels"]["whitespace_comments"]["synthetic_absorption"].get(
            "whitespace_only", {}
        )
        lines += [
            f"合成空白扰动残余未吸收 {residual.get('events', 0) - residual.get('absorbed', 0)}"
            f"/{residual.get('events', 0)}：其一是 Go 反引号原始字符串内部被加了空格——那是**真实内容变化**，"
            "拒绝吸收是正确的；其一是一个 JS 文件的 token 证明未通过而退回保守变换。",
            "",
            "### 顺带修掉的一个既有正确性缺陷",
            "",
            "prompt 只带前 12,000 字符，因此**截断点之后的改动会产生逐字节相同的 prompt**——"
            "真实变更却命中缓存，返回陈旧产物。在 pilot 语料上实测 15/149 个实质性修改属于这种情况。"
            "现在 prompt 里带上**未截断内容**的 SHA-256：它由内容决定而非由 revision 决定，"
            "内容不变时稳定，因此不会重蹈 window provenance 的覆辙。修复后实质性误吸收降为 0。",
            "",
        ]

    # ---------------------------------------------------------------- 0.8.2
    lines += ["## 0.8.2 投影设计", ""]
    if not projections:
        lines += ["_尚无数据。_", ""]
    else:
        lines += [
            "两个轴都要先定义清楚再测量：",
            "",
            "- **信息量** = 对**实质性**修改的响应率。永不变化的投影完美稳定且完全无用。",
            "- **稳定性** = 对**空扰动**的不变率。空扰动是「一致重命名一个函数内局部变量」，"
            "它改变字节与 AST，但可证明不改变导出符号、依赖集合、分支/语句计数与副作用。",
            "",
            "为什么不再用装饰性修改做空扰动：0.8.1 之后它们已在 ①段被吸收，配对不复存在。",
            "",
            f"样本：实质性 {projections['usable_pairs']['substantive']} 对，"
            f"空扰动 {projections['usable_pairs']['null_rename']} 对；"
            f"剔除 {sum(projections['excluded_pairs'].values())} 对"
            f"（{json.dumps(projections['excluded_pairs'], ensure_ascii=False)}）。",
            "",
            "| 投影 | 字段 | 投影信息量 | **合并检出率** | 稳定性 | 95% CI | 可省空间 |",
            "|---|---|---:|---:|---:|---|---:|",
        ]
        descriptions = {
            "P5_static_deps": "P3 去掉依赖（依赖改由 **import 图静态计算**）",
            "P6_symbols_and_effects": "仅符号 + 副作用（对照：过度稳定）",
            "P0_full": "符号 + 依赖 + complexity(自由) + 职责**计数**",
            "P1_rubric": "符号 + 依赖 + complexity(**计数 rubric**) + 职责**区间**",
            "P2_normalized_sets": "P1，且符号/依赖按**规范化集合**比较",
            "P3_plus_side_effects": "P2 + `has_external_side_effects`",
            "P4_surface_only": "仅符号 + 依赖（对照：平凡稳定）",
        }
        for name in (
            "P0_full",
            "P1_rubric",
            "P2_normalized_sets",
            "P3_plus_side_effects",
            "P4_surface_only",
            "P5_static_deps",
            "P6_symbols_and_effects",
        ):
            item = projections["projections"].get(name)
            if not item:
                continue
            mark = " ✅" if name == projections["selected_projection"] else ""
            lines.append(
                f"| `{name}`{mark} | {descriptions[name]} | "
                f"{pct(item['information'])} | "
                f"**{pct(item.get('combined_information'))}** | "
                f"{pct(item['stability'])} | {ci(item['stability_ci95'])} | "
                f"{pct(item['decision_saving_rate'])} |"
            )
        instability = projections.get("field_instability_on_null_changes") or {}
        if instability:
            lines += [
                "",
                "### 逐字段诊断：不稳定到底出在哪",
                "",
                "聚合的稳定性数字看不出该往哪里使劲。把空扰动下每个字段单独测一遍：",
                "",
                "| 字段 | 空扰动下改变 | 不稳定率 | 95% CI |",
                "|---|---:|---:|---|",
            ]
            for field, item in sorted(
                instability.items(),
                key=lambda pair: -(pair[1]["instability"] or 0),
            ):
                lines.append(
                    f"| `{field}` | {item['changed']}/{item['null_pairs']} | "
                    f"**{pct(item['instability'])}** | {ci(item['instability_ci95'])} |"
                )
            lines += [
                "",
                "**结论和我原本的假设不同。** 我按你的 P1 设计把 `complexity` 改成可计数 rubric、"
                "把职责计数改成区间，这两项确实稳住了（9.7% / 11.3%），但它们**不是瓶颈**："
                "真正的主导项是 `external_dependencies`（32.3%）——模型每次重新推断「外部依赖」时"
                "对边界项的取舍不一致。这也解释了为什么 P1/P2/P3 相对 P0 几乎没有改善。",
                "",
                "而依赖恰恰是你指出**硬保证层需要的、静态可确定**的东西。把它从模型产物里拿掉、"
                "改由 import 图静态计算，就是 P5。",
                "",
            ]
        lines += [
            "",
            f"选择规则：{projections['selection_rule']}。",
            "",
            "![信息量 vs 稳定性](figures/projection_tradeoff.svg)",
            "",
            "图中误差棒是 Wilson 区间；有几个投影之间的差距小于各自的不确定度，图上不掩盖这一点。",
            "",
        ]

    # ---------------------------------------------------------------- 0.8.3
    lines += ["## 0.8.3 F4 曲线", ""]
    if not projections:
        lines += ["_尚无数据。_", ""]
    else:
        selected = projections["selected_projection"]
        lines += [
            "口径：候选集 = 规范化之后 prompt 仍然改变的产物。B4（依赖触发全刷新）在候选集内"
            "跳过 0%，因此调用数就是候选数；完美 oracle 先免费跳过所有「决策不变」的产物，"
            "再用陈旧率预算购买额外跳过。调用节省倍数 = 1 / (1 − 跳过率)。",
            "",
            f"选定投影 `{selected}`：",
            "",
            "| 陈旧率预算 | 跳过率 | F4 每候选调用数 | **相对 B4 节省倍数** |",
            "|---:|---:|---:|---:|",
        ]
        for point in projections["f4_curves"][selected]:
            lines.append(
                f"| {pct(point['staleness_budget'], 0)} | {pct(point['skip_rate'])} | "
                f"{num(point['f4_calls_per_candidate'], 3)} | "
                f"**{num(point['call_reduction_vs_b4'])}×** |"
            )
        gate = projections["gate"]
        lines += [
            "",
            f"**门禁：5% 陈旧率下 {num(gate['value'])}×，门槛 2.0×，"
            f"{'通过' if gate['passes'] else '未通过'}。**",
            "",
            "全部投影的对比：",
            "",
            "| 投影 | 0% | 1% | 5% | 10% | 20% |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for name, curve in sorted(projections["f4_curves"].items()):
            cells = " | ".join(
                num(point["call_reduction_vs_b4"]) + "×" for point in curve
            )
            lines.append(f"| `{name}` | {cells} |")
        lines += [
            "",
            "注意曲线在完美 oracle 假设下是解析的：跳过率 = 决策不变率 + 陈旧率预算。"
            "因此真正被测量的量是决策不变率，陈旧率只是把它平移。真实预测器只会更差，"
            "所以这条曲线是**上界**。",
            "",
        ]

    # ---------------------------------------------------------------- 0.8.4
    lines += ["## 0.8.4 顺带修掉的三项", ""]
    lines += [
        "### L1 384-token 截断",
        "",
        "`config.yaml` 的 `max_output_tokens.L1` 由 384 提到 768。0.7 里 v2 的 L1 输出中位数"
        "**正好等于上限**，55–60% 的 L1 产物是 JSON-repair 的结果，该层数据已作废。"
        "ops 现为 case study，重测在恢复 ops 规模前不必做，但配置已就位。",
        "",
        "### anomalous 判据",
        "",
    ]
    if calibration:
        lines += [
            "在正常段上滚动 60 s 窗口（滑动 5 s，"
            f"{calibration['windows_evaluated']} 个窗口，"
            f"{calibration['observations_with_usable_z']} 个可用观测），测各判据的假阳性率："
            "正常段按定义没有异常，任何标记都是假阳性。",
            "",
            "| 判据 | 假阳性率 |",
            "|---|---:|",
            f"| p05–p95 带（Phase 0.6 v2 现行） | **{pct(calibration['p05_p95_band']['false_positive_rate'])}** |",
        ]
        for threshold in ("2.0", "3.0", "4.0", "5.0"):
            item = calibration["abs_z_thresholds"].get(threshold)
            if item:
                lines.append(
                    f"| \\|z\\| > {threshold} | {pct(item['false_positive_rate'])} |"
                )
        robust = calibration.get("robust_mad_thresholds") or {}
        for threshold in ("3.0", "5.0"):
            item = robust.get(threshold)
            if item:
                lines.append(
                    f"| 稳健 median/MAD > {threshold} | {pct(item['false_positive_rate'])} |"
                )
        lines += [
            "",
            f"正常数据上 \\|z\\| 的分位：p50 {num(calibration['abs_z_quantiles']['p50'])}、"
            f"p95 {num(calibration['abs_z_quantiles']['p95'])}、"
            f"p99 {num(calibration['abs_z_quantiles']['p99'])}、"
            f"最大 {num(calibration['abs_z_quantiles']['max'])}。",
            "",
            "**结论是负面的：你要求的「换成标定阈值」在这份数据上做不到。** 要把假阳性压到 1%，"
            f"阈值需要取到约 {num(calibration['abs_z_quantiles']['p99'])}σ，那时几乎不会有任何"
            "真实异常被标记。稳健统计量也没救回来。根因不是阈值选得不对，而是**短基线下这些指标"
            "本身不平稳**，`(mean, stdev)` 和 `(median, MAD)` 都不是这批数据的合适模型。",
            "",
            "建议（Phase 1 设计项，本阶段不实施）：**删掉二值 `anomalous` 字段**，改为输出按偏离"
            "程度排序的 top-k 指标及其分数——这正是 L4 真正需要的输入，也和 0.6 里删掉恒为 0.95 的 "
            "`confidence` 是同一类处理：无法标定的自评字段不应该出现在产物里。若必须保留二值判断，"
            "则需要更长的基线（ops-lite sample 没有）或显式建模漂移。",
            "",
        ]
    else:
        lines += ["_尚无数据。_", ""]

    lines += ["### 预算", ""]
    if budget:
        lines += [
            "| 方案 | code | ops(case study) | judge | 其他 | 合计 | ≤300 |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for scenario in budget["scenarios"]:
            comps = scenario["components_gpu_hours"]
            other = sum(
                value
                for key, value in comps.items()
                if key not in ("code_oracle_misses", "ops_oracle", "main_judge")
            )
            lines.append(
                f"| `{scenario['name']}` | {num(comps['code_oracle_misses'], 1)} | "
                f"{num(comps['ops_oracle'], 1)} | {num(comps['main_judge'], 1)} | "
                f"{num(other, 1)} | **{num(scenario['total_gpu_hours'], 1)}** | "
                f"{'是' if scenario['under_target'] else '**否**'} |"
            )
        lines += [""]
        for note in budget.get("notes", []):
            lines += [f"- {note}"]
        lines += [""]
    else:
        lines += ["_尚无数据。_", ""]

    lines += [
        "## 产物与停止点",
        "",
        "新增代码：`src/svm/normalize.py`（语言感知规范化 + 自证明）、"
        "`src/svm/change_types.py::rename_local_variable`（空扰动生成）、"
        "`src/svm/code_prompts.py::build_file_request_v2`（rubric 化投影字段 + 内容摘要）。",
        "",
        "脚本：`measure_normalization.py`、`build_projection_events.py`、"
        "`analyze_projections.py`、`plot_projection_tradeoff.py`、"
        "`calibrate_anomaly_threshold.py`、`rebuild_budget_phase0_8.py`、"
        "`build_phase0_8_report.py`。",
        "",
        "数据：`work/normalization_measurement.json`、`work/projection_{events,probe,analysis}.json`、"
        "`work/anomaly_threshold_calibration.json`、`work/phase0_8_budget.json`；"
        "图：`results/figures/projection_tradeoff.svg`。",
        "",
        "**停止点：Phase 0.8 完成后停止，未进入 Phase 1。**",
        "",
    ]

    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "phase0_8_report.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
