#!/usr/bin/env python3
"""Render the task 02b priority-view measurement and A/B evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from html import escape
from pathlib import Path


T_CRITICAL_95 = {
    5: 2.5706,
    6: 2.4469,
    7: 2.3646,
    8: 2.3060,
    9: 2.2622,
    10: 2.2281,
    11: 2.2010,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_time(path: Path) -> dict[str, float]:
    return {
        key: float(value)
        for key, value in (line.split("=", 1) for line in path.read_text().splitlines())
    }


def parse_diagnostic(path: Path, tsc_hz: float) -> list[dict[str, object]]:
    pattern = re.compile(
        r"VULKAN_SIM_HOST_PRIORITY_COPY_AUDIT site=(\S+) calls=(\d+) "
        r"bytes=(\d+)(?: samples=(\d+) raw_tsc_cycles=(\d+) "
        r"timer_tsc_cycles=(\d+) adjusted_sample_tsc_cycles=(\d+))? "
        r"estimated_tsc_cycles=(\d+)"
    )
    records = []
    for line in path.read_text(errors="replace").splitlines():
        match = pattern.fullmatch(line)
        if not match:
            continue
        site, calls, byte_count, samples, raw, timer, adjusted, estimated = (
            match.groups()
        )
        record = {
            "site": site,
            "calls": int(calls),
            "bytes": int(byte_count),
            "estimated_tsc_cycles": int(estimated),
            "estimated_ms": int(estimated) * 1000.0 / tsc_hz,
        }
        if samples is not None:
            record.update(
                {
                    "samples": int(samples),
                    "raw_tsc_cycles": int(raw),
                    "timer_tsc_cycles": int(timer),
                    "adjusted_sample_tsc_cycles": int(adjusted),
                }
            )
        records.append(record)
    if not records or records[-1]["site"] != "total":
        raise RuntimeError(f"priority-copy diagnostic is missing from {path}")
    return records


def measured_pairs(root: Path, round_number: int) -> list[dict[str, object]]:
    results = [
        item
        for item in json.loads((root / "results.json").read_text())
        if item["phase"] == "measured"
    ]
    by_block: dict[int, dict[str, dict[str, object]]] = {}
    for item in results:
        by_block.setdefault(int(item["block"]), {})[item["version"]] = item
    pairs = []
    for block, versions in sorted(by_block.items()):
        if set(versions) != {"A", "B"}:
            raise RuntimeError(f"incomplete pair {root} block {block}")
        pair = {
            "round": round_number,
            "block": block,
            "A": {
                "times": versions["A"]["times"],
                "sibling_busy_mean": versions["A"]["sibling_busy_mean"],
                "sibling_busy_max": versions["A"]["sibling_busy_max"],
                "affinity_verified": versions["A"]["affinity_verified"],
            },
            "B": {
                "times": versions["B"]["times"],
                "sibling_busy_mean": versions["B"]["sibling_busy_mean"],
                "sibling_busy_max": versions["B"]["sibling_busy_max"],
                "affinity_verified": versions["B"]["affinity_verified"],
            },
            "correctness": versions["A"]["correctness"],
        }
        if versions["A"]["correctness"] != versions["B"]["correctness"]:
            raise RuntimeError(f"correctness mismatch {root} block {block}")
        pairs.append(pair)
    return pairs


def paired_summary(pairs: list[dict[str, object]], metric: str) -> dict[str, object]:
    a_values = [float(pair["A"]["times"][metric]) for pair in pairs]
    b_values = [float(pair["B"]["times"][metric]) for pair in pairs]
    differences = [b - a for a, b in zip(a_values, b_values)]
    mean_a = statistics.mean(a_values)
    mean_b = statistics.mean(b_values)
    mean_difference = statistics.mean(differences)
    degrees = len(differences) - 1
    critical = T_CRITICAL_95.get(degrees, 1.96)
    half_width = critical * statistics.stdev(differences) / math.sqrt(len(differences))
    return {
        "metric": metric,
        "pair_count": len(pairs),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "differences_B_minus_A": differences,
        "mean_difference_B_minus_A": mean_difference,
        "mean_percent_B_minus_A": 100.0 * mean_difference / mean_a,
        "ci95_difference_B_minus_A": [
            mean_difference - half_width,
            mean_difference + half_width,
        ],
        "ci95_percent_B_minus_A": [
            100.0 * (mean_difference - half_width) / mean_a,
            100.0 * (mean_difference + half_width) / mean_a,
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/home/liuql/projects/graphics/tmp"),
    )
    parser.add_argument(
        "--doc",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "doc",
    )
    args = parser.parse_args()

    diagnostic_root = args.raw_root / "priority-view-02b-20260923"
    ab_roots = [
        args.raw_root / "priority-view-02b-ab-20260923",
        args.raw_root / "priority-view-02b-ab-repeat-20260923",
    ]
    tsc_values = {
        key: float(value)
        for key, value in (
            line.split("=", 1)
            for line in (diagnostic_root / "tsc-frequency.txt").read_text().splitlines()
        )
    }
    tsc_hz = tsc_values["tsc_hz"]
    diagnostic_runs = []
    for name in ["03-diagnostic-tsc", "04-diagnostic-tsc"]:
        run = diagnostic_root / name
        diagnostic_runs.append(
            {
                "name": name,
                "copy_sites": parse_diagnostic(run / "stdout.log", tsc_hz),
                "times": parse_time(run / "time.txt"),
                "stdout_sha256": sha256(run / "stdout.log"),
            }
        )

    pairs = []
    manifests = []
    for number, root in enumerate(ab_roots, 1):
        manifest = json.loads((root / "manifest.json").read_text())
        manifests.append(
            {
                "round": number,
                "root": str(root),
                "manifest_sha256": sha256(root / "manifest.json"),
                "results_sha256": sha256(root / "results.json"),
                "selected_cpu": manifest["selected_cpu"],
                "smt_sibling": manifest["smt_sibling"],
                "cgroup": manifest["cgroup"],
                "cpu_max": manifest["cpu_max"],
                "source_command_sha256": manifest["source_command_sha256"],
                "versions": {
                    label: {
                        "name": version["name"],
                        "commit": version["commit"],
                        "library_sha256": version["library_sha256"],
                    }
                    for label, version in manifest["versions"].items()
                },
            }
        )
        pairs.extend(measured_pairs(root, number))

    low_interference_limit = 5.0
    low_interference_pairs = [
        pair
        for pair in pairs
        if max(
            float(pair["A"]["sibling_busy_mean"]),
            float(pair["B"]["sibling_busy_mean"]),
        )
        <= low_interference_limit
    ]
    correctness_values = {
        json.dumps(pair["correctness"], sort_keys=True) for pair in pairs
    }
    if len(correctness_values) != 1:
        raise RuntimeError("A/B correctness records differ")
    oracle_correctness = json.loads(
        (diagnostic_root / "05-view-oracle" / "correctness.json").read_text()
    )
    if oracle_correctness["oracle_mismatch"]:
        raise RuntimeError("priority-cache oracle reported a mismatch")

    preferred = diagnostic_runs[1]
    diagnostic_total = preferred["copy_sites"][-1]
    data = {
        "schema": 1,
        "date": "2026-09-23",
        "task": "02b",
        "change": {
            "commit": "a370b45d",
            "description": (
                "Return read-only views of cached 256-entry priority tables to "
                "synchronous consumers; inherit paths reuse the same view and "
                "arrays that are not read are no longer zero-filled."
            ),
            "modeled_behavior_change": False,
        },
        "workload": {
            "scene": 1,
            "shader_type": 18,
            "resolution": "32x16",
            "samples": 2,
            "sm_count": 1,
            "private139_address_banks": 4,
            "priority_policy": "fewest_remaining",
        },
        "diagnostic": {
            "method": (
                "Count every 8192-byte copy by call site; sample one call in 64 "
                "with serialized TSC timestamps and subtract measured timestamp overhead."
            ),
            "tsc_hz": tsc_hz,
            "runs": diagnostic_runs,
            "preferred_run": preferred["name"],
            "preferred_total_copy_ms": diagnostic_total["estimated_ms"],
            "preferred_user_time_percent": 100.0
            * float(diagnostic_total["estimated_ms"])
            / (preferred["times"]["user_seconds"] * 1000.0),
            "correctness": json.loads(
                (diagnostic_root / "correctness.json").read_text()
            ),
            "diagnostic_source_patch_sha256": sha256(
                diagnostic_root / "diagnostic-source.patch"
            ),
        },
        "ab": {
            "method": (
                "Two rounds; each round has two warmups and six AB/BA paired blocks. "
                "Only one simulation runs at a time, all RayTracer threads are "
                "affinity-checked, and host profiling plus the oracle are disabled."
            ),
            "manifests": manifests,
            "pairs": pairs,
            "all_pairs": {
                metric: paired_summary(pairs, metric)
                for metric in ["wall_seconds", "user_seconds", "system_seconds"]
            },
            "sensitivity": {
                "label": "post-hoc low-interference sensitivity check",
                "selection": (
                    "Keep a pair only when both runs report no more than 5% mean "
                    "busy time on the selected CPU's SMT sibling."
                ),
                "limit_percent": low_interference_limit,
                "pair_count": len(low_interference_pairs),
                "pair_ids": [
                    [pair["round"], pair["block"]]
                    for pair in low_interference_pairs
                ],
                "summaries": {
                    metric: paired_summary(low_interference_pairs, metric)
                    for metric in ["wall_seconds", "user_seconds", "system_seconds"]
                },
            },
            "correctness": json.loads(next(iter(correctness_values))),
            "oracle_correctness": oracle_correctness,
        },
        "conclusion": (
            "The copy body alone is small, but the interface also forced repeated "
            "caller-array initialization. Across all 12 pairs, user CPU time fell "
            "with a paired 95% interval below zero. Whole-sample wall time remained "
            "noisy; the explicitly labeled post-hoc low-interference check kept 7 "
            "pairs, all faster. The behavior-neutral view change is therefore landed."
        ),
        "limitations": [
            "Only Scene 1 + shader 18 at 32x16 was used for this host-speed qualification.",
            "The 5% low-interference cutoff is a post-hoc sensitivity check, not the primary test.",
            "TSC sampling measures the memcpy bodies; the end-to-end candidate also removes unnecessary zero initialization.",
        ],
    }
    args.doc.mkdir(parents=True, exist_ok=True)
    json_path = args.doc / "priority_table_view_02b_20260923.json"
    json_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

    all_wall = data["ab"]["all_pairs"]["wall_seconds"]
    all_user = data["ab"]["all_pairs"]["user_seconds"]
    low_wall = data["ab"]["sensitivity"]["summaries"]["wall_seconds"]
    active_sites = [
        site for site in preferred["copy_sites"] if site["calls"] and site["site"] != "total"
    ]
    site_rows = "".join(
        f"<tr><td>{escape(site['site'])}</td><td>{site['calls']:,}</td>"
        f"<td>{site['bytes']/1e9:.3f} GB</td><td>{site['estimated_ms']:.2f} ms</td></tr>"
        for site in active_sites
    )
    pair_rows = "".join(
        f"<tr class={'quiet' if max(pair['A']['sibling_busy_mean'], pair['B']['sibling_busy_mean']) <= low_interference_limit else 'noisy'}>"
        f"<td>R{pair['round']}-B{pair['block']}</td>"
        f"<td>{pair['A']['times']['wall_seconds']:.2f}</td>"
        f"<td>{pair['B']['times']['wall_seconds']:.2f}</td>"
        f"<td>{pair['B']['times']['wall_seconds']-pair['A']['times']['wall_seconds']:+.2f}</td>"
        f"<td>{pair['A']['times']['user_seconds']:.2f}</td>"
        f"<td>{pair['B']['times']['user_seconds']:.2f}</td>"
        f"<td>{pair['B']['times']['user_seconds']-pair['A']['times']['user_seconds']:+.2f}</td>"
        f"<td>{pair['A']['sibling_busy_mean']:.1f}% / {pair['B']['sibling_busy_mean']:.1f}%</td></tr>"
        for pair in pairs
    )
    page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>任务 02b · 优先级缓存只读视图</title>
<style>
:root{{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#a66a00;--paper:#f4f7f9}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}}
header,main,nav{{max-width:1120px;margin:auto}}header{{padding:42px 24px 26px}}h1{{font-size:34px;margin:4px 0 8px}}h2{{margin-top:34px}}h3{{margin-bottom:6px}}p{{max-width:900px}}.eyebrow{{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}}
nav{{padding:0 24px 14px;display:flex;gap:14px;flex-wrap:wrap}}nav a,a{{color:var(--blue)}}main{{padding:0 24px 50px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}}.card,.callout{{background:white;border:1px solid var(--line);border-radius:10px;padding:18px}}.metric{{font-size:28px;font-weight:800}}.muted{{color:var(--muted)}}.good{{color:var(--green)}}.warn{{color:var(--gold)}}table{{width:100%;border-collapse:collapse;background:white}}th,td{{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}}th:first-child,td:first-child{{text-align:left}}.scroll{{overflow:auto;border:1px solid var(--line);border-radius:10px}}tr.noisy{{background:#fff5df}}tr.quiet{{background:#f1faf6}}code{{font-size:13px}}.bar{{height:10px;background:#d9e2e8;border-radius:10px;overflow:hidden}}.bar span{{display:block;height:100%;background:var(--green)}}ul{{padding-left:22px}}@media(max-width:760px){{.grid{{grid-template-columns:1fr}}h1{{font-size:28px}}}}
</style></head><body><header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 02b</div>
<h1>剩余 8KB 优先级表复制：测量与只读视图</h1>
<p>先逐调用点测量，再用两轮固定 CPU 配对 A/B 验证。候选路径不改变 RTcore 的模拟周期、资源、仲裁规则或输出。</p></header>
<nav><a href="host_sim_redundant_work_plan.html">返回待办计划</a><a href="#copy">复制诊断</a><a href="#ab">A/B 结果</a><a href="#correctness">正确性</a><a href="priority_table_view_02b_20260923.json">下载完整 JSON</a></nav>
<main><div class="grid"><div class="card"><div class="muted">默认路径复制量</div><div class="metric">{diagnostic_total['bytes']/1e9:.10g} GB</div><div>{diagnostic_total['calls']:,} 次 × 8192B</div></div>
<div class="card"><div class="muted">12 组 · 用户态 CPU 时间</div><div class="metric good">{all_user['mean_percent_B_minus_A']:.2f}%</div><div>95% 区间 {all_user['ci95_percent_B_minus_A'][0]:.2f}% 至 {all_user['ci95_percent_B_minus_A'][1]:.2f}%</div></div>
<div class="card"><div class="muted">低干扰敏感性检查 · 墙钟</div><div class="metric good">{low_wall['mean_percent_B_minus_A']:.2f}%</div><div>7 组，7 组均更快</div></div></div>
<section id="copy"><h2>复制本体不是全部成本</h2><p>首选诊断运行测得 4 个活跃复制点，共 {diagnostic_total['estimated_ms']:.2f} ms，约占该次 {preferred['times']['user_seconds']:.2f} 秒用户态时间的 {data['diagnostic']['preferred_user_time_percent']:.3f}%。候选接口还避免了继承策略下不会被读取的大数组清零，因此端到端收益大于 memcpy 本体计时并不矛盾。</p>
<div class="scroll"><table><thead><tr><th>调用点</th><th>次数</th><th>复制字节</th><th>TSC 外推时间</th></tr></thead><tbody>{site_rows}<tr><th>合计</th><th>{diagnostic_total['calls']:,}</th><th>{diagnostic_total['bytes']/1e9:.3f} GB</th><th>{diagnostic_total['estimated_ms']:.2f} ms</th></tr></tbody></table></div>
<p class="muted">方法：每次复制精确计数；每 64 次采样一次，使用串行化 TSC，并扣除时间戳本身开销。第二次重复诊断为 {diagnostic_runs[0]['copy_sites'][-1]['estimated_ms']:.2f} ms。</p></section>
<section id="ab"><h2>端到端 A/B</h2><p><strong>全部 12 组：</strong>墙钟平均 {all_wall['mean_A']:.3f} → {all_wall['mean_B']:.3f} 秒（{all_wall['mean_percent_B_minus_A']:.2f}%），95% 配对区间 {all_wall['ci95_percent_B_minus_A'][0]:.2f}% 至 {all_wall['ci95_percent_B_minus_A'][1]:.2f}%，受单边 SMT 负载影响仍跨零。用户态 CPU 时间平均 {all_user['mean_A']:.3f} → {all_user['mean_B']:.3f} 秒（{all_user['mean_percent_B_minus_A']:.2f}%），95% 区间完全低于零。</p>
<div class="callout"><strong>干扰检查单独标注：</strong>绿色行表示两个版本运行时 SMT 兄弟核平均负载都不超过 5%；黄色行至少一边超过 5%。这个 5% 条件是在看到服务器负载跳变后做的事后敏感性检查，不替代全部 12 组的主结果。</div>
<div class="scroll"><table><thead><tr><th>配对</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>兄弟核 A / B</th></tr></thead><tbody>{pair_rows}</tbody></table></div></section>
<section id="correctness"><h2>正确性与实现边界</h2><div class="grid"><div class="card"><h3>输出一致</h3><p>233,238 模拟周期；36,864 次 result commit；159,232 条选定边界事件。事件与 PPM 的 SHA-256 在诊断、oracle 和全部 A/B 运行中一致。</p></div><div class="card"><h3>视图有效期</h3><p>只读指针只在同步仲裁调用期间使用，不跨模拟周期保存。缓存位于稳定的 map 节点中；RequestControl 状态变化仍通过现有 epoch 使缓存重建。</p></div><div class="card"><h3>兼容路径</h3><p>AGE 和 event-index 关闭时仍使用调用者 scratch；原完整复制函数保留给尚未迁移的消费者。priority-cache oracle 直接比较缓存视图与参考计算。</p></div></div>
<p>实现提交：<code>a370b45d</code>。主工作树完整构建通过；已有未提交的 ray reciprocal 修改保留在工作树中，没有进入该提交。</p>
<h3>结论边界</h3><ul>{''.join(f'<li>{escape(item)}</li>' for item in data['limitations'])}</ul></section></main></body></html>"""
    (args.doc / "priority_table_view_02b_20260923.html").write_text(page)
    print(json_path)
    print(args.doc / "priority_table_view_02b_20260923.html")


if __name__ == "__main__":
    main()
