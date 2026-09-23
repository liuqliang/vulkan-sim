#!/usr/bin/env python3
"""Render the fixed-CPU A/B result for priority-array comparator capture."""

from pathlib import Path
import argparse
import html
import json
import math
import statistics


parser = argparse.ArgumentParser()
parser.add_argument("evidence", type=Path)
parser.add_argument(
    "--doc",
    type=Path,
    default=Path(__file__).resolve().parents[2] / "doc",
)
args = parser.parse_args()

results = json.loads((args.evidence / "results.json").read_text())
manifest = json.loads((args.evidence / "manifest.json").read_text())
cpu_selection = json.loads((args.evidence / "cpu-selection.json").read_text())
measured = [item for item in results if item["phase"] == "measured"]
assert len(measured) == 12
assert {item["version"] for item in measured} == {"A", "B"}


def paired(metric):
    old = []
    new = []
    differences = []
    for block in range(1, 7):
        a = next(
            item for item in measured
            if item["block"] == block and item["version"] == "A"
        )["times"][metric]
        b = next(
            item for item in measured
            if item["block"] == block and item["version"] == "B"
        )["times"][metric]
        old.append(a)
        new.append(b)
        differences.append(a - b)
    mean = statistics.mean(differences)
    # Student t, two-sided 95%, df=5.
    half_width = 2.570582 * statistics.stdev(differences) / math.sqrt(6)
    return {
        "old": old,
        "new": new,
        "old_mean": statistics.mean(old),
        "new_mean": statistics.mean(new),
        "paired_old_minus_new": differences,
        "paired_mean": mean,
        "paired_95ci": [mean - half_width, mean + half_width],
        "reduction_pct": 100 * (statistics.mean(old) - statistics.mean(new))
        / statistics.mean(old),
    }


metrics = {name: paired(name) for name in (
    "wall_seconds", "user_seconds", "system_seconds"
)}
correctness = results[0]["correctness"]
assert all(item["correctness"] == correctness for item in results)
assert all(item["affinity_verified"] for item in results)

bundle = {
    "schema": 1,
    "date": "2026-09-23",
    "change": {
        "commit": "26f459e3",
        "description": (
            "Capture write_priorities and exec_priorities by reference in the "
            "two synchronous std::sort comparators."
        ),
        "changed_lines": 2,
        "modeled_behavior_change": False,
    },
    "manifest": manifest,
    "cpu_selection": cpu_selection,
    "runs": results,
    "metrics": metrics,
    "correctness": correctness,
    "limitations": [
        "One qualification workload: scene 1, shader 18, 32x16, two samples, one SM.",
        "Six paired measured blocks plus one warmup per version.",
        "Confidence interval assumes independent paired differences.",
        "This result isolates comparator capture only; existing uncommitted reciprocal edits were excluded.",
        "It does not measure other scenes or multi-SM scaling.",
    ],
}
(args.doc / "priority_array_capture_ab_20260923.json").write_text(
    json.dumps(bundle, ensure_ascii=False, indent=2) + "\n"
)

wall = metrics["wall_seconds"]
user = metrics["user_seconds"]
pair_rows = []
for block, old, new, difference in zip(
    range(1, 7), wall["old"], wall["new"], wall["paired_old_minus_new"]
):
    order = "A→B" if block % 2 else "B→A"
    pair_rows.append(
        f"<tr><td>{block}</td><td>{order}</td><td>{old:.2f}</td>"
        f"<td>{new:.2f}</td><td>{difference:.2f}</td></tr>"
    )

version_rows = []
for label in ("A", "B"):
    version = manifest["versions"][label]
    version_rows.append(
        f"<tr><td>{label}</td><td>{html.escape(version['name'])}</td>"
        f"<td><code>{html.escape(version['library_sha256'][:16])}…</code></td>"
        f"<td>{'无' if not version['source_diff'] else '仅两处捕获方式'}</td></tr>"
    )

page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>优先级数组捕获 A/B 结果</title><style>
body{{margin:0;background:#f3f6fa;color:#20384b;font:16px/1.65 system-ui,sans-serif}}
header{{background:#163040;color:white;padding:40px max(24px,calc((100vw - 1100px)/2))}}
main{{max-width:1100px;margin:30px auto;padding:0 22px}}h1{{font-size:30px;line-height:1.3}}
h2{{font-size:22px;margin-top:32px}}.card{{background:white;padding:22px;border-radius:12px;margin:20px 0}}
.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;min-width:680px}}
th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce4ed}}th{{background:#eef3f8}}
.callout{{border-left:4px solid #168a77;background:#e9f6f2;padding:18px}}
.metric{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:20px 0}}
.metric div{{background:white;padding:18px;border-radius:10px}}.metric strong{{font-size:25px;display:block}}
.note,small{{color:#617686}}a{{color:#0763aa}}code{{overflow-wrap:anywhere}}
@media(max-width:700px){{header{{padding:25px}}main{{padding:0 14px}}.metric{{grid-template-columns:1fr}}.card{{padding:14px}}}}
</style></head><body><header><small style="color:#88d4df">HOST PERFORMANCE A/B · 2026-09-23</small>
<h1>优先级数组不再复制进排序比较器</h1>
<p>两处捕获方式变化，模拟时序与仲裁规则不变。</p></header><main>
<p><a href="host_sim_redundant_work_plan.html#task-02">返回修改计划 · 任务 02</a> ·
<a href="host_list_audit_20260922.html">查看前序列表诊断</a> ·
<a href="priority_array_capture_ab_20260923.json">下载完整数据</a></p>
<div class="callout"><strong>结果：</strong>引用版 6/6 配对均更快。平均墙钟时间从
{wall['old_mean']:.3f} 秒降到 {wall['new_mean']:.3f} 秒，下降 {wall['reduction_pct']:.2f}%。
配对差值均值 {wall['paired_mean']:.3f} 秒，95% 区间
[{wall['paired_95ci'][0]:.3f}, {wall['paired_95ci'][1]:.3f}] 秒，不跨 0。</div>
<div class="metric"><div><small>墙钟时间</small><strong>−{wall['reduction_pct']:.2f}%</strong>
{wall['old_mean']:.3f} → {wall['new_mean']:.3f} 秒</div>
<div><small>用户 CPU 时间</small><strong>−{user['reduction_pct']:.2f}%</strong>
{user['old_mean']:.3f} → {user['new_mean']:.3f} 秒</div>
<div><small>正确性</small><strong>14 / 14</strong>周期、事件顺序、图像一致</div></div>
<h2>修改内容</h2><p><code>write_priorities[256]</code> 和
<code>exec_priorities[256]</code> 原来按值捕获到 <code>std::sort</code> 比较器中。
现在改为引用捕获。排序同步完成，数组在整个调用期间存活；比较函数、候选顺序、优先级和
tie-break 均未改变。提交：<code>26f459e3</code>。</p>
<div class="card scroll"><table><thead><tr><th>版本</th><th>含义</th><th>库 SHA-256</th><th>源代码差异</th></tr></thead>
<tbody>{''.join(version_rows)}</tbody></table></div>
<h2>六组配对数据</h2><div class="card scroll"><table><thead><tr><th>组</th><th>顺序</th>
<th>按值捕获 A / 秒</th><th>引用捕获 B / 秒</th><th>A−B / 秒</th></tr></thead>
<tbody>{''.join(pair_rows)}</tbody></table></div>
<p class="note">每组交替 A→B、B→A；每个版本另有一次预热。启动前选择逻辑 CPU
{manifest['selected_cpu']}，同物理核另一线程为 {manifest['smt_sibling']}；启动前两线程平均忙碌
{cpu_selection['selected']['mean_pair_busy']:.2f}%。运行时所有 RayTracer 线程均核验绑定在同一逻辑核，
测量块中同核另一线程平均忙碌最高 {max(item['sibling_busy_mean'] for item in measured):.2f}%。</p>
<h2>正确性边界</h2><p>14 次运行均为 {correctness['cycles']:,} 模拟周期、
{correctness['commits']:,} 次 result commit、{correctness['event_count']:,} 条选定边界事件；
事件顺序 SHA-256 和图像 SHA-256 全部一致。该结果只覆盖 scene 1 + shader 18、32×16、两次采样、
1 SM、Context480 + Private139 B4。它证明这两处复制可安全删除并在该负载显著提速，不能直接外推其他场景。</p>
<p class="note">原始证据：<code>{html.escape(str(args.evidence.resolve()))}</code>。A/B 均关闭 host profiler 和
列表诊断；主工作树已有的未提交倒数计算改动未进入两个构建。</p></main></body></html>'''
(args.doc / "priority_array_capture_ab_20260923.html").write_text(page)
print(json.dumps(metrics, indent=2))
