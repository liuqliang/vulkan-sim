#!/usr/bin/env python3
"""Render task 06 legacy-warp scan/copy evidence."""
from html import escape as esc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "doc"
d = json.loads((DOC / "legacy_warp_scan_06_20260923.json").read_text())
u = d["statistics"]["user_cpu"]
w = d["statistics"]["wall"]
p = d["profile"]
c = d["correctness"]

rows = []
for x in d["pairs"]:
    a, b = x["A"], x["B"]
    rows.append(
        f"<tr><td>{x['pair']} · {x['order']}</td><td>{x['cpu']}</td>"
        f"<td>{a['user_seconds']:.2f}</td><td>{b['user_seconds']:.2f}</td>"
        f"<td>{b['user_seconds']-a['user_seconds']:+.2f}</td>"
        f"<td>{a['wall_seconds']:.2f}</td><td>{b['wall_seconds']:.2f}</td>"
        f"<td>{b['wall_seconds']-a['wall_seconds']:+.2f}</td>"
        f"<td>{a['sibling_busy_mean_pct']:.2f}% / {b['sibling_busy_mean_pct']:.2f}%</td></tr>"
    )

limits = "".join(f"<li>{esc(x)}</li>" for x in d["limitations"])
style = """
:root{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#9b6a08;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,main,nav{max-width:1120px;margin:auto}header{padding:42px 24px 24px}main{padding:0 24px 50px}nav{padding:0 24px 16px;display:flex;gap:14px;flex-wrap:wrap}a{color:var(--blue)}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:34px}.eyebrow{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px}.metric{font-size:29px;font-weight:800}.good{color:var(--green)}.warn{color:var(--gold)}.muted{color:var(--muted)}.flow{display:grid;grid-template-columns:1fr auto 1fr;gap:14px;align-items:center}.arrow{font-size:28px;color:var(--blue)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;background:#fff}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}code{font-size:13px}ul{padding-left:22px}.bar{height:8px;background:#dfe8ed;border-radius:8px;overflow:hidden}.bar span{display:block;height:100%;background:var(--green)}@media(max-width:760px){.grid,.flow{grid-template-columns:1fr}.arrow{text-align:center;transform:rotate(90deg)}h1{font-size:28px}}
"""

page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务 06 · 旧路径 warp 扫描</title><style>{style}</style></head><body>
<header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 06</div><h1>新路径不再反复扫描空的旧式 warp 状态</h1><p>资格负载只发出 V0.5 的 submit/retire 子操作。旧式 TRACE_RAY、coherence 或旧访存队列出现时，完整旧路径仍照常执行。</p></header>
<nav><a href="host_sim_redundant_work_plan.html#task-06">返回问题计划</a><a href="#audit">命中量</a><a href="#change">修改</a><a href="#ab">A/B</a><a href="#profile">阶段画像</a><a href="#correctness">正确性</a><a href="legacy_warp_scan_06_20260923.json">下载 JSON</a></nav><main>
<div class="grid"><div class="card"><div class="muted">用户态 CPU</div><div class="metric good">-{u['reduction_pct']:.2f}%</div><div>{u['baseline_mean_seconds']:.3f} → {u['candidate_mean_seconds']:.3f} 秒，{u['candidate_wins']}/{u['pair_count']} 更快</div></div><div class="card"><div class="muted">墙钟时间</div><div class="metric good">-{w['reduction_pct']:.2f}%</div><div>{w['baseline_mean_seconds']:.3f} → {w['candidate_mean_seconds']:.3f} 秒，{w['candidate_wins']}/{w['pair_count']} 更快</div></div><div class="card"><div class="muted">两个目标阶段合计</div><div class="metric good">-{p['combined']['reduction_pct']:.2f}%</div><div>{p['combined']['baseline_estimated_ms']:.1f} → {p['combined']['candidate_estimated_ms']:.1f} ms</div></div></div>
<section id="audit"><h2>实际命中量</h2><div class="callout"><strong>没有复制正在工作的 V0.5 warp。</strong> 当前 run 的旧式 RT 访存、求交阶段、写队列和 store 周期均为零；旧 scheduler 每周期做的工作，是逐 lane 检查后再次确认这些状态为空。</div><div class="grid"><div class="card"><h3>当前主路径</h3><p><code>RT_CORE_SUBOP_SUBMIT</code> 与 <code>RT_CORE_SUBOP_RETIRE_CONTEXT</code>，不构造旧 per-thread RT memory state。</p></div><div class="card"><h3>旧路径触发</h3><p><code>TRACE_RAY</code> ingress、coherence engine，或旧 memory/store queue 非空时，门控立即转入原代码。</p></div><div class="card"><h3>统计对照</h3><p>旧 RT 统计逐行一致；优化路径直接累计原有 <code>warp_stalled/trace_complete</code> bucket。</p></div></div></section>
<section id="change"><h2>修改边界</h2><div class="flow"><div class="card"><h3>V0.5 新路径</h3><p><code>request_state</code> 跳过旧求交延迟、active-thread 和 unique-address 扫描；<code>memory_schedule</code> 跳过旧选择、复制、移除、回插和 cache cycle。</p></div><div class="arrow">↔</div><div class="card"><h3>兼容路径</h3><p>一个计数器记录活动的旧式 TRACE_RAY warp。它从进入到完成覆盖原路径生命周期，命中时完整执行原扫描、调度和 cache 流程。</p></div></div></section>
<section id="ab"><h2>低干扰配对 A/B</h2><p>六对 AB/BA 交替运行，一次只运行一个仿真。用户态差值 95% 区间为 {u['candidate_minus_baseline_95ci_seconds'][0]:.3f} 到 {u['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒；墙钟差值区间为 {w['candidate_minus_baseline_95ci_seconds'][0]:.3f} 到 {w['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th><th>兄弟线程 A / B</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section id="profile"><h2>目标阶段画像</h2><div class="grid"><div class="card"><h3>request_state</h3><div class="metric good">-{p['request_state']['reduction_pct']:.2f}%</div><p>{p['request_state']['baseline_estimated_ms']:.1f} → {p['request_state']['candidate_estimated_ms']:.1f} ms；占比 {p['request_state']['baseline_share_pct']:.2f}% → {p['request_state']['candidate_share_pct']:.2f}%。</p></div><div class="card"><h3>memory_schedule</h3><div class="metric good">-{p['memory_schedule']['reduction_pct']:.2f}%</div><p>{p['memory_schedule']['baseline_estimated_ms']:.1f} → {p['memory_schedule']['candidate_estimated_ms']:.1f} ms；占比 {p['memory_schedule']['baseline_share_pct']:.2f}% → {p['memory_schedule']['candidate_share_pct']:.2f}%。</p></div><div class="card"><h3>独立控制项</h3><div class="metric">{p['replay_consume_control']['reduction_pct']:+.2f}%</div><p>replay consume 基本不变，说明第 07 项仍是独立热点。</p></div></div></section>
<section id="correctness"><h2>正确性和适用范围</h2><p>{c['cycles']:,} 周期、{c['instructions']:,} 条指令、{c['result_commits']:,} 次 result commit、{c['selected_boundary_events']:,} 条选定边界事件及顺序、PPM、{c['ordinary_stats_lines']} 行普通统计完全一致。主分支构建与复跑通过，实现提交 <code>{d['commits']['merged_main']}</code>。</p><p class="warn">归档的旧 Mesa 驱动需要当前模拟器已经移除的 <code>gpgpusim_setPipelineInfo</code>，因此无法用它运行旧 TRACE_RAY 动态回归；这是既有 ABI 不兼容。完整旧路径仍保留并通过当前工程构建。</p><ul>{limits}</ul></section>
</main></body></html>"""

out = DOC / "legacy_warp_scan_06_20260923.html"
out.write_text(page)
print("Rendered", out)
