#!/usr/bin/env python3
"""Render task 03a completion-polling diagnostic and paired A/B evidence."""
from html import escape as esc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "doc"
data = json.loads((DOC / "completion_polling_03a_20260923.json").read_text())
diag = data["diagnostic"]
perf = data["performance"]
wall = perf["wall_seconds"]
user = perf["user_seconds"]
correct = data["correctness"]
post = data["post_optimization_profile"]

rows = []
for p in perf["pairs"]:
    wall_delta = p["candidate_wall_seconds"] - p["baseline_wall_seconds"]
    user_delta = p["candidate_user_seconds"] - p["baseline_user_seconds"]
    noisy = max(p["baseline_sibling_busy_pct"], p["candidate_sibling_busy_pct"]) > 10
    rows.append(
        f'<tr class="{"noisy" if noisy else "quiet"}"><td>{p["block"]} · {p["order"]}</td>'
        f'<td>{p["baseline_wall_seconds"]:.2f}</td><td>{p["candidate_wall_seconds"]:.2f}</td><td>{wall_delta:+.2f}</td>'
        f'<td>{p["baseline_user_seconds"]:.2f}</td><td>{p["candidate_user_seconds"]:.2f}</td><td>{user_delta:+.2f}</td>'
        f'<td>{p["baseline_sibling_busy_pct"]:.1f}% / {p["candidate_sibling_busy_pct"]:.1f}%</td></tr>'
    )

ci = user["paired_95ci_seconds"]
packet_ratio = diag["old_candidate_full_packet_queries"] / diag["packet_validation_calls"]
stage_rows = "".join(
    f"<tr><td>{esc(name.replace('_', ' '))}</td><td>{value:,}</td></tr>"
    for name, value in diag["estimated_tsc_cycles"].items()
)
limitations = "".join(f"<li>{esc(x)}</li>" for x in data["limitations"])

style = '''
:root{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#a66a00;--paper:#f4f7f9}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}
header,main,nav{max-width:1120px;margin:auto}header{padding:42px 24px 26px}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:34px}h3{margin-bottom:6px}p{max-width:920px}.eyebrow{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}
nav{padding:0 24px 14px;display:flex;gap:14px;flex-wrap:wrap}nav a,a{color:var(--blue)}main{padding:0 24px 50px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card,.callout{background:white;border:1px solid var(--line);border-radius:10px;padding:18px}.metric{font-size:28px;font-weight:800}.muted{color:var(--muted)}.good{color:var(--green)}.warn{color:var(--gold)}table{width:100%;border-collapse:collapse;background:white}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}tr.noisy{background:#fff5df}tr.quiet{background:#f1faf6}code{font-size:13px}.flow{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:14px;margin:16px 0}.flow .arrow{font-size:28px;color:var(--blue);font-weight:800}.flow .card{height:100%}ul{padding-left:22px}@media(max-width:760px){.grid,.flow{grid-template-columns:1fr}.flow .arrow{transform:rotate(90deg);text-align:center}h1{font-size:28px}}
'''

page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务 03a · completion 轻量轮询</title><style>{style}</style></head><body>
<header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 03a</div><h1>等待阶段只查状态，完成时再构造完整返回包</h1><p>诊断先回答“每周期到底重复了什么”，随后在不改变模拟时序和仲裁结果的前提下缩小轮询数据。</p></header>
<nav><a href="host_sim_redundant_work_plan.html#task-03">返回问题计划</a><a href="#diagnostic">重复工作</a><a href="#change">修改</a><a href="#ab">A/B 结果</a><a href="#post-profile">修改后占比</a><a href="#correctness">正确性</a><a href="completion_polling_03a_20260923.json">下载完整 JSON</a></nav><main>
<div class="grid"><div class="card"><div class="muted">旧版完整 packet 查询</div><div class="metric">{diag['old_candidate_full_packet_queries']:,}</div><div>实际验证 {diag['packet_validation_calls']} 个，约 {packet_ratio:,.0f}:1</div></div>
<div class="card"><div class="muted">6 组 · 用户态 CPU</div><div class="metric good">-{user['mean_reduction_pct']:.2f}%</div><div>{user['baseline_mean']:.3f} → {user['candidate_mean']:.3f} 秒，6/6 更快</div></div>
<div class="card"><div class="muted">修改后 completion 占比</div><div class="metric good">{post['candidate']['completion_share_total_pct']:.2f}%</div><div>修改前 {post['baseline']['completion_share_total_pct']:.2f}%，采样耗时下降 {post['completion_estimated_cpu_reduction_pct']:.1f}%</div></div></div>
<section id="diagnostic"><h2>重复工作发生在“还没完成”的等待阶段</h2><p>资格运行访问 resident warp {diag['warp_visits']:,} 次，其中候选 completion 查询 {diag['old_candidate_full_packet_queries']:,} 次；最终只有 {diag['packet_validation_calls']} 个包进入内容验证。旧接口每次都清零并填充包含 lane 内容的完整快照，绝大多数结果随后只用于读取几个完成标志。</p>
<div class="scroll"><table><thead><tr><th>采样外推阶段</th><th>TSC cycle</th></tr></thead><tbody>{stage_rows}</tbody></table></div><p class="muted">TSC 是采样外推，用于定位相对热点；阶段存在嵌套，不能相加，也不能直接当作墙钟收益。</p></section>
<section id="change"><h2>接口分成两步</h2><div class="flow"><div class="card"><h3>等待时</h3><p>查询 enabled、found、完成 mask、scoreboard 状态和 generation。没有 lane packet，也不做整包清零。</p></div><div class="arrow">→</div><div class="card"><h3>全部 lane 完成后</h3><p>只在这一刻构造完整 completion packet，沿用原验证、handoff、shader 唤醒和日志路径。</p></div></div>
<p>同一次 warp 检查中的 synthetic completion event 只查找一次并复用；release identity 的 completion status 每周期只查询一次。模拟周期、资源、仲裁、返回对象和日志内容没有改变。</p></section>
<section id="ab"><h2>固定条件的交替 A/B</h2><p>六个 block 按 AB、BA 交替，同一物理 CPU 上一次只跑一个仿真。用户态 CPU 时间平均减少 {-user['candidate_minus_baseline_mean']:.3f} 秒，配对 95% 区间为减少 {-ci[1]:.3f}–{-ci[0]:.3f} 秒。墙钟平均减少 {-wall['candidate_minus_baseline_mean']:.3f} 秒，但其区间包含零，因此不把墙钟数据单独当作确定性证明。</p>
<div class="callout"><strong>主机负载边界：</strong>{esc(perf['host_control'])} 黄色行表示任一版本运行时 SMT 兄弟线程平均负载超过 10%，用于展示干扰，不用于删样本。</div>
<div class="scroll"><table><thead><tr><th>block / 次序</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>兄弟线程 A / B</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section id="post-profile"><h2>为什么暂不继续做事件集合</h2><p>在同一逻辑 CPU 20 上背靠背运行修改前后的 1/256 阶段采样。completion 阶段从约 {post['baseline']['completion_estimated_cpu_ns']/1e6:.1f} ms（{post['baseline']['completion_share_total_pct']:.2f}%）降到 {post['candidate']['completion_estimated_cpu_ns']/1e6:.1f} ms（{post['candidate']['completion_share_total_pct']:.2f}%）。</p><div class="callout"><strong>决策：</strong>每周期 resident-warp 循环仍存在，但这个资格负载中的剩余上限只有约 1.5%。事件集合需要覆盖发布、访存返回、固定到期、scoreboard 反压和 warp 编号复用，当前收益不足以支持这项复杂度。若更大负载重新显示它是热点，再重开任务 03。</div></section>
<section id="correctness"><h2>正确性与剩余工作</h2><div class="grid"><div class="card"><h3>模拟结果</h3><p>{correct['gpu_sim_cycle']:,} 周期；{correct['result_commits']:,} 次 result commit；{correct['selected_boundary_events']:,} 条选定边界事件。事件顺序摘要和图像摘要全部一致。</p></div><div class="card"><h3>验证范围</h3><p>{esc(correct['runs'])}。合入主工作树后再次构建并运行，周期、事件和图像仍一致。</p></div><div class="card"><h3>任务 03 已收口</h3><p>resident-warp 循环仍存在，但修改后只占采样总 CPU 的 1.49%。下一步转到 result address/apply 重试拆分。</p></div></div>
<p>实现提交：<code>{data['code_commit'][:8]}</code>。主工作树原有的 reciprocal 候选修改未进入该提交，并在合入与构建后继续保留。</p><h3>结论边界</h3><ul>{limitations}</ul></section></main></body></html>'''

(DOC / "completion_polling_03a_20260923.html").write_text(page)
print("Rendered", DOC / "completion_polling_03a_20260923.html")
