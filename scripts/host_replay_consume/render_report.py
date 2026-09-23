#!/usr/bin/env python3
"""Render task 07 replay-consume profiling and compact-log evidence."""
from html import escape as esc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "doc"
d = json.loads((DOC / "replay_consume_07_20260923.json").read_text())
u = d["statistics"]["user_cpu"]
w = d["statistics"]["wall"]
s = d["statistics"]["system_cpu"]
o = d["output"]
c = d["correctness"]

pair_rows = []
for row in d["pairs"]:
    a, b = row["A"], row["B"]
    pair_rows.append(
        f"<tr><td>{row['pair']} · {row['order']}</td><td>{row['cpu']}</td>"
        f"<td>{a['user_seconds']:.2f}</td><td>{b['user_seconds']:.2f}</td>"
        f"<td>{b['user_seconds']-a['user_seconds']:+.2f}</td>"
        f"<td>{a['system_seconds']:.2f}</td><td>{b['system_seconds']:.2f}</td>"
        f"<td>{b['system_seconds']-a['system_seconds']:+.2f}</td>"
        f"<td>{a['request_offer_lines']:,}</td><td>{b['request_offer_lines']:,}</td></tr>"
    )

stage_rows = "".join(
    f"<tr><td>{esc(row['name'])}</td><td>{row['estimated_ms']:.1f} ms</td>"
    f"<td>{row['share_pct']:.2f}%</td><td>{esc(row['meaning'])}</td></tr>"
    for row in d["profile"]["consume_breakdown"]
)
cache_rows = "".join(
    f"<tr><td>{esc(row['name'])}</td><td>{row['estimated_ms']:.1f} ms</td>"
    f"<td>{row['share_pct']:.2f}%</td><td>{esc(row['decision'])}</td></tr>"
    for row in d["profile"]["l1d_breakdown"]
)
limits = "".join(f"<li>{esc(item)}</li>" for item in d["limitations"])

style = """
:root{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#9b6a08;--red:#a34738;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,main,nav{max-width:1160px;margin:auto}header{padding:42px 24px 24px}main{padding:0 24px 50px}nav{padding:0 24px 16px;display:flex;gap:14px;flex-wrap:wrap}a{color:var(--blue)}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:34px}.eyebrow{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px}.metric{font-size:29px;font-weight:800}.good{color:var(--green)}.warn{color:var(--gold)}.bad{color:var(--red)}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;background:#fff}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}.wide td:last-child,.wide th:last-child{text-align:left;white-space:normal;min-width:290px}code{font-size:13px}ul{padding-left:22px}.decision{border-left:4px solid var(--green)}.rejected{border-left:4px solid var(--gold)}@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
"""

page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务 07 · Replay consume 与日志</title><style>{style}</style></head><body>
<header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 07</div><h1>Replay consume：保留真实 Cache 工作，收敛重复累计日志</h1><p>子阶段画像把请求准备、L1D 接入、Cache 操作、统计和输出分开。结果否定了“失败请求每周期反复构造 mem_fetch”的假设；可删除的明确重复工作是 compact 模式下的中间累计快照。</p></header>
<nav><a href="host_sim_redundant_work_plan.html#task-07">返回问题计划</a><a href="#finding">结论</a><a href="#profile">子阶段画像</a><a href="#counters">请求计数</a><a href="#ab">A/B</a><a href="#correctness">正确性</a><a href="replay_consume_07_20260923.json">下载 JSON</a></nav><main>
<div class="grid"><div class="card"><div class="muted">累计请求日志</div><div class="metric good">{o['baseline_lines']:,} → {o['candidate_lines']}</div><div>保留最终累计值；输出减少 {o['byte_reduction_pct']:.2f}%</div></div><div class="card"><div class="muted">系统态 CPU</div><div class="metric good">-{s['reduction_pct']:.2f}%</div><div>{s['baseline_mean_seconds']:.3f} → {s['candidate_mean_seconds']:.3f} 秒，95% 区间不跨 0</div></div><div class="card"><div class="muted">总用户态 CPU</div><div class="metric warn">-{u['reduction_pct']:.2f}%</div><div>{u['candidate_wins']}/{u['pair_count']} 更快，但 95% 区间跨 0，不能确认总加速</div></div></div>
<section id="finding"><h2>结论</h2><div class="callout decision"><strong>保留 L1D / Cache 路径。</strong> {d['counters']['accepted_count']:,} 次接受恰好对应 {d['counters']['real_mem_fetch_count']:,} 次真实 mem_fetch 和 {d['counters']['cache_request_count']:,} 次 Cache 请求；reservation fail 与 HIT_RESERVED 拒绝均为 0。它们是模拟硬件必须执行的工作。</div><div class="callout rejected"><strong>否定原假设。</strong> {d['counters']['rejected_count']:,} 次拒绝中，{d['counters']['l1d_request_arbiter_blocked_count']:,} 次在 L1D 仲裁前端被挡住，没有创建 mem_fetch 或调用 Cache。失败请求并未在 Cache 后端反复重建。</div><p>修改只影响观察输出：compact runtime logging 开启时不再输出前 4,096 个累计快照，在进程正常退出或两个 kernel-limit <code>_Exit</code> 点输出每个 owner SM 的最终累计值。非 compact 模式继续按原限制输出。</p></section>
<section id="profile"><h2>Replay consume 子阶段画像</h2><p>下表是采样推算 CPU 时间。层级存在嵌套，带更多计时点的诊断会增加时钟读取开销，因此用于定位，不用于相加预测总体加速。</p><div class="scroll"><table class="wide"><thead><tr><th>子阶段</th><th>推算时间</th><th>总周期 CPU 占比</th><th>含义</th></tr></thead><tbody>{stage_rows}</tbody></table></div><h3>L1D 后端进一步拆分</h3><div class="scroll"><table class="wide"><thead><tr><th>子阶段</th><th>推算时间</th><th>总周期 CPU 占比</th><th>处理决定</th></tr></thead><tbody>{cache_rows}</tbody></table></div></section>
<section id="counters"><h2>最终累计请求计数</h2><div class="grid"><div class="card"><div class="muted">发起 / 接受 / 拒绝</div><div class="metric">{d['counters']['offered_count']:,}</div><p>{d['counters']['accepted_count']:,} 接受；{d['counters']['rejected_count']:,} 拒绝。</p></div><div class="card"><div class="muted">Cache hit / miss</div><div class="metric">{d['counters']['cache_hit_count']:,} / {d['counters']['cache_miss_count']:,}</div><p>合计等于全部真实 Cache 请求。</p></div><div class="card"><div class="muted">问题性 Cache 重试</div><div class="metric good">0</div><p>reservation fail、HIT_RESERVED 拒绝和异常状态拒绝均为 0。</p></div></div></section>
<section id="ab"><h2>六组低干扰配对 A/B</h2><p>用户态 CPU 平均 {u['baseline_mean_seconds']:.3f} → {u['candidate_mean_seconds']:.3f} 秒，候选减基线的 95% 区间为 {u['candidate_minus_baseline_95ci_seconds'][0]:.3f} 到 {u['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒；墙钟平均 {w['baseline_mean_seconds']:.3f} → {w['candidate_mean_seconds']:.3f} 秒，区间为 {w['candidate_minus_baseline_95ci_seconds'][0]:.3f} 到 {w['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒。二者都跨 0，只能记为“总加速未确认”。系统态 CPU 的区间为 {s['candidate_minus_baseline_95ci_seconds'][0]:.3f} 到 {s['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒，反映减少大输出和 flush 的确定收益。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 系统态</th><th>B 系统态</th><th>B−A</th><th>A 日志行</th><th>B 日志行</th></tr></thead><tbody>{''.join(pair_rows)}</tbody></table></div></section>
<section id="correctness"><h2>正确性与边界</h2><p>主分支完整构建和合并后复跑通过：{c['cycles']:,} 周期、{c['instructions']:,} 条指令、{c['result_commits']:,} 次 result commit、{c['selected_boundary_events']:,} 条选定边界事件及顺序、PPM、{c['ordinary_stats_lines']} 行普通统计完全一致。最终累计行中的 {d['counters']['offered_count']:,}/{d['counters']['accepted_count']:,}/{d['counters']['rejected_count']:,} 等计数与修改前最后一个累计快照一致。实现提交 <code>{d['commits']['merged_main']}</code>。</p><ul>{limits}</ul></section>
</main></body></html>"""

out = DOC / "replay_consume_07_20260923.html"
out.write_text(page)
print("Rendered", out)
