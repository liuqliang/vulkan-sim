#!/usr/bin/env python3
"""Render the Task 01 temporary-list optimization decision."""
from html import escape as esc
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "doc"
d = json.loads((DOC / "private139_list_optimization_01_20260924.json").read_text())


def metric(exp, key):
    row = exp["result"]["statistics"][key]
    return (
        f"{row['baseline_mean_seconds']:.3f} → "
        f"{row['candidate_mean_seconds']:.3f} 秒，"
        f"{row['candidate_change_pct']:+.2f}%，"
        f"{row['candidate_wins']}/{row['pair_count']} 更快，"
        f"95% 区间 [{row['candidate_minus_baseline_95ci_seconds'][0]:+.3f}, "
        f"{row['candidate_minus_baseline_95ci_seconds'][1]:+.3f}] 秒"
    )


def pair_rows(exp):
    rows = []
    for row in exp["result"]["pairs"]:
        a, b = row["A"], row["B"]
        rows.append(
            f"<tr><td>{row['pair']} / {row['order']}</td><td>{row['cpu']}</td>"
            f"<td>{a['user_seconds']:.2f}</td><td>{b['user_seconds']:.2f}</td>"
            f"<td>{b['user_seconds'] - a['user_seconds']:+.2f}</td>"
            f"<td>{a['wall_seconds']:.2f}</td><td>{b['wall_seconds']:.2f}</td>"
            f"<td>{b['wall_seconds'] - a['wall_seconds']:+.2f}</td></tr>"
        )
    return "".join(rows)


capacity, order = d["experiments"]
corr = capacity["result"]["correctness"]
limits = "".join(f"<li>{esc(x)}</li>" for x in d["limitations"])
style = """
:root{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#9b6a08;--red:#a34738;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,main,nav{max-width:1160px;margin:auto}header{padding:42px 24px 24px}main{padding:0 24px 50px}nav{padding:0 24px 16px;display:flex;gap:14px;flex-wrap:wrap}a{color:var(--blue)}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:34px}.eyebrow{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px}.metric{font-size:29px;font-weight:800}.neutral{color:var(--gold)}.bad{color:var(--red)}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;background:#fff}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}.rejected{border-left:4px solid var(--red)}.decision{border-left:4px solid var(--green)}code{font-size:13px}ul{padding-left:22px}@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
"""
page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务 01 · Private139 临时列表实验</title><style>{style}</style></head><body>
<header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 01</div><h1>临时列表的两个候选都不合入</h1><p>先测只复用 vector 容量，再测仅对 INHERIT waiting 顺序按成员增删失效的缓存。两者均保持模拟周期、候选集合和仲裁规则；固定 CPU 配对没有证明墙钟改善。</p></header>
<nav><a href="host_sim_redundant_work_plan.html#task-01">返回问题计划</a><a href="#capacity">容量复用</a><a href="#order">顺序缓存</a><a href="#decision">结论</a><a href="host_list_audit_20260922.html">原始列表诊断</a><a href="private139_list_optimization_01_20260924.json">下载 JSON</a></nav><main>
<div class="grid"><div class="card"><div class="muted">容量复用 · 用户态</div><div class="metric bad">{capacity['result']['statistics']['user_cpu']['candidate_change_pct']:+.2f}%</div><div>{capacity['result']['statistics']['user_cpu']['candidate_wins']}/6 更快</div></div><div class="card"><div class="muted">顺序缓存 · 墙钟</div><div class="metric neutral">{order['result']['statistics']['wall']['candidate_change_pct']:+.2f}%</div><div>{order['result']['statistics']['wall']['candidate_wins']}/6 更快</div></div><div class="card"><div class="muted">顺序缓存 · 系统态</div><div class="metric bad">{order['result']['statistics']['system_cpu']['candidate_change_pct']:+.2f}%</div><div>0/6 更快，区间不跨 0</div></div></div>
<section id="capacity"><h2>01a：只复用五个临时 vector 的容量</h2><div class="callout rejected"><strong>撤回。</strong> {esc(capacity['implementation'])}</div><p>用户态：{metric(capacity, 'user_cpu')}；墙钟：{metric(capacity, 'wall')}。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th></tr></thead><tbody>{pair_rows(capacity)}</tbody></table></div></section>
<section id="order"><h2>01c：按 ready 列表增删失效的 INHERIT 顺序缓存</h2><div class="callout rejected"><strong>撤回。</strong> {esc(order['implementation'])}</div><p>用户态：{metric(order, 'user_cpu')}；墙钟：{metric(order, 'wall')}；系统态：{metric(order, 'system_cpu')}。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th></tr></thead><tbody>{pair_rows(order)}</tbody></table></div></section>
<section id="decision"><h2>结论</h2><div class="callout decision"><strong>主代码不改。</strong> 原始 1.37 秒排序估计是在比较器按值复制 256 项优先级数组之前测得；任务 02a 已经消除了主要成本。当前容量复用没有收益，顺序缓存也没有改善墙钟并增加系统态 CPU，因此新增失效计数和缓存容器不划算。</div><p>两组实验的所有有效运行都保持 {corr['cycles']:,} 模拟周期、{corr['commits']:,} 次 result commit、{corr['event_count']:,} 条边界事件及顺序、PPM 和 {corr['stats_count']} 行普通统计完全一致。</p><ul>{limits}</ul></section>
</main></body></html>"""
out = DOC / "private139_list_optimization_01_20260924.html"
out.write_text(page)
print("Rendered", out)
