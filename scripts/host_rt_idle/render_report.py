#!/usr/bin/env python3
"""Render Task 08 PMU and RT-component idle-call evidence."""
from html import escape as esc
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "doc"
d = json.loads((DOC / "rt_idle_components_08_20260924.json").read_text())


def pair_rows(section):
    rows = []
    for row in section["pairs"]:
        a, b = row["A"], row["B"]
        rows.append(
            f"<tr><td>{row['pair']} · {row['order']}</td><td>{row['cpu']}</td>"
            f"<td>{a['user_seconds']:.2f}</td><td>{b['user_seconds']:.2f}</td>"
            f"<td>{b['user_seconds']-a['user_seconds']:+.2f}</td>"
            f"<td>{a['wall_seconds']:.2f}</td><td>{b['wall_seconds']:.2f}</td>"
            f"<td>{b['wall_seconds']-a['wall_seconds']:+.2f}</td></tr>"
        )
    return "".join(rows)


def metric_text(section, key):
    value = section["statistics"][key]
    return (
        f"{value['baseline_mean_seconds']:.3f} → "
        f"{value['candidate_mean_seconds']:.3f} 秒；"
        f"{value['candidate_wins']}/{value['pair_count']} 更快；"
        f"95% 区间 {value['candidate_minus_baseline_95ci_seconds'][0]:.3f} "
        f"到 {value['candidate_minus_baseline_95ci_seconds'][1]:.3f} 秒"
    )


component_rows = "".join(
    f"<tr><td>{esc(row['name'])}</td><td>{row['progress_calls']:,}</td>"
    f"<td>{row['no_progress_calls']:,}</td>"
    f"<td>{row['no_progress_estimated_ms']:.1f} ms</td>"
    f"<td>{row['no_progress_share_pct']:.2f}%</td></tr>"
    for row in d["component_activity"]
)
driver_profile_rows = "".join(
    f"<tr><td>{esc(row['name'])}</td>"
    f"<td>{row['baseline_estimated_ms']:.1f} ms</td>"
    f"<td>{row['candidate_estimated_ms']:.1f} ms</td>"
    f"<td>{row['change_pct']:+.2f}%</td></tr>"
    for row in d["driver_profile"]
)
limits = "".join(f"<li>{esc(item)}</li>" for item in d["limitations"])

style = """
:root{--ink:#172b3a;--muted:#5c7080;--line:#d9e2e8;--blue:#176b87;--green:#16735c;--gold:#9b6a08;--red:#a34738;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,main,nav{max-width:1160px;margin:auto}header{padding:42px 24px 24px}main{padding:0 24px 50px}nav{padding:0 24px 16px;display:flex;gap:14px;flex-wrap:wrap}a{color:var(--blue)}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:34px}.eyebrow{font-weight:800;letter-spacing:.12em;color:var(--blue);font-size:12px}.grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:18px}.metric{font-size:29px;font-weight:800}.good{color:var(--green)}.warn{color:var(--gold)}.bad{color:var(--red)}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px}table{width:100%;border-collapse:collapse;background:#fff}th,td{padding:9px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}.decision{border-left:4px solid var(--green)}.rejected{border-left:4px solid var(--red)}.defer{border-left:4px solid var(--gold)}code{font-size:13px}ul{padding-left:22px}@media(max-width:760px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
"""

root_u = d["root_ab"]["statistics"]["user_cpu"]
root_w = d["root_ab"]["statistics"]["wall"]
driver_u = d["driver_ab"]["statistics"]["user_cpu"]
driver_w = d["driver_ab"]["statistics"]["wall"]
rejected = d["rejected_experiments"][1]
c = d["correctness"]

page = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>任务 08 · RT 空周期优化</title><style>{style}</style></head><body>
<header><div class="eyebrow">VULKAN-SIM / HOST SPEED / TASK 08</div><h1>区分空转与等待，只跳过确定无工作的 RT 调用</h1><p>采样先区分“本周期没有推进”和“组件确实没有可处理状态”。Root 使用已计算的调度选择做门控；Instance 与 Primitive 在驱动器内部确认流水线为空且目标队列没有 ready 请求后快速返回。</p></header>
<nav><a href="host_sim_redundant_work_plan.html#task-08">返回问题计划</a><a href="#decision">结论</a><a href="#activity">活动统计</a><a href="#root">Root A/B</a><a href="#drivers">执行单元 A/B</a><a href="#rejected">撤回实验</a><a href="rt_idle_components_08_20260924.json">下载 JSON</a></nav><main>
<div class="grid"><div class="card"><div class="muted">Root gate · 用户态 CPU</div><div class="metric good">-{root_u['reduction_pct']:.2f}%</div><div>{root_u['candidate_wins']}/{root_u['pair_count']} 更快，区间不跨 0</div></div><div class="card"><div class="muted">Instance/Primitive · 用户态 CPU</div><div class="metric good">-{driver_u['reduction_pct']:.2f}%</div><div>{driver_u['candidate_wins']}/{driver_u['pair_count']} 更快，区间不跨 0</div></div><div class="card"><div class="muted">PMU finalize</div><div class="metric warn">{d['pmu']['baseline_share_pct']:.2f}%</div><div>占比低，保留现状</div></div></div>
<section id="decision"><h2>保留的改动</h2><div class="callout decision"><strong>Root：</strong>复用本周期已经计算的 scheduler 选择。Node 目标既没有 bypass winner，也没有 table winner 时，不进入 root scheduler。Root 阶段画像 {d['root_profile']['baseline_estimated_ms']:.1f} → {d['root_profile']['candidate_estimated_ms']:.1f} ms，下降 {d['root_profile']['stage_reduction_pct']:.1f}%。</div><div class="callout decision"><strong>Instance / Primitive：</strong>流水线或执行单元为空，且相应目标队列没有 ready 包时，只更新原有周期记账并返回；有未到期操作、待提交结果或 ready 请求时仍执行完整路径。</div><div class="callout defer"><strong>PMU 不改：</strong>{esc(d['pmu']['reason'])}</div></section>
<section id="activity"><h2>为什么“没有推进”不等于空闲</h2><p>下表来自默认关闭的采样 profiler。no-progress 包含两类情况：真正没有工作，以及已有操作仍在等到期周期或下游资源。因此这些数字只用于定位，不能直接作为跳过条件。</p><div class="scroll"><table><thead><tr><th>组件</th><th>有推进样本</th><th>无推进样本</th><th>无推进推算时间</th><th>总 CPU 占比</th></tr></thead><tbody>{component_rows}</tbody></table></div></section>
<section id="root"><h2>Root gate：六组低干扰配对</h2><p>用户态：{metric_text(d['root_ab'], 'user_cpu')}；墙钟：{metric_text(d['root_ab'], 'wall')}。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th></tr></thead><tbody>{pair_rows(d['root_ab'])}</tbody></table></div></section>
<section id="drivers"><h2>Instance / Primitive 快速返回：六组低干扰配对</h2><p>用户态：{metric_text(d['driver_ab'], 'user_cpu')}；墙钟：{metric_text(d['driver_ab'], 'wall')}。</p><div class="scroll"><table><thead><tr><th>对 / 次序</th><th>CPU</th><th>A 用户态</th><th>B 用户态</th><th>B−A</th><th>A 墙钟</th><th>B 墙钟</th><th>B−A</th></tr></thead><tbody>{pair_rows(d['driver_ab'])}</tbody></table></div><h3>采样阶段变化</h3><div class="scroll"><table><thead><tr><th>阶段</th><th>基线</th><th>候选</th><th>变化</th></tr></thead><tbody>{driver_profile_rows}</tbody></table></div></section>
<section id="rejected"><h2>撤回的实验</h2><div class="callout rejected"><strong>Node wrapper 前置检查：</strong>{esc(d['rejected_experiments'][0]['evidence'])}</div><div class="callout rejected"><strong>Instance / Primitive wrapper 前置检查：</strong>{esc(rejected['evidence'])} 六组平均慢 {rejected['user_change_pct']:.2f}%，仅 {rejected['candidate_wins']}/{rejected['pair_count']} 更快，因此不合入。</div></section>
<section id="correctness"><h2>正确性与边界</h2><p>主仓库完整构建和合并态复跑通过：{c['cycles']:,} 周期、{c['instructions']:,} 条指令、{c['result_commits']:,} 次 result commit、{c['selected_boundary_events']:,} 条选定边界事件及顺序、PPM 和 {c['ordinary_stats_lines']} 行普通统计完全一致。合入提交为 <code>{d['commits']['root_merged_main']}</code> 与 <code>{d['commits']['drivers_merged_main']}</code>。</p><ul>{limits}</ul></section>
</main></body></html>"""

out = DOC / "rt_idle_components_08_20260924.html"
out.write_text(page)
print("Rendered", out)
