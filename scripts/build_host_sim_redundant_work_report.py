#!/usr/bin/env python3
"""Render the reviewed remaining-work plan, also refreshing the profile's audit tab."""
from pathlib import Path
from html import escape as esc
import json
ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'doc'
d = json.loads((DOC / 'host_sim_redundant_work_plan.json').read_text())
task_count = len(d['tasks'])
profile = DOC / 'host_sim_runtime_profile.html'
old = profile.read_text()
style = old.split('<style>', 1)[1].split('</style>', 1)[0]
extra = '''
.flow{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:16px 0}.flow>div{background:#f3f6f9;padding:14px;border-radius:8px}.flow>div:last-child{background:#eaf6f2}.flow small{display:block;color:#586d7b;font-weight:600;margin-bottom:5px}.plan-top td:first-child{white-space:nowrap}.plan-top a{text-decoration:none}.tasksteps{padding-left:22px}.tasksteps li{margin:7px 0}.candidate .problem{font-size:15px}.example{border-left:3px solid #c7d4df;padding-left:12px;color:#526878}.candidate details p{margin:6px 0}.statusline{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.filterbar{display:flex;gap:6px;flex-wrap:wrap}#audit .candidate{scroll-margin-top:80px}#audit .candidate h3{font-size:19px}.verifybox{background:#f7f9fb;padding:16px;border:1px solid #dce4e9;border-radius:8px}#audit ol{margin-top:8px;margin-bottom:8px}@media(max-width:750px){.flow{grid-template-columns:1fr}.candidate{padding:16px}.candidate dl{grid-template-columns:1fr}.plan-top{min-width:600px}}@media print{nav,#filters{display:none}.candidate{break-inside:avoid}body{background:#fff}}
'''
# Explicit marker makes refreshing the generated CSS idempotent.
marker='/* REDUNDANT_WORK_PLAN_STYLE */'
if marker in style:style=style.split(marker)[0]
style += marker + extra
rows=[];articles=[]
for t in d['tasks']:
 color={'confirmed':'blue','measure':'gold','defer':''}[t['state']]
 rows.append(f'<tr><td><a href="#task-{t["id"]}">{t["id"]}</a></td><td><a href="#task-{t["id"]}">{esc(t["title"])}</a></td><td>{esc(t["status"])}</td></tr>')
 steps=''.join('<li>'+esc(x)+'</li>' for x in t['steps'])
 refs='<br>'.join(esc(x) for x in t['refs'])
 measurement=t.get('measurement')
 measured=(f'<div class="callout">{esc(measurement["summary"])} <a href="{esc(measurement["href"])}">查看完整诊断数据</a></div>' if measurement else '')
 articles.append(f'''<article id="task-{t['id']}" class="candidate" data-state="{t['state']}">
<div class="candhead"><h3>{t['id']} · {esc(t['title'])}</h3><span class="pill {color}">{esc(t['status'])}</span></div>
<p class="problem"><strong>当前问题：</strong>{esc(t['problem'])}</p><p class="example"><strong>具体情形：</strong>{esc(t['example'])}</p>
<div class="flow"><div><small>现在怎样执行</small>{esc(t['before'])}</div><div><small>准备怎样修改</small>{esc(t['after'])}</div></div>
{measured}<strong>修改步骤</strong><ol class="tasksteps">{steps}</ol>
<dl><dt>必须保留</dt><dd>{esc(t['keep'])}</dd><dt>怎样验证</dt><dd>{esc(t['verify'])}</dd></dl>
<details><summary>代码位置与证据边界</summary><p>{esc(t['evidence'])}</p><p class="source">{refs}</p></details></article>''')
completed_rows=''.join(
    f'<tr><td>{esc(item["id"])}</td><td>{esc(item["title"])}</td>'
    f'<td>{esc(item["result"])}</td><td><code>{esc(item["commit"])}</code> · '
    f'<a href="{esc(item["href"])}">证据</a></td></tr>'
    for item in d['completed'])
order_items=''.join(f'<li>{esc(item)}</li>' for item in d['recommended_order'])
section=f'''<section id="audit"><h2>当前待解决问题与优化顺序</h2>
<p class="muted">2026-09-24 更新 · {task_count} 个待解决工作组 · 已完成项单独归档</p>
<div class="callout"><strong>任务 01 已完成，候选不合入。</strong> 容量复用没有改善用户态或墙钟；INHERIT waiting 顺序缓存的用户态平均下降 0.48%，但区间跨零，墙钟基本不变，系统态 CPU 增加 6.24%。两项候选均已撤回，主代码保持任务 08 完成后的状态。</div>
<div class="statusline"><span class="pill">当前审计清单已完成</span></div>
<section id="completed"><span id="task-01" aria-hidden="true"></span><span id="task-02" aria-hidden="true"></span><span id="task-03" aria-hidden="true"></span><span id="task-04" aria-hidden="true"></span><span id="task-05" aria-hidden="true"></span><span id="task-06" aria-hidden="true"></span><span id="task-07" aria-hidden="true"></span><span id="task-08" aria-hidden="true"></span><h3>已经完成，不再计入待办</h3><div class="card scroll"><table class="plan-top"><thead><tr><th>编号</th><th>改动</th><th>结果</th><th>提交与证据</th></tr></thead><tbody>{completed_rows}</tbody></table></div></section>
<p class="note">任务 01 至 08 已全部移到完成区；没有保留未验证的候选代码。</p>
<div class="card"><h3>推荐处理顺序</h3><ol class="tasksteps">{order_items}</ol></div>
<div class="card scroll"><table class="plan-top"><thead><tr><th>任务</th><th>要解决的问题</th><th>下一步</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div id="filters" class="toolbar"><div class="filterbar" aria-label="任务类型筛选"><button type="button" data-filter="all" class="active" aria-pressed="true">全部待办 {task_count} 项</button><button type="button" data-filter="confirmed" aria-pressed="false">代码位置明确</button><button type="button" data-filter="measure" aria-pressed="false">先补测量</button><button type="button" data-filter="defer" aria-pressed="false">后置</button></div><span class="note">完成区不受此筛选影响。</span></div>
{''.join(articles)}
<div class="card"><h3>每项的完成标准</h3><p><strong>测量、语义对照和 profiler-off A/B 缺一不可。</strong> 已完成项只有在其他负载中重新成为显著热点时才重开；收益没有超过噪声的候选不进入主代码。</p>
<div class="verifybox"><p><strong>正确性通过：</strong>各任务自己的逐周期对照通过，并在资格负载中保持 233,238 模拟周期、36,864 次 result commit、159,232 条选定边界事件及其顺序、输出图像一致。统计相关修改还要比较统计值，不能只比较图像。这个负载通过不代表已覆盖所有场景。</p><p><strong>性能改善确认：</strong>测前观察 CPU 负载，整组固定同一 CPU 和线程绑定，核验实际线程没有放宽 affinity；新旧版交替运行，日志配置一致。正确性调试与性能运行分开，正式测速关闭额外校验和 profiler，保留所有样本及同核线程负载。</p><p><strong>不下过早结论：</strong>上轮同版本已有约 11%–17% 的耗时波动，不能用一次更快的运行证明收益。没有超过噪声的结果，记为“收益未确认”；必要的后续基础设施单独说明。</p></div>
<p class="note">本页提到的 D 版阶段秒数来自固定 CPU 实验中的一条带 profiler 诊断样本，是采样推算 CPU 时间；父子阶段存在嵌套，既不是可全部消除的时间，也不是预计加速比。任务 01 至 08 均有独立证据；任务 01 的两个候选未进入主代码。</p>
<p><a href="host_sim_redundant_work_plan.html">单独打开本修改计划</a> · <a href="host_sim_redundant_work_plan.md">Markdown 版本</a> · <a href="host_sim_redundant_work_plan.json" download>任务与源码哈希 JSON</a> · <a href="private139_list_optimization_01_20260924.html">01 完整证据</a> · <a href="rt_idle_components_08_20260924.html">08 完整证据</a> · <a href="replay_consume_07_20260923.html">07 完整证据</a> · <a href="legacy_warp_scan_06_20260923.html">06 完整证据</a> · <a href="power_observation_04_20260923.html">04 完整证据</a> · <a href="result_retry_05_20260923.html">05 完整证据</a> · <a href="completion_polling_03a_20260923.html">03 完整证据</a> · <a href="priority_table_view_02b_20260923.html">02b 完整证据</a></p>
<details><summary>本次核对依据</summary><p>当前代码基点：<code>{esc(d['source_commit'])}</code>；任务 01 两项候选：<code>{esc(d['implementation_commits']['01_capacity_reuse_candidate'])}</code> / <code>{esc(d['implementation_commits']['01_inherit_order_cache_candidate'])}</code>；任务 02a 实现提交：<code>{esc(d['implementation_commits']['02a_priority_array_reference_capture'])}</code>；任务 02b 实现提交：<code>{esc(d['implementation_commits']['02b_priority_cache_views'])}</code>；任务 03 实现提交：<code>{esc(d['implementation_commits']['03a_compact_completion_status'])}</code>；任务 05 实现提交：<code>{esc(d['implementation_commits']['05_sparse_result_retry'])}</code>；任务 04 实现提交：<code>{esc(d['implementation_commits']['04_skip_unused_power_observation'])}</code>；任务 06 实现提交：<code>{esc(d['implementation_commits']['06_skip_inactive_legacy_warp_scans'])}</code>；任务 07 实现提交：<code>{esc(d['implementation_commits']['07_profile_replay_consume_and_compact_log'])}</code>；任务 08 Root/driver 实现提交：<code>{esc(d['implementation_commits']['08_root_scheduler_gate'])}</code> / <code>{esc(d['implementation_commits']['08_instance_primitive_idle_fast_path'])}</code>。现有未提交源代码未纳入隔离 A/B，所读文件 SHA-256 与结果数据保存在各任务 JSON 中。</p></details></div></section>'''
start=old.index('<section id="audit">');end=old.index('<section id="done">',start)
updated=old[:start]+section+'\n'+old[end:]
a=updated.index('<style>')+len('<style>');b=updated.index('</style>',a)
updated=updated[:a]+style+updated[b:]
profile.write_text(updated)
js='''(()=>{'use strict';document.getElementById('filters').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;const f=b.dataset.filter;document.querySelectorAll('#filters button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});document.querySelectorAll('.candidate').forEach(x=>x.hidden=f!=='all'&&x.dataset.state!==f);});document.querySelectorAll('.plan-top a').forEach(a=>a.addEventListener('click',()=>document.querySelector('[data-filter="all"]').click()));window.planReady=true;})();'''
page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Host 重复工作审计 · Vulkan-Sim</title><style>{style}</style></head><body><header><div class="eyebrow">VULKAN-SIM / HOST WORK AUDIT / REVISED 2026.09.24</div><h1>Host 重复工作审计与优化结果</h1><p>所有原待办均已测量、实现或通过候选实验关闭；没有保留收益未确认的代码。</p><div class="chips"><span>{task_count} 个待解决工作组</span><span>任务 01 至 08 已处理</span><span>保留模拟时序和仲裁规则</span><span>当前清单完成</span></div></header><nav><a href="#audit">结果总览</a><a href="#completed">全部项目</a><a href="#task-01">01 临时列表结果</a><a href="#task-08">08 空周期结果</a><a href="host_sim_runtime_profile.html">Profiling 总览</a><a href="private139_list_optimization_01_20260924.html">01 A/B</a><a href="rt_idle_components_08_20260924.html">08 A/B</a><a href="replay_consume_07_20260923.html">07 A/B</a><a href="legacy_warp_scan_06_20260923.html">06 A/B</a><a href="power_observation_04_20260923.html">04 A/B</a><a href="result_retry_05_20260923.html">05 A/B</a><a href="completion_polling_03a_20260923.html">03 A/B</a></nav><main>{section}<footer>本轮没有改变 RTcore 架构、模拟时序、资源容量或调度策略；收益未确认的候选已经撤回。</footer></main><script>{js}</script></body></html>'''
(DOC/'host_sim_redundant_work_plan.html').write_text(page)
md=['# 当前待解决问题与优化顺序','',f'核对日期：{d["date"]}；原始审计 Git 基点：`{d["source_commit"]}`。',d['scope'],'','## 已完成','','| 编号 | 改动 | 结果 | 提交 |','|---|---|---|---|']
md += [f'| {item["id"]} | {item["title"]} | {item["result"]} | `{item["commit"]}` |' for item in d['completed']]
md += ['','## 推荐处理顺序',''] + [f'{index + 1}. {item}' for index,item in enumerate(d['recommended_order'])] + ['','## 仍待解决','']
for t in d['tasks']:
 md += [f'## {t["id"]} · {t["title"]}', '',f'状态：{t["status"]}','',f'**当前问题：** {t["problem"]}','',f'**具体情形：** {t["example"]}','',f'**现在：** {t["before"]}','',f'**准备修改：** {t["after"]}','','修改步骤：','']
 md += [f'{i+1}. {v}' for i,v in enumerate(t['steps'])]
 if t.get('measurement'): md += ['',t['measurement']['summary'],f"[完整诊断数据]({t['measurement']['href']})"]
 md += ['',f'**必须保留：** {t["keep"]}','',f'**怎样验证：** {t["verify"]}','',f'**证据边界：** {t["evidence"]}','', '代码位置：'+ '；'.join(f'`{x}`' for x in t['refs']),'']
md += ['## 执行与验收','','当前审计清单已完成。后续只在新的固定条件 profile 显示显著热点时建立新任务。','','保留逐周期选择顺序、资源限制与事件时刻；资格负载要求 233238 模拟周期、36864 次 result commit、159232 条边界事件及顺序、图像一致。统计改动额外比较统计值。','','性能测试先采样负载，再固定 CPU 并验证全部线程 affinity；新旧版交替运行，保持日志配置一致。调试与性能运行分开，正式测速关闭额外校验和 profiler，全部样本与负载保留。一次更快不能证明净收益。','','任务 01 至 08 均有单独证据。任务 01 的两个候选未合入；其余阶段耗时包含必要工作，不等于可删除时间。','']
(DOC/'host_sim_redundant_work_plan.md').write_text('\n'.join(md))
print('Rendered standalone HTML, Markdown, and existing profile audit section')
