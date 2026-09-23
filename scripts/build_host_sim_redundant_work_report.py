#!/usr/bin/env python3
"""Render the reviewed remaining-work plan, also refreshing the profile's audit tab."""
from pathlib import Path
from html import escape as esc
import json
ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'doc'
d = json.loads((DOC / 'host_sim_redundant_work_plan.json').read_text())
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
section=f'''<section id="audit"><h2>当前重复工作：问题介绍与优化方案</h2>
<p class="muted">2026-09-23 更新 · 8 项后续任务 · 02a 已实现并验证</p>
<div class="callout"><strong>先测量，再逐项删除已经定位的软件重复工作。</strong> 任务 01 显示 waiting 排序是首要位置；任务 02a 已删除比较器中的优先级数组副本，并完成固定 CPU 配对 A/B。容量复用与复杂的增量列表继续后置。</div>
<div class="statusline"><span class="pill blue">02a：已接入，墙钟平均下降 8.21%</span><span class="pill blue">01、03–04：已定位或已测量</span><span class="pill gold">05–07：先补细分测量</span><span class="pill">08：暂缓</span></div>
<p class="note">这些 01–08 是新的剩余工作编号，不是旧 S1–S9 的完成状态。此前的 ready result 索引、活跃状态索引、warp 优先级缓存、owner 直接绑定、只读 warp 复制移除及 Global 请求计数均已完成。</p>
<div class="card scroll"><table class="plan-top"><thead><tr><th>任务</th><th>要解决的问题</th><th>下一步</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<div id="filters" class="toolbar"><div class="filterbar" aria-label="任务类型筛选"><button type="button" data-filter="all" class="active" aria-pressed="true">全部 8 项</button><button type="button" data-filter="confirmed" aria-pressed="false">已定位代码行为</button><button type="button" data-filter="measure" aria-pressed="false">先补测量</button><button type="button" data-filter="defer" aria-pressed="false">暂缓</button></div><span class="note">“已定位”不代表已测出净加速。</span></div>
{''.join(articles)}
<div class="card"><h3>先后顺序与每项的完成标准</h3><p><strong>01 测量与 02a 已完成 → 再决定 02b / 03 / 01a。</strong> 容量复用收益空间较小，01c 的排序复用必须有额外收益证据。04 先核对统计的使用者；05–07 先测量再决定具体补丁；08 保留在后续清单。</p>
<div class="verifybox"><p><strong>正确性通过：</strong>各任务自己的逐周期对照通过，并在资格负载中保持 233,238 模拟周期、36,864 次 result commit、159,232 条选定边界事件及其顺序、输出图像一致。统计相关修改还要比较统计值，不能只比较图像。这个负载通过不代表已覆盖所有场景。</p><p><strong>性能改善确认：</strong>测前观察 CPU 负载，整组固定同一 CPU 和线程绑定，核验实际线程没有放宽 affinity；新旧版交替运行，日志配置一致。正确性调试与性能运行分开，正式测速关闭额外校验和 profiler，保留所有样本及同核线程负载。</p><p><strong>不下过早结论：</strong>上轮同版本已有约 11%–17% 的耗时波动，不能用一次更快的运行证明收益。没有超过噪声的结果，记为“收益未确认”；必要的后续基础设施单独说明。</p></div>
<p class="note">本页提到的 D 版阶段秒数来自固定 CPU 实验中的一条带 profiler 诊断样本，是采样推算 CPU 时间；父子阶段存在嵌套，既不是可全部消除的时间，也不是预计加速比。任务 02a 的 8.21% 来自单独的 profiler-off 配对 A/B；没有实施列表缓存或仲裁修改。</p>
<p><a href="host_sim_redundant_work_plan.html">单独打开本修改计划</a> · <a href="host_sim_redundant_work_plan.md">Markdown 版本</a> · <a href="host_sim_redundant_work_plan.json" download>任务与源码哈希 JSON</a> · <a href="host_speed_comparison_20260922.html">固定 CPU 复测证据</a></p>
<details><summary>本次核对依据</summary><p>原始审计 Git 基点：<code>{esc(d['source_commit'])}</code>；任务 02a 实现提交：<code>{esc(d['implementation_commits']['02a_priority_array_reference_capture'])}</code>。现有未提交源代码未纳入隔离 A/B，所读文件 SHA-256 与结果数据保存在任务 JSON 中。</p></details></div></section>'''
start=old.index('<section id="audit">');end=old.index('<section id="done">',start)
updated=old[:start]+section+'\n'+old[end:]
a=updated.index('<style>')+len('<style>');b=updated.index('</style>',a)
updated=updated[:a]+style+updated[b:]
profile.write_text(updated)
js='''(()=>{'use strict';document.getElementById('filters').addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;const f=b.dataset.filter;document.querySelectorAll('#filters button').forEach(x=>{x.classList.toggle('active',x===b);x.setAttribute('aria-pressed',String(x===b));});document.querySelectorAll('.candidate').forEach(x=>x.hidden=f!=='all'&&x.dataset.state!==f);});document.querySelectorAll('.plan-top a').forEach(a=>a.addEventListener('click',()=>document.querySelector('[data-filter="all"]').click()));window.planReady=true;})();'''
page=f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>当前重复工作与优化方案 · Vulkan-Sim</title><style>{style}</style></head><body><header><div class="eyebrow">VULKAN-SIM / REMAINING WORK / REVISED 2026.09.23</div><h1>当前重复工作与优化方案</h1><p>用具体代码行为说明问题，再明确每一步怎么改、哪些行为不能改变、怎样证明有效。当前仍是单线程软件效率优化，尚未实现多线程仿真。</p><div class="chips"><span>8 项任务</span><span>每项独立验证</span><span>保留模拟时序和仲裁规则</span><span>02a 已完成</span></div></header><nav><a href="#audit">任务总览</a><a href="#task-01">临时列表</a><a href="#task-02">整表复制</a><a href="#task-03">重复检查</a><a href="host_sim_runtime_profile.html">Profiling 总览</a><a href="priority_array_capture_ab_20260923.html">02a A/B</a></nav><main>{section}<footer>本计划未改变 RTcore 架构、模拟时序、资源容量或调度策略。每个候选的收益均需后续验证。</footer></main><script>{js}</script></body></html>'''
(DOC/'host_sim_redundant_work_plan.html').write_text(page)
md=['# 当前重复工作与优化方案','',f'核对日期：{d["date"]}；Git 基点：`{d["source_commit"]}`。',d['scope'],'','编号 01–08 表示后续任务，与旧 S1–S9 编号不同。','']
for t in d['tasks']:
 md += [f'## {t["id"]} · {t["title"]}', '',f'状态：{t["status"]}','',f'**当前问题：** {t["problem"]}','',f'**具体情形：** {t["example"]}','',f'**现在：** {t["before"]}','',f'**准备修改：** {t["after"]}','','修改步骤：','']
 md += [f'{i+1}. {v}' for i,v in enumerate(t['steps'])]
 if t.get('measurement'): md += ['',t['measurement']['summary'],f"[完整诊断数据]({t['measurement']['href']})"]
 md += ['',f'**必须保留：** {t["keep"]}','',f'**怎样验证：** {t["verify"]}','',f'**证据边界：** {t["evidence"]}','', '代码位置：'+ '；'.join(f'`{x}`' for x in t['refs']),'']
md += ['## 执行与验收','','01 测量与 02a 已完成 → 再决定 02b / 03 / 01a；排序复用 01c 需额外收益证据。04 先检查统计使用者；05–07 先补测量；08 暂缓。','','保留逐周期选择顺序、资源限制与事件时刻；资格负载要求 233238 模拟周期、36864 次 result commit、159232 条边界事件及顺序、图像一致。统计改动额外比较统计值。','','性能测试先采样负载，再固定 CPU 并验证全部线程 affinity；新旧版交替运行，保持日志配置一致。调试与性能运行分开，正式测速关闭额外校验和 profiler，全部样本与负载保留。一次更快不能证明净收益。','','除任务 01 新增的列表诊断与任务 02a 配对 A/B 外，阶段耗时来自固定 CPU 对照的 D 版单次诊断；它们包含必要工作，不等于可删除时间。','']
(DOC/'host_sim_redundant_work_plan.md').write_text('\n'.join(md))
print('Rendered standalone HTML, Markdown, and existing profile audit section')
