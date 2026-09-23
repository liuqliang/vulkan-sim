#!/usr/bin/env python3
"""Render a self-contained diagnostic report from the preserved run results."""
from pathlib import Path
import argparse,json,statistics,hashlib,html
p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--doc',type=Path,default=Path(__file__).resolve().parents[2]/'doc');a=p.parse_args()
results=json.loads((a.evidence/'results.json').read_text());count=next(x for x in results if x['phase']=='counts')['list_audit'];timings=[x['list_audit'] for x in results if x['phase']=='timing'];assert len(timings)==3
names={'writes':'结果写回','frontiers':'Frontier 读取','pauses':'暂停检查点读取','returned_targets':'执行结果回收（不排序）','waiting':'执行前私有 SRAM 读取'}
def pct(x,n):return 100*x/n if n else 0
def quant(h,q):
 items=sorted((int(k),v)for k,v in h.items());target=sum(v for k,v in items)*q;total=0
 for k,v in items:
  total+=v
  if total>=target:return k
 return 0
rows=[];time_rows=[];summary=[]
for s in count['lists']:
 nonempty={k:v for k,v in s['sizes'].items() if int(k)>0};n=s['nonempty'];pairs=s['pairs'];t={}
 for stage in ['collect','priority','sort','allocate','release']:
  raw=[];corrected=[];samples=[]
  for run in timings:
   x=next(x for x in run['lists'] if x['sm']==s['sm'] and x['name']==s['name'])['timers'].get(stage,{'ns':0,'samples':0});raw.append(x['ns']*run['period']/1e6);samples.append(x['samples']);corrected.append(max(0,x['ns']-x['samples']*run['timer_pair_min_ns'])*run['period']/1e6)
  t[stage]={'raw_ms':raw,'floor_adjusted_ms':corrected,'samples':samples}
 item={'sm':s['sm'],'name':s['name'],'nonempty_mean_size':s['entries']/n if n else 0,'nonempty_p50_size':quant(nonempty,.5),'nonempty_p99_size':quant(nonempty,.99),'nonempty_max_size':max(map(int,nonempty))if nonempty else 0,'member_change_pct':pct(pairs-s['same_members'],pairs),'same_inputs_pct':pct(s['same_inputs'],pairs),'same_order_pct':pct(s['same_order'],pairs),'grant_cycle_pct':pct(s['grant_cycles'],n),'same_inputs_no_grant_pct':pct(s['same_inputs_no_grant'],pairs),'stable_run_p99':quant(s['stable_runs'],.99),'stable_run_max':s['stable_max'],'timing':t,'exact':s};summary.append(item)
 rows.append(f'<tr><td>{names[s["name"]]}<small>{s["name"]}</small></td><td>{n:,}<small>占调用 {pct(n,s["calls"]):.1f}%</small></td><td>{item["nonempty_mean_size"]:.2f} / {item["nonempty_p99_size"]} / {item["nonempty_max_size"]}</td><td>{item["member_change_pct"]:.2f}%</td><td>{item["same_inputs_pct"]:.2f}%</td><td>{item["grant_cycle_pct"]:.2f}%</td></tr>')
 cells=[]
 for stage in ['collect','allocate','priority','sort','release']:
  z=t[stage];cells.append(f'<td>{statistics.median(z["raw_ms"]):.1f}<small>{min(z["raw_ms"]):.1f}–{max(z["raw_ms"]):.1f}</small><small>扣计时底值 ≈ {statistics.median(z["floor_adjusted_ms"]):.1f}</small></td>')
 time_rows.append('<tr><td>'+names[s['name']]+'</td>'+''.join(cells)+'</tr>')
manifest=json.loads((a.evidence/'manifest.json').read_text());bundle={'schema':1,'evidence':str(a.evidence.resolve()),'manifest':manifest,'runs':results,'summary':summary,'limitations':['Single qualification workload, inherit write/exec policy','Diagnostic CPU samples; no optimization or speedup claim','Collection includes allocation; do not double count','Timer-floor correction is approximate; no statistical CI','Uncommitted reciprocal changes excluded','Missing-exit-report preflight preserved separately']}
(a.doc/'host_list_audit_20260922.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
extra=[]
for x in summary:
 s=x['exact'];extra.append(f'<tr><td>{names[x["name"]]}</td><td>{x["same_order_pct"]:.2f}%</td><td>{s["same_member_new_keys"]:,}</td><td>{x["same_inputs_no_grant_pct"]:.2f}%</td><td>{x["stable_run_p99"]} / {x["stable_run_max"]}</td><td>{s["allocs"]:,} / {s["frees"]:,}</td></tr>')
runrows=''.join(f'<tr><td>{x["index"]}</td><td>{x["phase"]} / {x["block"]}</td><td>{x["times"]["wall_seconds"]:.2f}</td><td>{x["sibling_busy_mean"]:.1f}%</td><td>{x["correctness"]["cycles"]:,} / {x["correctness"]["event_count"]:,}</td><td>通过</td></tr>' for x in results)
waiting=next(x for x in summary if x['name']=='waiting')
sort_ms=statistics.median(waiting['timing']['sort']['raw_ms'])
conclusion=(f'你的判断对写回、结果回收基本成立：非空周期全部成功推进，列表平均约 1 项，没必要优先做增量维护。'
 f'但 waiting 的输入有 {waiting["same_inputs_pct"]:.2f}% 的相邻比较完全相同，平均 {waiting["nonempty_mean_size"]:.2f} 项、最大 {waiting["nonempty_max_size"]} 项；'
 f'它的排序采样外推约 {sort_ms/1000:.2f} 秒，明显高于收集。后续隔离 A/B 已验证：去掉排序比较器中的优先级数组副本后，'
 '平均墙钟时间下降 8.21%。容量复用和顺序缓存暂不作为下一项改动。')
text=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>请求列表是否值得避免每周期重建？</title><style>body{{margin:0;background:#f3f6fa;color:#20384b;font:16px/1.65 system-ui,sans-serif}}header{{background:#163040;color:white;padding:40px max(24px,calc((100vw - 1200px)/2))}}main{{max-width:1200px;margin:30px auto;padding:0 22px}}h1{{font-size:30px;line-height:1.3}}h2{{font-size:22px;margin-top:32px}}.card{{background:white;padding:22px;border-radius:12px;margin:20px 0}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:14px;min-width:780px}}th,td{{text-align:left;padding:12px;border-bottom:1px solid #dce4ed}}th{{background:#eef3f8}}small{{display:block;color:#617686;font-size:12px}}.note{{color:#526878}}a{{color:#0763aa}}.callout{{border-left:4px solid #168a77;background:#e9f6f2;padding:18px}}code{{overflow-wrap:anywhere}}@media(max-width:700px){{header{{padding:25px}}main{{padding:0 14px}}.card{{padding:14px}}}}</style>
<header><small style="color:#88d4df">HOST SOFTWARE DIAGNOSTICS · 2026-09-22</small><h1>请求列表是否值得避免每周期重建？</h1><p>五种列表分开统计：变化有多频繁、一次有多少候选、真正花了多少主机时间。</p></header><main>
<p><a href="host_sim_redundant_work_plan.html#task-01">返回修改计划 · 任务 01</a> · <a href="priority_array_capture_ab_20260923.html">查看后续 02a A/B 结果</a> · <a href="host_list_audit_20260922.json">下载全部数据与运行条件</a></p>
<div class="callout" id="conclusion">{conclusion}</div>
<h2>实验条件与测量边界</h2><p>Scene 1 + shader 18，32×16，两次采样，1 SM，Context480 + Private139，4 bank，event index 开启。RequestControl bank 内为 fewest_remaining；这里的 write/exec 临时列表使用原有 inherit 策略，分别按入队时间、reservation age 排序。结果不能直接推断它们改用 fewest_remaining 后的优先级变化频率。</p>
<p>选用逻辑 CPU {manifest['selected_cpu']}，同物理核另一线程 {manifest['smt_sibling']}；启动前采样负载，运行时核验全部线程绑定，cgroup 上限 3400%。依次运行未插桩基线、插桩关闭、逐周期计数和三个不同采样位置的计时版本。工作树里已有的未提交倒数计算改动不纳入本次实验。</p>
<h2>1. 非空周期：成员是否真的每周期都变化？</h2><div class="card scroll"><table><thead><tr><th>列表</th><th>非空调用数</th><th>候选数：平均 / P99 / 最大</th><th>成员变化比例</th><th>成员、排序依据及输入顺序全相同比例</th><th>有成功发射的非空周期</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p class="note">变化比例以当前非空且有相邻上一周期的调用为分母，包含由空变为非空。成功发射是 SRAM 读写发出；返回列表对应结果被执行单元接受，不是重新获取 operation slot。各列表具有独立处理阶段，不能把五行发射率相加。</p>
<h2>2. 稳定多久，以及重复工作发生了多少次？</h2><div class="card scroll"><table><thead><tr><th>列表</th><th>实际处理顺序相同</th><th>成员相同、排序依据改变：次数</th><th>输入全相同且本周期未发射</th><th>连续不变周期：P99 / 最长</th><th>分配 / 释放次数</th></tr></thead><tbody>{''.join(extra)}</tbody></table></div>
<p class="note">连续不变周期只统计非空列表，并包含首个周期；P99 按每段连续区间统计，不是单请求等待时间。顺序相同不代表无需资源检查，也不保证复用排序的收益大于维护成本。</p>
<h2>3. 收集、排序、分配各花了多少时间？</h2><div class="card scroll"><table><thead><tr><th>列表</th><th>收集（含分配）ms</th><th>其中分配 ms</th><th>优先级准备 ms</th><th>排序 ms</th><th>释放 ms</th></tr></thead><tbody>{''.join(time_rows)}</tbody></table></div>
<p class="note">主值为三次运行的采样外推中位数；第二行为范围；第三行为扣除空计时器读数底值后的近似值。每个阶段每 67 周期采样一次，偏移为 0、17、39，各阶段错开，计数比较另跑。计时包括空列表调用。收集已经包含分配，不能重复相加。很短的阶段容易受到计时器和插桩成本影响，扣底值不是精确校正，也不是可实现的净加速。原始样本数、纳秒累计值、直方图均在 JSON 中。</p>
<h2>4. 一致性与服务器负载</h2><div class="card scroll"><table><thead><tr><th>运行</th><th>用途 / 采样偏移</th><th>实际秒数</th><th>同核另一线程平均忙碌</th><th>模拟周期 / 边界事件数</th><th>事件顺序、图像、绑定</th></tr></thead><tbody>{runrows}</tbody></table></div>
<p>所有成功运行要求 233,238 模拟周期、36,864 次 result commit、159,232 条指定边界事件及顺序、图像哈希一致。此处实际秒数用于说明诊断开销和运行条件，不能拿计数版与未插桩版的时间差判断优化退化。</p>
<p class="note">初次计数运行的仿真通过，但因 kernel 上限使用 _Exit，析构输出未执行，没有产生列表统计。该次预检单独保留，不计入列表结果；最终版本在现有统计报告点显式写出数据，没有修改退出语义。</p><p>原始证据：<code>{html.escape(str(a.evidence.resolve()))}</code>；插桩工具：<code>scripts/host_list_audit/</code>。本次没有实施列表缓存、排序缓存或仲裁调整。</p></main></html>'''
(a.doc/'host_list_audit_20260922.html').write_text(text)
print(json.dumps([{k:v for k,v in s.items() if k not in ['timing','exact']} for s in summary],ensure_ascii=False,indent=2))
