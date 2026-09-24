#!/usr/bin/env python3
"""Render the post-optimization single-thread host profile report."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
EVIDENCE = WORKSPACE / "tmp/host-profile-current-20260924"
MANIFEST = EVIDENCE / "manifest.json"
OLD_DATA = REPO / "doc/host_sim_runtime_profile_data.json"
OUT_JSON = REPO / "doc/host_sim_runtime_profile_current_20260924.json"
OUT_HTML = REPO / "doc/host_sim_runtime_profile_current_20260924.html"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record_index(records):
    return {
        (item.get("kind"), item.get("name"), item.get("id")): item
        for item in records
    }


def selected(records, kind, names):
    result = []
    for name in names:
        match = next(
            item
            for item in records
            if item.get("kind") == kind and item.get("name") == name
        )
        result.append(
            {
                "name": name,
                "estimated_ms": match.get("estimated_cpu_ns", match.get("cpu_ns", 0))
                / 1e6,
                "share_total_pct": match.get("share_total_pct"),
                "calls": match.get("calls"),
            }
        )
    return result


def main():
    manifest = json.loads(MANIFEST.read_text())
    accepted = manifest["accepted_profile"]
    accepted_dir = Path(accepted["path"])
    raw_path = accepted_dir / "host-profile.json"
    raw = json.loads(raw_path.read_text())
    records = raw["reports"][-1]["records"]
    index = record_index(records)

    old_bundle = json.loads(OLD_DATA.read_text())
    old_set = next(item for item in old_bundle["sets"] if item["key"] == "latest")
    old_records = old_set["runs"][0]["records"]
    old_index = record_index(old_records)

    comparisons = []
    compare_keys = [
        ("cycle_stage", "total", -1),
        ("cycle_stage", "detailed_observation", -1),
        ("rt_stage", "replay_advance", 0),
        ("rt_stage", "replay_consume", 0),
        ("rt_stage", "completion", 0),
        ("rt_stage", "request_state", 0),
        ("replay_stage", "private139", 0),
        ("replay_stage", "node", 0),
        ("replay_stage", "node_result_commit", 0),
    ]
    for key in compare_keys:
        before = old_index[key]
        after = index[key]
        before_ms = before.get("estimated_cpu_ns", before.get("cpu_ns", 0)) / 1e6
        after_ms = after.get("estimated_cpu_ns", after.get("cpu_ns", 0)) / 1e6
        comparisons.append(
            {
                "kind": key[0],
                "name": key[1],
                "old_ms": before_ms,
                "current_ms": after_ms,
                "change_pct": (after_ms / before_ms - 1) * 100,
                "old_share_pct": before.get("share_total_pct"),
                "current_share_pct": after.get("share_total_pct"),
            }
        )

    activity = []
    for item in records:
        if item.get("kind") != "replay_component_activity":
            continue
        if item["name"].endswith("_no_progress"):
            component = item["name"][: -len("_no_progress")]
            state = "no_progress"
        elif item["name"].endswith("_progressed"):
            component = item["name"][: -len("_progressed")]
            state = "progressed"
        else:
            raise ValueError(f"unknown component activity record: {item['name']}")
        activity.append(
            {
                "component": component,
                "state": state,
                "calls": item["calls"],
                "estimated_ms": item["estimated_cpu_ns"] / 1e6,
                "share_total_pct": item["share_total_pct"],
            }
        )

    driver = index[("driver", "simulation_loop", None)]
    cycle = index[("cycle_stage", "total", -1)]
    outside_ns = driver["cpu_ns"] - cycle["cpu_ns"]
    report = {
        "schema": 1,
        "date": "2026-09-24",
        "title": "Current merged single-thread host profile",
        "simulator_commit": manifest["simulator_commit"],
        "simulator_status": manifest["simulator_status"],
        "library": manifest["library"],
        "library_sha256": manifest["library_sha256"],
        "workload": manifest["workload"],
        "profile_period": manifest["profile_period"],
        "qualification": manifest["runs"][0],
        "profile_attempts": [
            run for run in manifest["runs"] if run["kind"] == "profile"
        ],
        "accepted_profile": accepted,
        "raw_profile": str(raw_path),
        "raw_profile_sha256": sha256(raw_path),
        "raw_profile_document": raw,
        "summary": {
            "wall_seconds": accepted["times"]["wall_seconds"],
            "user_seconds": accepted["times"]["user_seconds"],
            "system_seconds": accepted["times"]["system_seconds"],
            "simulation_loop_cpu_ms": driver["cpu_ns"] / 1e6,
            "cycle_cpu_ms": cycle["cpu_ns"] / 1e6,
            "outside_cycle_cpu_ms": outside_ns / 1e6,
            "outside_cycle_share_of_loop_pct": outside_ns / driver["cpu_ns"] * 100,
            "cycle_calls": cycle["calls"],
            "simulated_cycles": manifest["expected_correctness"]["cycles"],
        },
        "top_level": selected(
            records,
            "cycle_stage",
            [
                "core",
                "dram",
                "icnt_transfer",
                "core_ingress",
                "l2",
                "icnt_reply",
                "clock_select",
                "detailed_observation",
            ],
        ),
        "shader": selected(
            records,
            "shader_stage",
            [
                "rt_unit",
                "execute",
                "issue",
                "ldst_unit",
                "other_unit",
                "frontend",
                "read_operands",
                "writeback",
            ],
        ),
        "rt": selected(
            records,
            "rt_stage",
            [
                "replay_advance",
                "replay_consume",
                "completion",
                "memory_schedule",
                "response_writeback",
                "ingress_retire",
                "replay_prepare",
                "request_state",
            ],
        ),
        "replay": selected(
            records,
            "replay_stage",
            [
                "node",
                "node_result_commit",
                "private139",
                "result_apply",
                "result_address",
                "node_service",
                "root_control",
                "instance",
                "primitive",
                "base_tick",
                "result_arbitrate",
                "complex",
                "result_collect",
                "boundary_recovery",
                "sideband",
                "scheduler_begin",
                "node_order",
                "node_pmu",
                "pmu_finalize",
                "runtime_writes",
                "node_log",
                "stacks",
            ],
        ),
        "component_activity": activity,
        "old_s7_comparison": comparisons,
        "comparison_limit": (
            "The old S7 record and current record were not measured as a controlled A/B "
            "pair on the same CPU. Absolute deltas show profile movement only and are not "
            "an end-to-end speedup or regression claim."
        ),
        "findings": [
            "Cycle advancement accounts for 98.67% of measured simulation-loop CPU; the next work should remain inside the hardware-cycle model.",
            "Node is the largest RT replay component at 25.87% of cycle CPU; result commit alone is 20.21%, and no-progress Node calls account for 10.32%.",
            "Replay consume is now 11.34%. Prior diagnostics established that its cache calls correspond to accepted requests, so it needs substage profiling rather than an empty-call skip.",
            "Private139 is 8.62%, split between 4.55% progressed and 4.07% no-progress calls. Temporary vector reuse and INHERIT order caching remain rejected.",
            "PMU finalization, runtime writes, node logging, and stack bookkeeping are each below 0.3% and remain low priority.",
        ],
        "next_measurements": [
            "Split Node no-progress time into result-address preparation, ready-result discovery, sink/credit blocking, due-cycle waiting, and unit service.",
            "Split replay consume into action dequeue, request materialization, L1D/cache call, accepted-response bookkeeping, and idle calls.",
            "Measure per-cycle useful work in shader issue and DRAM before changing their loops; their 12.29% and 16.74% shares include required model work.",
            "Only after those measurements, consider event-indexed or next-due-cycle structures. Do not add wrapper pre-scans that duplicate existing work.",
        ],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    OUT_HTML.write_text(render_html(report))


def render_html(data):
    def f(value, digits=2):
        return f"{value:,.{digits}f}"

    def table(rows, label_map=None, limit=None):
        label_map = label_map or {}
        body = []
        for item in rows[:limit]:
            share = item.get("share_total_pct")
            body.append(
                "<tr><td>{}</td><td class=num>{}</td><td class=num>{}</td>"
                "<td><div class=bar><i style=\"width:{}%\"></i></div></td></tr>".format(
                    html.escape(label_map.get(item["name"], item["name"])),
                    f(item["estimated_ms"], 1),
                    f(share, 2),
                    min(100, share),
                )
            )
        return "".join(body)

    labels = {
        "core": "Core",
        "dram": "DRAM",
        "icnt_transfer": "Interconnect transfer",
        "core_ingress": "Core ingress",
        "l2": "L2",
        "icnt_reply": "Interconnect reply",
        "clock_select": "Clock selection",
        "detailed_observation": "Detailed observation（嵌套）",
        "replay_advance": "Replay advance",
        "replay_consume": "Replay consume",
        "completion": "Completion",
        "memory_schedule": "Memory schedule",
        "response_writeback": "Response/writeback",
        "ingress_retire": "Ingress/retire",
        "replay_prepare": "Replay prepare",
        "request_state": "Request state",
        "node": "Node（含 result commit）",
        "node_result_commit": "Node result commit",
        "private139": "Private139",
        "result_apply": "Result apply",
        "result_address": "Result address",
        "node_service": "Node service",
        "root_control": "Root control",
        "instance": "Instance",
        "primitive": "Primitive",
        "base_tick": "Base tick",
        "result_arbitrate": "Result arbitrate",
        "complex": "Complex",
        "result_collect": "Result collect",
        "boundary_recovery": "Boundary/recovery",
    }
    attempts = "".join(
        f"<tr><td>{run['attempt']}</td><td>{run['cpu']} / {run['sibling']}</td>"
        f"<td class=num>{f(run['sibling_busy_mean_pct'])}%</td>"
        f"<td class=num>{f(run['times']['wall_seconds'])} s</td>"
        f"<td>{'采用' if run.get('accepted') else '剔除：运行期干扰'}</td></tr>"
        for run in data["profile_attempts"]
    )
    activity_by_component = {}
    for item in data["component_activity"]:
        activity_by_component.setdefault(item["component"], {})[item["state"]] = item
    activity_rows = "".join(
        "<tr><td>{}</td><td class=num>{}</td><td class=num>{}</td>"
        "<td class=num>{}</td><td class=num>{}</td></tr>".format(
            html.escape(component),
            states.get("progressed", {}).get("calls", 0),
            states.get("no_progress", {}).get("calls", 0),
            f(states.get("progressed", {}).get("share_total_pct", 0)),
            f(states.get("no_progress", {}).get("share_total_pct", 0)),
        )
        for component, states in activity_by_component.items()
    )
    compare_rows = "".join(
        f"<tr><td>{html.escape(labels.get(item['name'], item['name']))}</td>"
        f"<td class=num>{f(item['old_ms'],1)}</td>"
        f"<td class=num>{f(item['current_ms'],1)}</td>"
        f"<td class=num>{f(item['change_pct'])}%</td>"
        f"<td class=num>{f(item['current_share_pct'])}%</td></tr>"
        for item in data["old_s7_comparison"]
    )
    findings = "".join(f"<li>{html.escape(item)}</li>" for item in data["findings"])
    next_steps = "".join(
        f"<li>{html.escape(item)}</li>" for item in data["next_measurements"]
    )
    summary = data["summary"]
    commit = data["simulator_commit"][:8]
    style = """
:root{--ink:#173042;--muted:#617483;--line:#d8e2e8;--blue:#176b87;--green:#16735c;--gold:#9a6908;--red:#a24839;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif}header,nav,main{max-width:1180px;margin:auto}header{padding:42px 24px 20px}nav{padding:0 24px 18px;display:flex;gap:14px;flex-wrap:wrap}main{padding:0 24px 48px}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:32px}.eyebrow{font-size:12px;font-weight:800;letter-spacing:.12em;color:var(--blue)}a{color:var(--blue)}.chips{display:flex;gap:8px;flex-wrap:wrap}.chip{background:#e8f0f4;border-radius:999px;padding:4px 10px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:17px}.metric{font-size:28px;font-weight:800}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff}table{border-collapse:collapse;width:100%}th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}.num{text-align:right}.bar{width:150px;height:8px;background:#e8eef2;border-radius:8px;overflow:hidden}.bar i{display:block;height:100%;background:var(--blue)}.good{border-left:4px solid var(--green)}.warn{border-left:4px solid var(--gold)}.priority{border-left:4px solid var(--blue)}code{font-size:13px}footer{margin-top:28px;color:var(--muted)}@media(max-width:820px){.grid{grid-template-columns:1fr 1fr}.bar{width:90px}}@media(max-width:520px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
"""
    return f"""<!doctype html><html lang=zh-CN><head><meta charset=utf-8><meta name=viewport content=\"width=device-width,initial-scale=1\"><title>当前版本完整 Host Profiling</title><style>{style}</style></head><body>
<header><div class=eyebrow>VULKAN-SIM / CURRENT MERGED PROFILE / 2026.09.24</div><h1>当前版本完整单线程 Profiling</h1><p>干净提交 <code>{commit}</code>，Scene 1 + shader 18，32×16，两次采样，1 SM，Context480 + Private139 B4。Profiler period=256；所有阶段时间以主仿真线程 CPU 时间计。</p><div class=chips><span class=chip>233,238 模拟周期</span><span class=chip>831,281 次 cycle() 调用</span><span class=chip>低干扰样本</span><span class=chip>正确性完全一致</span></div></header>
<nav><a href=#summary>总览</a><a href=#top>顶层</a><a href=#rt>RT细分</a><a href=#activity>推进/未推进</a><a href=#comparison>旧S7对照</a><a href=#next>下一步</a><a href=host_sim_runtime_profile_current_20260924.json>下载JSON</a><a href=host_sim_runtime_profile.html>历史画像</a></nav><main>
<section id=summary><div class=grid><div class=card><div class=muted>墙钟</div><div class=metric>{f(summary['wall_seconds'])} s</div></div><div class=card><div class=muted>周期推进 CPU</div><div class=metric>{f(summary['cycle_cpu_ms']/1000,3)} s</div></div><div class=card><div class=muted>完整仿真循环 CPU</div><div class=metric>{f(summary['simulation_loop_cpu_ms']/1000,3)} s</div></div><div class=card><div class=muted>cycle() 外部</div><div class=metric>{f(summary['outside_cycle_share_of_loop_pct'])}%</div></div></div>
<div class=callout good><strong>结论：</strong>仿真循环 CPU 的98.67%仍在硬件周期推进内部。接下来应继续分析周期模型中的Node、Replay consume、Shader issue和DRAM；主循环外围已经不是主要目标。</div></section>
<section id=top><h2>顶层周期推进</h2><div class=scroll><table><thead><tr><th>阶段</th><th class=num>估算CPU ms</th><th class=num>占周期推进</th><th>比例</th></tr></thead><tbody>{table(data['top_level'],labels)}</tbody></table></div><p class=muted>Detailed observation嵌套在硬件阶段中，不能与其他顶层阶段相加。Core内部的Shader阶段也属于下一层细分。</p></section>
<section id=rt><h2>RT unit与Replay内部</h2><div class=grid style=\"grid-template-columns:1fr 1fr\"><div class=scroll><table><thead><tr><th>RT阶段</th><th class=num>估算CPU ms</th><th class=num>占周期推进</th><th>比例</th></tr></thead><tbody>{table(data['rt'],labels)}</tbody></table></div><div class=scroll><table><thead><tr><th>Replay阶段</th><th class=num>估算CPU ms</th><th class=num>占周期推进</th><th>比例</th></tr></thead><tbody>{table(data['replay'],labels,14)}</tbody></table></div></div>
<div class=callout priority><strong>当前RT热点：</strong>Node为25.87%，其中result commit为20.21%；Replay consume为11.34%；Private139为8.62%。这些项目互有父子嵌套，不能直接相加。</div></section>
<section id=activity><h2>组件推进与未推进调用</h2><div class=scroll><table><thead><tr><th>组件</th><th class=num>推进样本</th><th class=num>未推进样本</th><th class=num>推进占比</th><th class=num>未推进占比</th></tr></thead><tbody>{activity_rows}</tbody></table></div><p class=muted>“未推进”只表示该次调用没有改变外部可见状态，其中可能仍有未到期操作或下游反压，不能直接跳过。Node未推进占10.32%，Private139未推进占4.07%。</p></section>
<section id=attempts><h2>样本筛选与正确性</h2><div class=scroll><table><thead><tr><th>尝试</th><th>CPU / SMT兄弟</th><th class=num>兄弟线程平均负载</th><th class=num>墙钟</th><th>处理</th></tr></thead><tbody>{attempts}</tbody></table></div><div class=callout good><strong>正确性通过：</strong>资格运行和三次Profiling均保持233,238周期、36,864次result commit、159,232条边界事件及顺序、输出PPM和196行普通统计一致。前两次Profiling仅因运行期共享CPU干扰而不用于热点结论。</div></section>
<section id=comparison><h2>与旧S7画像的方向性对照</h2><div class=scroll><table><thead><tr><th>阶段</th><th class=num>旧S7 ms</th><th class=num>当前 ms</th><th class=num>变化</th><th class=num>当前占比</th></tr></thead><tbody>{compare_rows}</tbody></table></div><div class=callout warn><strong>不能把该表当作正式加速比。</strong>旧S7和当前样本没有在同一CPU上做成对A/B。它可以确认热点结构已经变化：Detailed observation、Completion、Request state和Private139明显下降；Replay consume成为更突出的剩余项目。</div></section>
<section id=next><h2>下一轮应先补的测量</h2><ol>{next_steps}</ol><h3>当前判断</h3><ul>{findings}</ul></section>
<footer>原始证据：<code>{html.escape(data['raw_profile'])}</code> · 库SHA-256：<code>{data['library_sha256'][:20]}…</code>。本报告用于定位单线程Host开销，不改变模拟时序，也不把采样运行的墙钟当作端到端加速结论。</footer></main></body></html>"""


if __name__ == "__main__":
    main()
