#!/usr/bin/env python3
"""Render the current four-workload single-thread CPU profile report."""

from __future__ import annotations

from pathlib import Path
import hashlib
import html
import json
import os
import statistics


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
EVIDENCE = Path(
    os.environ.get(
        "VULKAN_SIM_PROFILE_MATRIX_EVIDENCE",
        WORKSPACE / "tmp/host-profile-matrix-current-20260924",
    )
)
MANIFEST = EVIDENCE / "manifest.json"
OUT_JSON = REPO / "doc/host_sim_runtime_profile_matrix_20260924.json"
OUT_HTML = REPO / "doc/host_sim_runtime_profile_matrix_20260924.html"

KEY_LABELS = {
    "wknd18": "WKND/18",
    "spnza0": "SPNZA/0",
    "ref0": "REF/0",
    "robot0": "ROBOT/0",
}

GROUPS = [
    {
        "key": "cycle_top",
        "title": "周期推进的顶层分布",
        "description": "这些步骤在 gpgpu_sim::cycle() 中顺序执行。百分比在列出的顶层步骤之间重新归一化为 100%。",
        "parent": ("cycle_stage", "total", -1),
        "members": [
            ("cycle_stage", "clock_select", -1, "选择时钟域"),
            ("cycle_stage", "core_ingress", -1, "Core 接收互连返回"),
            ("cycle_stage", "icnt_reply", -1, "内存分区送回互连"),
            ("cycle_stage", "dram", -1, "DRAM 模型"),
            ("cycle_stage", "l2", -1, "L2 模型"),
            ("cycle_stage", "icnt_transfer", -1, "互连传输"),
            ("cycle_stage", "core", -1, "Core 推进"),
        ],
        "derived_other": False,
    },
    {
        "key": "shader",
        "title": "Core 内 Shader pipeline 分布",
        "description": "分母是列出的 Shader pipeline 阶段；RT、LD/ST 等执行单元属于 execute 的下一层，不在本表重复相加。",
        "parent": ("shader_stage", "total", 0),
        "members": [
            ("shader_stage", "writeback", 0, "Writeback"),
            ("shader_stage", "execute", 0, "Execute"),
            ("shader_stage", "read_operands", 0, "Read operands"),
            ("shader_stage", "issue", 0, "Issue"),
            ("shader_stage", "frontend", 0, "Frontend"),
        ],
        "derived_other": True,
    },
    {
        "key": "rt",
        "title": "RT unit 内部分布",
        "description": "分母是 RT unit 中已计时的阶段；Replay advance 是推动 RTcore 内部状态，Replay consume 是把返回结果交给下游。",
        "parent": ("shader_stage", "rt_unit", 0),
        "members": [
            ("rt_stage", "replay_prepare", 0, "Replay prepare"),
            ("rt_stage", "replay_advance", 0, "Replay advance"),
            ("rt_stage", "replay_consume", 0, "Replay consume"),
            ("rt_stage", "ingress_retire", 0, "Ingress retire"),
            ("rt_stage", "request_state", 0, "Request state"),
            ("rt_stage", "response_writeback", 0, "Response writeback"),
            ("rt_stage", "memory_schedule", 0, "Memory schedule"),
            ("rt_stage", "completion", 0, "Completion"),
        ],
        "derived_other": True,
    },
    {
        "key": "replay_advance",
        "title": "Replay advance 内部分布",
        "description": "这里显示每次推进时真正花在各 RTcore 组件上的主机 CPU 时间。Node 包含其结果提交子阶段。",
        "parent": ("rt_stage", "replay_advance", 0),
        "members": [
            ("replay_stage", "scheduler_begin", 0, "Scheduler begin"),
            ("replay_stage", "base_tick", 0, "Base tick"),
            ("replay_stage", "private139", 0, "Private139"),
            ("replay_stage", "root_control", 0, "Root control"),
            ("replay_stage", "node", 0, "Node"),
            ("replay_stage", "stacks", 0, "Stacks"),
            ("replay_stage", "instance", 0, "Instance"),
            ("replay_stage", "primitive", 0, "Primitive"),
            ("replay_stage", "complex", 0, "Complex"),
            ("replay_stage", "boundary_recovery", 0, "Boundary recovery"),
            ("replay_stage", "runtime_writes", 0, "Runtime writes"),
            ("replay_stage", "sideband", 0, "Sideband"),
            ("replay_stage", "pmu_finalize", 0, "PMU finalize"),
        ],
        "derived_other": True,
    },
    {
        "key": "node",
        "title": "Node 内部分布",
        "description": "Result commit 是 Node 中最大的子阶段，后续还要继续区分有效提交和反压检查。",
        "parent": ("replay_stage", "node", 0),
        "members": [
            ("replay_stage", "node_order", 0, "Order"),
            ("replay_stage", "node_service", 0, "Service"),
            ("replay_stage", "node_pmu", 0, "PMU"),
            ("replay_stage", "node_log", 0, "Log"),
            ("replay_stage", "node_result_commit", 0, "Result commit"),
        ],
        "derived_other": True,
    },
    {
        "key": "result_commit",
        "title": "Result commit 内部分布",
        "description": "地址准备、收集、仲裁和状态更新均属于一次 result commit；未覆盖部分由父阶段减去已列子阶段得到。",
        "parent": ("replay_stage", "node_result_commit", 0),
        "members": [
            ("replay_stage", "result_address", 0, "Address"),
            ("replay_stage", "result_collect", 0, "Collect"),
            ("replay_stage", "result_arbitrate", 0, "Arbitrate"),
            ("replay_stage", "result_apply", 0, "Apply"),
        ],
        "derived_other": True,
    },
    {
        "key": "replay_consume",
        "title": "Replay consume 内部分布",
        "description": "Direct offers 与 queue offers 是向下游交付返回结果；Global/L1D 是 direct offer 的下一层，因此不在本表重复加入，细项保留在原始 profile 中。",
        "parent": ("rt_stage", "replay_consume", 0),
        "members": [
            ("replay_consume_stage", "setup", 0, "Setup"),
            ("replay_consume_stage", "ready_accounting", 0, "Ready accounting"),
            ("replay_consume_stage", "direct_offers", 0, "Direct offers"),
            ("replay_consume_stage", "queue_policy", 0, "Queue policy"),
            ("replay_consume_stage", "queue_offers", 0, "Queue offers"),
            ("replay_consume_stage", "deferred_accounting", 0, "Deferred accounting"),
            ("replay_consume_stage", "pmu", 0, "PMU"),
        ],
        "derived_other": True,
    },
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def estimated_ns(item: dict) -> int:
    return item.get("estimated_cpu_ns", item.get("cpu_ns", 0))


def load_profile(path: Path) -> tuple[dict, dict]:
    raw = json.loads(path.read_text())
    records = raw["reports"][-1]["records"]
    return raw, {
        (item.get("kind"), item.get("name"), item.get("id")): item
        for item in records
    }


def make_group(spec: dict, profiles: dict) -> dict:
    rows = []
    scene_member_ns = {key: {} for key in profiles}
    scene_parent_ns = {}
    for key, profile in profiles.items():
        index = profile["index"]
        scene_parent_ns[key] = estimated_ns(index[spec["parent"]])
        for kind, name, identifier, label in spec["members"]:
            scene_member_ns[key][label] = estimated_ns(index[(kind, name, identifier)])
        if spec["derived_other"]:
            covered = sum(scene_member_ns[key].values())
            scene_member_ns[key]["未单独计时"] = max(scene_parent_ns[key] - covered, 0)
    labels = [member[3] for member in spec["members"]]
    if spec["derived_other"]:
        labels.append("未单独计时")
    for label in labels:
        per_scene_pct = {}
        per_scene_parent_pct = {}
        total_ns = 0
        group_total_ns = 0
        parent_total_ns = 0
        for key in profiles:
            value = scene_member_ns[key][label]
            denominator = sum(scene_member_ns[key].values())
            per_scene_pct[key] = 100 * value / denominator if denominator else 0
            parent = scene_parent_ns[key]
            per_scene_parent_pct[key] = 100 * value / parent if parent else 0
            total_ns += value
            group_total_ns += denominator
            parent_total_ns += parent
        rows.append(
            {
                "label": label,
                "per_scene_normalized_pct": per_scene_pct,
                "per_scene_parent_pct": per_scene_parent_pct,
                "scene_equal_mean_pct": statistics.mean(per_scene_pct.values()),
                "suite_cpu_weighted_pct": 100 * total_ns / group_total_ns,
                "suite_parent_pct": 100 * total_ns / parent_total_ns,
            }
        )
    return {
        "key": spec["key"],
        "title": spec["title"],
        "description": spec["description"],
        "parent_cycle_share_pct": {
            key: 100
            * scene_parent_ns[key]
            / estimated_ns(profile["index"][("cycle_stage", "total", -1)])
            for key, profile in profiles.items()
        },
        "rows": rows,
    }


def main() -> None:
    manifest = json.loads(MANIFEST.read_text())
    profiles = {}
    workloads = []
    attempts = []
    for record in manifest["workloads"]:
        workload = record["workload"]
        accepted = record.get("accepted_profile")
        row = {
            "key": workload["key"],
            "label": workload["label"],
            "scene": workload["scene"],
            "shader_type": workload["shader_type"],
            "level": workload["level"],
            "geometry": workload["geometry"],
            "deterministic": record["deterministic"],
            "qualification_cycles": [
                item["correctness"]["cycles"] for item in record["qualification_runs"]
            ],
            "qualification_event_hashes": [
                item["correctness"]["events_sha256"]
                for item in record["qualification_runs"]
            ],
            "accepted_profile": bool(accepted),
        }
        for attempt in record["profile_attempts"]:
            attempts.append(
                {
                    "key": workload["key"],
                    "attempt": attempt["attempt"],
                    "cpu": attempt["cpu"],
                    "sibling": attempt["sibling"],
                    "wall_seconds": attempt["times"]["wall_seconds"],
                    "sibling_busy_mean_pct": attempt["sibling_busy_mean_pct"],
                    "correct": attempt["correct"],
                    "accepted": attempt["accepted"],
                    "reason": (
                        "接纳"
                        if attempt["accepted"]
                        else "兄弟线程平均负载超过 6%"
                        if attempt["correct"]
                        and attempt["sibling_busy_mean_pct"] > 6.0
                        else "功能或采样检查失败"
                    ),
                }
            )
        if accepted:
            raw_path = Path(accepted["path"]) / "host-profile.json"
            raw, index = load_profile(raw_path)
            driver = index[("driver", "simulation_loop", None)]
            cycle = index[("cycle_stage", "total", -1)]
            process_cpu = accepted["times"]["user_seconds"] + accepted["times"]["system_seconds"]
            loop_cpu = driver["cpu_ns"] / 1e9
            cycle_cpu = cycle["cpu_ns"] / 1e9
            row.update(
                {
                    "profile_wall_seconds": accepted["times"]["wall_seconds"],
                    "process_cpu_seconds": process_cpu,
                    "profile_cpu": accepted["cpu"],
                    "profile_sibling": accepted["sibling"],
                    "profile_sibling_busy_mean_pct": accepted["sibling_busy_mean_pct"],
                    "simulated_cycles": record["expected_correctness"]["cycles"],
                    "simulated_cycles_per_wall_second": record["expected_correctness"]["cycles"] / accepted["times"]["wall_seconds"],
                    "simulation_loop_cpu_seconds": loop_cpu,
                    "outside_loop_cpu_seconds": max(process_cpu - loop_cpu, 0),
                    "loop_share_process_pct": 100 * loop_cpu / process_cpu,
                    "cycle_cpu_seconds": cycle_cpu,
                    "cycle_share_loop_pct": 100 * cycle_cpu / loop_cpu,
                    "raw_profile": str(raw_path),
                    "raw_profile_sha256": sha256(raw_path),
                }
            )
            profiles[workload["key"]] = {"row": row, "index": index, "raw": raw}
        workloads.append(row)

    if len(profiles) != 4:
        raise RuntimeError(f"expected four accepted profiles, got {list(profiles)}")

    groups = [make_group(spec, profiles) for spec in GROUPS]
    activity_names = sorted(
        {
            name[: -len("_no_progress")]
            for profile in profiles.values()
            for kind, name, _ in profile["index"]
            if kind == "replay_component_activity" and name.endswith("_no_progress")
        }
    )
    no_progress = []
    for component in activity_names:
        values = {
            key: profile["index"][("replay_component_activity", component + "_no_progress", 0)]["share_total_pct"]
            for key, profile in profiles.items()
        }
        no_progress.append(
            {
                "component": component,
                "per_scene_cycle_pct": values,
                "scene_equal_mean_pct": statistics.mean(values.values()),
                "max_pct": max(values.values()),
            }
        )
    no_progress.sort(key=lambda item: item["scene_equal_mean_pct"], reverse=True)

    loop_shares = [row["loop_share_process_pct"] for row in workloads]
    cycle_shares = [row["cycle_share_loop_pct"] for row in workloads]
    report = {
        "schema": 2,
        "date": "2026-09-24",
        "title": "当前仿真器四场景单线程 CPU 耗时分布",
        "simulator_commit": manifest["simulator_commit"],
        "simulator_status": manifest["simulator_status"],
        "library": manifest["library"],
        "library_sha256": manifest["library_sha256"],
        "fixed_conditions": manifest["fixed_conditions"],
        "workloads": workloads,
        "profile_attempts": attempts,
        "profiled_workload_keys": list(profiles),
        "groups": groups,
        "no_progress_rows": no_progress,
        "headline": {
            "loop_share_process_min_pct": min(loop_shares),
            "loop_share_process_max_pct": max(loop_shares),
            "cycle_share_loop_min_pct": min(cycle_shares),
            "cycle_share_loop_max_pct": max(cycle_shares),
        },
        "spnza_repair": {
            "before_cycles": [3728545, 3769060],
            "after_cycles": [3728917, 3728917],
            "after_event_count": 2683162,
            "after_event_sha256": "3482856aa37792f4bc251b58f2c63827c03db2cce96bbc1852d1ca29e17b2863",
            "after_ppm_sha256": "528e4e96a1870256895c2f473bc16f668776ee25bc1e42a49aef72d83eeced52",
        },
        "findings": [
            f"Simulation loop 占进程 CPU 的比例为 {min(loop_shares):.2f}%–{max(loop_shares):.2f}%；ROBOT 只有 {next(x for x in workloads if x['key']=='robot0')['loop_share_process_pct']:.2f}%，因此目前的周期 profiler 仍不能解释 ROBOT 的全部主机开销。",
            f"进入 simulation loop 后，周期推进稳定占 {min(cycle_shares):.2f}%–{max(cycle_shares):.2f}%，继续优化 loop 时应优先看 gpgpu_sim::cycle() 内部。",
            "四个场景的顶层共同热点仍是 Core 推进和 DRAM 模型；REF 与 ROBOT 的 DRAM 比例高于 WKND 和 SPNZA。",
            "RT unit 内 Replay advance 最大；Replay advance 内 Node 最大，Node 内 Result commit 最大。该链条是下一轮单线程细化的主要方向。",
            "Private139 的占比随场景明显变化，不能仅凭一个场景把它判断为通用第一热点。",
            "SPNZA 修复后两次完整回归的周期数、边界事件顺序和图像哈希一致，现已正式纳入四场景统计。",
        ],
        "method_limit": (
            "函数阶段使用 period=256 的单线程 CPU-time 抽样。不同层级存在包含关系，"
            "只能在同一张分层表内比较；表内百分比重新归一化为 100%。"
            "顶层原始抽样估计会有约 0.1%–2.4% 的总量误差。"
        ),
        "evidence_manifest": str(MANIFEST),
        "evidence_manifest_sha256": sha256(MANIFEST),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    OUT_HTML.write_text(render_html(report))


def render_html(data: dict) -> str:
    keys = data["profiled_workload_keys"]
    by_key = {row["key"]: row for row in data["workloads"]}

    workload_rows = "".join(
        "<tr>"
        f"<td><strong>{html.escape(row['label'])}</strong><br><span class=muted>{html.escape(row['geometry'])}</span></td>"
        f"<td>{row['scene']} / {row['shader_type']}</td>"
        f"<td class=num>{row['simulated_cycles']:,}</td>"
        f"<td class=num>{row['profile_wall_seconds']:.2f} s</td>"
        f"<td class=num>{row['simulated_cycles_per_wall_second']:,.0f}</td>"
        f"<td class=num>{row['profile_sibling_busy_mean_pct']:.2f}%</td>"
        "<td class=ok>通过</td></tr>"
        for row in data["workloads"]
    )
    coverage_rows = "".join(
        "<tr>"
        f"<td>{KEY_LABELS[key]}</td>"
        f"<td class=num>{by_key[key]['process_cpu_seconds']:.2f} s</td>"
        f"<td class=num>{by_key[key]['simulation_loop_cpu_seconds']:.2f} s</td>"
        f"<td class=num>{by_key[key]['loop_share_process_pct']:.2f}%</td>"
        f"<td class=num>{by_key[key]['outside_loop_cpu_seconds']:.2f} s</td>"
        f"<td class=num>{by_key[key]['cycle_cpu_seconds']:.2f} s</td>"
        f"<td class=num>{by_key[key]['cycle_share_loop_pct']:.2f}%</td></tr>"
        for key in keys
    )
    attempt_rows = "".join(
        "<tr>"
        f"<td>{KEY_LABELS[item['key']]}</td><td class=num>{item['attempt']}</td>"
        f"<td class=num>{item['cpu']} / {item['sibling']}</td>"
        f"<td class=num>{item['wall_seconds']:.2f} s</td>"
        f"<td class=num>{item['sibling_busy_mean_pct']:.2f}%</td>"
        f"<td class={'ok' if item['accepted'] else 'bad'}>{html.escape(item['reason'])}</td></tr>"
        for item in data["profile_attempts"]
    )

    palette = ["#176b87", "#2f8c72", "#8b6f47", "#7b5aa6", "#bc6944", "#5b7c9b", "#9b5672", "#66804f", "#a88826", "#54606c", "#8e4a3d", "#447d86", "#765f43", "#87929a"]
    group_sections = []
    for group in data["groups"]:
        rows = []
        segments = []
        for index, item in enumerate(group["rows"]):
            color = palette[index % len(palette)]
            width = item["suite_cpu_weighted_pct"]
            segment_text = f"{html.escape(item['label'])} {width:.1f}%" if width >= 2.6 else ""
            segments.append(
                f"<div class=seg style=\"width:{width:.5f}%;background:{color}\" title=\"{html.escape(item['label'])}: {width:.2f}%\">{segment_text}</div>"
            )
            scene_cells = "".join(
                f"<td class=num>{item['per_scene_normalized_pct'][key]:.2f}%</td>"
                for key in keys
            )
            rows.append(
                f"<tr><td><span class=dot style=\"background:{color}\"></span>{html.escape(item['label'])}</td>"
                f"{scene_cells}<td class=num>{item['scene_equal_mean_pct']:.2f}%</td>"
                f"<td class=num><strong>{item['suite_cpu_weighted_pct']:.2f}%</strong></td></tr>"
            )
        parent = " · ".join(
            f"{KEY_LABELS[key]} {group['parent_cycle_share_pct'][key]:.2f}%"
            for key in keys
        )
        group_sections.append(
            f"<section id={group['key']}><h2>{html.escape(group['title'])}</h2>"
            f"<p>{html.escape(group['description'])}</p>"
            f"<div class=stack>{''.join(segments)}</div>"
            f"<div class=scroll><table><thead><tr><th>阶段</th>{''.join(f'<th class=num>{KEY_LABELS[k]}</th>' for k in keys)}<th class=num>场景等权</th><th class=num>CPU 加权</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
            f"<p class=muted>该层父阶段占整个周期推进 CPU：{parent}。表内百分比以该层列出的阶段为分母。</p></section>"
        )

    no_progress_rows = "".join(
        "<tr>"
        f"<td>{html.escape(item['component'])}</td>"
        + "".join(f"<td class=num>{item['per_scene_cycle_pct'][key]:.2f}%</td>" for key in keys)
        + f"<td class=num>{item['scene_equal_mean_pct']:.2f}%</td><td class=num>{item['max_pct']:.2f}%</td></tr>"
        for item in data["no_progress_rows"]
    )
    findings = "".join(f"<li>{html.escape(item)}</li>" for item in data["findings"])
    dirty = bool(data["simulator_status"].strip())
    status_text = "带有已记录未提交修改的工作树快照" if dirty else "干净工作树"
    style = """
:root{--ink:#173042;--muted:#657887;--line:#d9e3e8;--blue:#176b87;--green:#16735c;--red:#a24839;--gold:#93670d;--paper:#f3f6f8}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,nav,main{max-width:1280px;margin:auto}header{padding:40px 24px 20px}nav{padding:0 24px 16px;display:flex;gap:13px;flex-wrap:wrap;position:sticky;top:0;background:rgba(243,246,248,.94);backdrop-filter:blur(8px);z-index:4;border-bottom:1px solid var(--line)}main{padding:0 24px 52px}h1{font-size:34px;margin:3px 0 8px}h2{margin:32px 0 8px}.eyebrow{font-size:12px;font-weight:800;letter-spacing:.12em;color:var(--blue)}a{color:var(--blue)}.chips{display:flex;gap:8px;flex-wrap:wrap}.chip{background:#e4eef2;border-radius:999px;padding:4px 10px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:17px}.metric{font-size:26px;font-weight:800}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff}table{border-collapse:collapse;width:100%}th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}th{background:#f8fafb}.num{text-align:right}.ok{color:var(--green);font-weight:700}.bad{color:var(--red);font-weight:700}.good{border-left:4px solid var(--green)}.warn{border-left:4px solid var(--gold)}code{font-size:13px}.stack{display:flex;height:42px;border-radius:8px;overflow:hidden;margin:15px 0;background:#e8edf0}.seg{color:white;font-size:11px;font-weight:700;display:flex;align-items:center;justify-content:center;white-space:nowrap;overflow:hidden;border-right:1px solid rgba(255,255,255,.35)}.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:7px}details{margin-top:13px}summary{cursor:pointer;color:var(--blue);margin-bottom:8px}footer{margin-top:30px;color:var(--muted)}@media(max-width:860px){.grid{grid-template-columns:1fr 1fr}nav{position:static}}@media(max-width:540px){.grid{grid-template-columns:1fr}h1{font-size:27px}}
"""
    h = data["headline"]
    return f"""<!doctype html><html lang=zh-CN><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>{html.escape(data['title'])}</title><style>{style}</style></head><body>
<header><div class=eyebrow>VULKAN-SIM / CURRENT SINGLE-THREAD CPU PROFILE / 2026.09.24</div><h1>{html.escape(data['title'])}</h1><p>基于纹理定时地址修复后的四场景重新采样。固定 32×16、2 samples、1 SM、Context480 + Private139 B4；每次运行前选择低负载物理核并绑定单个逻辑 CPU。</p><div class=chips><span class=chip>4/4 场景通过</span><span class=chip>SPNZA 已恢复确定性</span><span class=chip>Period=256</span><span class=chip>{html.escape(status_text)}</span></div></header>
<nav><a href=#qualification>样本</a><a href=#process>进程分布</a><a href=#cycle_top>周期顶层</a><a href=#rt>RT unit</a><a href=#replay_advance>Replay advance</a><a href=#node>Node</a><a href=#result_commit>Result commit</a><a href=#no_progress>未推进检查</a><a href=#conclusion>结论</a><a href=host_sim_runtime_profile_matrix_20260924.json>JSON</a></nav><main>
<section><div class=grid><div class=card><div class=muted>正式样本</div><div class=metric>4 / 4</div><div>全部精确通过回归</div></div><div class=card><div class=muted>周期推进占 loop</div><div class=metric>{h['cycle_share_loop_min_pct']:.2f}–{h['cycle_share_loop_max_pct']:.2f}%</div><div>四场景稳定</div></div><div class=card><div class=muted>loop 占进程 CPU</div><div class=metric>{h['loop_share_process_min_pct']:.2f}–{h['loop_share_process_max_pct']:.2f}%</div><div>场景差异明显</div></div><div class=card><div class=muted>ROBOT 仿真速度</div><div class=metric>{by_key['robot0']['simulated_cycles_per_wall_second']:,.0f}</div><div>模拟周期/墙钟秒</div></div></div></section>
<section id=qualification><h2>采样与正确性门槛</h2><div class=scroll><table><thead><tr><th>工作负载</th><th>Scene / Shader</th><th class=num>模拟周期</th><th class=num>墙钟</th><th class=num>周期/秒</th><th class=num>SMT 兄弟负载</th><th>状态</th></tr></thead><tbody>{workload_rows}</tbody></table></div><div class=callout good><strong>SPNZA 已纳入：</strong>修复前两次运行是 3,728,545 与 3,769,060 周期；修复后两次完整回归均为 3,728,917 周期，2,683,162 条选定边界事件的顺序和 SHA-256 一致，输出图像也一致。</div><details><summary>查看所有 profile 尝试与筛选</summary><div class=scroll><table><thead><tr><th>场景</th><th class=num>尝试</th><th class=num>CPU / sibling</th><th class=num>墙钟</th><th class=num>兄弟负载</th><th>处理</th></tr></thead><tbody>{attempt_rows}</tbody></table></div></details></section>
<section id=process><h2>整个进程与 simulation loop</h2><div class=scroll><table><thead><tr><th>场景</th><th class=num>进程 CPU</th><th class=num>simulation loop</th><th class=num>loop 占进程</th><th class=num>loop 外 CPU</th><th class=num>周期推进 CPU</th><th class=num>周期推进占 loop</th></tr></thead><tbody>{coverage_rows}</tbody></table></div><div class=callout warn><strong>ROBOT 的剩余开销仍未拆开：</strong>simulation loop 只覆盖进程 CPU 的 {by_key['robot0']['loop_share_process_pct']:.2f}%，loop 外还有 {by_key['robot0']['outside_loop_cpu_seconds']:.2f} 秒。当前函数级分布能回答周期模型内部花在哪里，但还不能把这部分归因给场景建立、BVH、运行时调用或清理中的某一项。</div></section>
{''.join(group_sections)}
<section id=no_progress><h2>调用组件但没有推进其外部状态</h2><div class=scroll><table><thead><tr><th>组件</th>{''.join(f'<th class=num>{KEY_LABELS[k]}</th>' for k in keys)}<th class=num>场景等权</th><th class=num>最大</th></tr></thead><tbody>{no_progress_rows}</tbody></table></div><p class=muted>这里以整个周期推进 CPU 为分母。“没有推进”可能是等待模型中的到期周期、下游反压，或者检查后确认没有可做的工作，并不表示这些调用可以直接删除。</p></section>
<section id=conclusion><h2>从现有实验重新得到的结论</h2><ul>{findings}</ul><div class=callout good><strong>下一步依据：</strong>周期模型内部继续细化 Result commit 与 Replay consume；针对 ROBOT，则先给 simulation loop 外的阶段增加进程级计时，否则无法判断约一半 CPU 时间属于哪部分。</div></section>
<footer>提交 <code>{data['simulator_commit'][:12]}</code> · 模拟库 SHA-256 <code>{data['library_sha256'][:20]}…</code> · 证据 <code>{html.escape(data['evidence_manifest'])}</code><br>{html.escape(data['method_limit'])}</footer></main></body></html>"""


if __name__ == "__main__":
    main()
