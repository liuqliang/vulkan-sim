#!/usr/bin/env python3
"""Render the current multi-workload host profiling report."""

from __future__ import annotations

from pathlib import Path
import hashlib
import html
import json
import statistics


REPO = Path(__file__).resolve().parents[2]
WORKSPACE = REPO.parent
EVIDENCE = WORKSPACE / "tmp/host-profile-matrix-20260924"
MANIFEST = EVIDENCE / "manifest.json"
OUT_JSON = REPO / "doc/host_sim_runtime_profile_matrix_20260924.json"
OUT_HTML = REPO / "doc/host_sim_runtime_profile_matrix_20260924.html"

STAGES = [
    ("cycle_stage", "core", -1, "Core"),
    ("cycle_stage", "dram", -1, "DRAM"),
    ("cycle_stage", "icnt_transfer", -1, "Interconnect transfer"),
    ("cycle_stage", "l2", -1, "L2"),
    ("shader_stage", "rt_unit", 0, "RT unit（嵌套于 Core）"),
    ("shader_stage", "execute", 0, "Shader execute（嵌套）"),
    ("shader_stage", "issue", 0, "Shader issue"),
    ("shader_stage", "ldst_unit", 0, "LD/ST unit"),
    ("rt_stage", "replay_advance", 0, "Replay advance"),
    ("rt_stage", "replay_consume", 0, "Replay consume"),
    ("rt_stage", "completion", 0, "Completion"),
    ("replay_stage", "node", 0, "Node（含 result commit）"),
    ("replay_stage", "node_result_commit", 0, "Node result commit（Node 子项）"),
    ("replay_stage", "private139", 0, "Private139"),
    ("replay_stage", "instance", 0, "Instance"),
    ("replay_stage", "primitive", 0, "Primitive"),
    ("replay_stage", "complex", 0, "Complex"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_profile(path: Path):
    raw = json.loads(path.read_text())
    records = raw["reports"][-1]["records"]
    return raw, {
        (item.get("kind"), item.get("name"), item.get("id")): item
        for item in records
    }


def main():
    manifest = json.loads(MANIFEST.read_text())
    profiles = {}
    workload_rows = []
    nondeterministic = []
    for workload_record in manifest["workloads"]:
        workload = workload_record["workload"]
        accepted = workload_record.get("accepted_profile")
        qualifications = workload_record["qualification_runs"]
        row = {
            "key": workload["key"],
            "label": workload["label"],
            "scene": workload["scene"],
            "shader_type": workload["shader_type"],
            "level": workload["level"],
            "geometry": workload["geometry"],
            "deterministic": workload_record["deterministic"],
            "qualification_cycles": [
                item["correctness"]["cycles"] for item in qualifications
            ],
            "qualification_wall_seconds": [
                item["times"]["wall_seconds"] for item in qualifications
            ],
            "image_hashes": [
                item["correctness"]["ppm_sha256"] for item in qualifications
            ],
            "event_counts": [
                item["correctness"]["event_count"] for item in qualifications
            ],
            "event_hashes": [
                item["correctness"]["events_sha256"] for item in qualifications
            ],
            "accepted_profile": bool(accepted),
        }
        if accepted:
            raw_path = Path(accepted["path"]) / "host-profile.json"
            raw, index = load_profile(raw_path)
            driver = index[("driver", "simulation_loop", None)]
            cycle = index[("cycle_stage", "total", -1)]
            process_cpu = accepted["times"]["user_seconds"] + accepted["times"]["system_seconds"]
            loop_cpu = driver["cpu_ns"] / 1e9
            row.update(
                {
                    "profile_wall_seconds": accepted["times"]["wall_seconds"],
                    "profile_user_seconds": accepted["times"]["user_seconds"],
                    "profile_system_seconds": accepted["times"]["system_seconds"],
                    "profile_cpu": accepted["cpu"],
                    "profile_sibling": accepted["sibling"],
                    "profile_sibling_busy_mean_pct": accepted[
                        "sibling_busy_mean_pct"
                    ],
                    "simulated_cycles": workload_record["expected_correctness"][
                        "cycles"
                    ],
                    "cycle_calls": cycle["calls"],
                    "cycle_cpu_seconds": cycle["cpu_ns"] / 1e9,
                    "simulation_loop_cpu_seconds": loop_cpu,
                    "loop_share_of_process_cpu_pct": 100 * loop_cpu / process_cpu,
                    "outside_loop_process_cpu_seconds": process_cpu - loop_cpu,
                    "inside_loop_cycle_share_pct": 100 * cycle["cpu_ns"] / driver["cpu_ns"],
                    "simulated_cycles_per_wall_second": workload_record[
                        "expected_correctness"
                    ]["cycles"]
                    / accepted["times"]["wall_seconds"],
                    "raw_profile": str(raw_path),
                    "raw_profile_sha256": sha256(raw_path),
                }
            )
            profiles[workload["key"]] = {
                "row": row,
                "index": index,
                "raw": raw,
            }
        else:
            first, second = qualifications
            mismatch = {
                key: [first["correctness"][key], second["correctness"][key]]
                for key in first["correctness"]
                if first["correctness"][key] != second["correctness"][key]
            }
            row["mismatches"] = mismatch
            nondeterministic.append(row)
        workload_rows.append(row)

    stage_rows = []
    for kind, name, identifier, label in STAGES:
        values = {
            key: profile["index"][(kind, name, identifier)]["share_total_pct"]
            for key, profile in profiles.items()
        }
        estimated_ns = {
            key: profile["index"][(kind, name, identifier)].get(
                "estimated_cpu_ns",
                profile["index"][(kind, name, identifier)].get("cpu_ns", 0),
            )
            for key, profile in profiles.items()
        }
        total_cycle_ns = sum(
            profile["index"][("cycle_stage", "total", -1)]["cpu_ns"]
            for profile in profiles.values()
        )
        stage_rows.append(
            {
                "kind": kind,
                "name": name,
                "label": label,
                "shares": values,
                "scene_equal_mean_pct": statistics.mean(values.values()),
                "min_pct": min(values.values()),
                "max_pct": max(values.values()),
                "suite_cpu_weighted_pct": 100 * sum(estimated_ns.values()) / total_cycle_ns,
            }
        )

    activity_names = sorted(
        {
            item[1][: -len("_no_progress")]
            for profile in profiles.values()
            for item in profile["index"]
            if item[0] == "replay_component_activity"
            and item[1].endswith("_no_progress")
        }
    )
    activity_rows = []
    for component in activity_names:
        shares = {}
        calls = {}
        for key, profile in profiles.items():
            item = profile["index"][
                ("replay_component_activity", component + "_no_progress", 0)
            ]
            shares[key] = item["share_total_pct"]
            calls[key] = item["calls"]
        activity_rows.append(
            {
                "component": component,
                "shares": shares,
                "calls": calls,
                "scene_equal_mean_pct": statistics.mean(shares.values()),
                "max_pct": max(shares.values()),
            }
        )
    activity_rows.sort(key=lambda item: item["scene_equal_mean_pct"], reverse=True)

    report = {
        "schema": 1,
        "date": "2026-09-24",
        "title": "Current merged multi-workload single-thread host profile",
        "simulator_commit": manifest["simulator_commit"],
        "simulator_status": manifest["simulator_status"],
        "library": manifest["library"],
        "library_sha256": manifest["library_sha256"],
        "fixed_conditions": manifest["fixed_conditions"],
        "workloads": workload_rows,
        "profiled_workload_keys": list(profiles),
        "stage_rows": stage_rows,
        "no_progress_rows": activity_rows,
        "nondeterministic_workloads": nondeterministic,
        "spnza_first_divergence": {
            "event_line": 59561,
            "cycle": 58488,
            "run_1_event": "Private139 result write acknowledgement for request 15495",
            "run_2_event": "Private139 atomic read launch for request 15142",
            "interpretation": (
                "The rendered image, result-commit count, and selected event count match, "
                "but timing and event order diverge. SPNZA is a timing-determinism failure, "
                "not an observed image mismatch in these two runs."
            ),
        },
        "findings": [
            "All three qualified scenes keep 98.35% to 98.67% of simulation-loop CPU inside cycle advancement.",
            "Core remains 67.86% to 71.80% and DRAM 16.74% to 22.32% of cycle CPU across every qualified scene.",
            "Replay advance remains 39.98% to 50.34%, Replay consume 8.76% to 11.99%, Node 21.31% to 26.33%, and Node result commit 16.54% to 20.21% across the three scenes.",
            "Private139 is workload-sensitive: 8.62% on WKND/18, 3.01% on REF, and 7.47% on ROBOT. It is not the first universal target by itself.",
            "ROBOT exposes a separate end-to-end cost: the measured simulation loop covers only 50.70% of process CPU, versus 79.93% on WKND/18 and 88.20% on REF.",
            "SPNZA repeats the same image, result-commit count, and event count but changes total cycles and event ordering, so it cannot yet supply a trustworthy profile or small performance delta.",
        ],
        "next_actions": [
            "Add process-level timing around scene setup, BVH construction, shader/runtime setup, every simulation-loop invocation, and teardown to locate ROBOT's CPU time outside the current loop profile.",
            "Split Node result commit and Replay consume into substages on the same three deterministic scenes; require a candidate to improve more than one scene and report its worst regression.",
            "Trace SPNZA from the first event-order divergence near cycle 58,488 and identify the unordered or host-timing-dependent choice before admitting it to performance averages.",
            "Keep WKND/18, REF, ROBOT, and SPNZA as the four-scene regression set. Treat SPNZA as diagnostic-only until deterministic; after repair, require all four to pass exact cycle, event-order, and image checks.",
        ],
        "method_limit": (
            "Stage percentages use a period-256 single-thread CPU-time sampler. Nested rows "
            "must not be added together. Scene-equal means describe these selected scenes, "
            "while suite CPU-weighted values describe one execution of each qualified scene "
            "and are dominated by the larger workloads."
        ),
        "evidence_manifest": str(MANIFEST),
        "evidence_manifest_sha256": sha256(MANIFEST),
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    OUT_HTML.write_text(render_html(report))


def render_html(data):
    def f(value, digits=2):
        return f"{value:,.{digits}f}"

    by_key = {row["key"]: row for row in data["workloads"]}
    keys = data["profiled_workload_keys"]
    key_labels = {"wknd18": "WKND/18", "ref0": "REF/0", "robot0": "ROBOT/0"}
    workload_rows = []
    for item in data["workloads"]:
        cycles = " / ".join(f"{x:,}" for x in item["qualification_cycles"])
        status = "合格并采样" if item["accepted_profile"] else "不稳定，未采样"
        profile_wall = (
            f"{item['profile_wall_seconds']:.2f} s"
            if item["accepted_profile"]
            else "—"
        )
        workload_rows.append(
            f"<tr><td>{html.escape(item['label'])}</td><td>{item['scene']} / {item['shader_type']}</td>"
            f"<td>{html.escape(item['level'])}</td><td class=num>{cycles}</td>"
            f"<td class=num>{profile_wall}</td><td class={'ok' if item['accepted_profile'] else 'bad'}>{status}</td></tr>"
        )

    coverage_rows = []
    for key in keys:
        item = by_key[key]
        coverage_rows.append(
            f"<tr><td>{key_labels[key]}</td><td class=num>{item['simulated_cycles']:,}</td>"
            f"<td class=num>{item['profile_wall_seconds']:.2f} s</td>"
            f"<td class=num>{item['simulated_cycles_per_wall_second']:,.0f}</td>"
            f"<td class=num>{item['inside_loop_cycle_share_pct']:.2f}%</td>"
            f"<td class=num>{item['loop_share_of_process_cpu_pct']:.2f}%</td>"
            f"<td class=num>{item['outside_loop_process_cpu_seconds']:.2f} s</td></tr>"
        )

    stage_rows = []
    for item in data["stage_rows"]:
        shares = "".join(
            f"<td class=num>{item['shares'][key]:.2f}%</td>" for key in keys
        )
        stage_rows.append(
            f"<tr><td>{html.escape(item['label'])}</td>{shares}"
            f"<td class=num>{item['scene_equal_mean_pct']:.2f}%</td>"
            f"<td class=num>{item['min_pct']:.2f}–{item['max_pct']:.2f}%</td>"
            f"<td class=num>{item['suite_cpu_weighted_pct']:.2f}%</td></tr>"
        )

    activity_rows = []
    for item in data["no_progress_rows"]:
        shares = "".join(
            f"<td class=num>{item['shares'][key]:.2f}%</td>" for key in keys
        )
        activity_rows.append(
            f"<tr><td>{html.escape(item['component'])}</td>{shares}"
            f"<td class=num>{item['scene_equal_mean_pct']:.2f}%</td>"
            f"<td class=num>{item['max_pct']:.2f}%</td></tr>"
        )

    findings = "".join(f"<li>{html.escape(x)}</li>" for x in data["findings"])
    next_actions = "".join(f"<li>{html.escape(x)}</li>" for x in data["next_actions"])
    commit = data["simulator_commit"][:8]
    style = """
:root{--ink:#173042;--muted:#617483;--line:#d8e2e8;--blue:#176b87;--green:#16735c;--gold:#9a6908;--red:#a24839;--paper:#f4f7f9}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.58 system-ui,-apple-system,"Segoe UI",sans-serif}header,nav,main{max-width:1240px;margin:auto}header{padding:42px 24px 20px}nav{padding:0 24px 18px;display:flex;gap:14px;flex-wrap:wrap}main{padding:0 24px 48px}h1{font-size:34px;margin:4px 0 8px}h2{margin-top:32px}.eyebrow{font-size:12px;font-weight:800;letter-spacing:.12em;color:var(--blue)}a{color:var(--blue)}.chips{display:flex;gap:8px;flex-wrap:wrap}.chip{background:#e8f0f4;border-radius:999px;padding:4px 10px}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card,.callout{background:#fff;border:1px solid var(--line);border-radius:10px;padding:17px}.metric{font-size:27px;font-weight:800}.muted{color:var(--muted)}.scroll{overflow:auto;border:1px solid var(--line);border-radius:10px;background:#fff}table{border-collapse:collapse;width:100%}th,td{padding:9px 11px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}.num{text-align:right}.ok{color:var(--green);font-weight:700}.bad{color:var(--red);font-weight:700}.good{border-left:4px solid var(--green)}.warn{border-left:4px solid var(--gold)}.priority{border-left:4px solid var(--blue)}code{font-size:13px}footer{margin-top:28px;color:var(--muted)}@media(max-width:820px){.grid{grid-template-columns:1fr 1fr}}@media(max-width:520px){.grid{grid-template-columns:1fr}h1{font-size:28px}}
"""
    return f"""<!doctype html><html lang=zh-CN><head><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>当前版本多场景 Host Profiling</title><style>{style}</style></head><body>
<header><div class=eyebrow>VULKAN-SIM / MULTI-WORKLOAD PROFILE / 2026.09.24</div><h1>当前版本多场景单线程 Profiling</h1><p>干净提交 <code>{commit}</code>，固定 32×16、2 samples、1 SM、Context480 + Private139 B4。先对四个不同复杂度与几何路径的场景做确定性检查，再只采样通过检查的场景。</p><div class=chips><span class=chip>4 个场景已测试</span><span class=chip>3 个场景合格采样</span><span class=chip>1 个时序不稳定</span><span class=chip>Profiler period=256</span></div></header>
<nav><a href=#qualification>场景资格</a><a href=#coverage>端到端覆盖</a><a href=#hotspots>跨场景热点</a><a href=#idle>未推进调用</a><a href=#spnza>SPNZA问题</a><a href=#next>结论与下一步</a><a href=host_sim_runtime_profile_matrix_20260924.json>下载JSON</a><a href=host_sim_runtime_profile_current_20260924.html>原单场景报告</a></nav><main>
<section id=qualification><h2>四场景资格结果</h2><div class=scroll><table><thead><tr><th>工作负载</th><th>Scene / Shader</th><th>覆盖层级</th><th class=num>资格运行周期</th><th class=num>采样墙钟</th><th>状态</th></tr></thead><tbody>{''.join(workload_rows)}</tbody></table></div><p class=muted>WKND/18 复用同一提交和同一库的现有合格样本；其一次资格运行与三次带采样运行保持周期、事件顺序、图像和普通统计完全一致。REF 与 ROBOT 各用两次资格运行建立基线。</p></section>
<section id=coverage><h2>周期模型与端到端进程的关系</h2><div class=scroll><table><thead><tr><th>场景</th><th class=num>模拟周期</th><th class=num>墙钟</th><th class=num>模拟周期/秒</th><th class=num>周期推进占 loop</th><th class=num>loop 占进程 CPU</th><th class=num>loop 外进程 CPU</th></tr></thead><tbody>{''.join(coverage_rows)}</tbody></table></div><div class=callout warn><strong>新的重要发现：</strong>三个场景的 simulation loop 内部都由周期推进主导，但 ROBOT 的 loop 仅覆盖整个进程 CPU 的 50.70%。因此接下来既要优化周期模型，也要给场景准备、BVH/运行时建立、其他 simulation-loop 调用和清理增加进程级计时，才能解释 ROBOT 其余约 157 秒 CPU 时间。</div></section>
<section id=hotspots><h2>跨场景阶段占比</h2><div class=scroll><table><thead><tr><th>阶段</th>{''.join(f'<th class=num>{key_labels[k]}</th>' for k in keys)}<th class=num>场景等权平均</th><th class=num>范围</th><th class=num>套件CPU加权</th></tr></thead><tbody>{''.join(stage_rows)}</tbody></table></div><p class=muted>所有比例都以各自场景的周期推进 CPU 为分母。RT unit、Replay、Node 等是父子嵌套层次，不能纵向相加。“场景等权”让三个场景权重相同；“套件CPU加权”表示三个场景各跑一次的实际宿主成本，主要受 ROBOT 影响。</p><div class=callout priority><strong>稳定的共同热点：</strong>Core、DRAM、Replay advance、Replay consume、Node 和 Node result commit 在三个场景都保持较高占比。Private139 的占比从 3.01% 到 8.62% 波动，单凭 WKND/18 不能把它判断为通用第一目标。</div></section>
<section id=idle><h2>没有推进外部状态的调用</h2><div class=scroll><table><thead><tr><th>组件</th>{''.join(f'<th class=num>{key_labels[k]}</th>' for k in keys)}<th class=num>场景等权平均</th><th class=num>最大</th></tr></thead><tbody>{''.join(activity_rows)}</tbody></table></div><p class=muted>“未推进”不等于可直接删除：其中可能包含 due-cycle 等待、下游反压或检查后确认无工作。Node 在 REF 上达到 15.78%，需要继续拆分才能判断哪些检查可以事件化或跳过。</p></section>
<section id=spnza><h2>SPNZA 暴露的确定性问题</h2><div class=grid><div class=card><div class=muted>运行 1</div><div class=metric>3,728,545</div><div>模拟周期</div></div><div class=card><div class=muted>运行 2</div><div class=metric>3,769,060</div><div>模拟周期</div></div><div class=card><div class=muted>周期差</div><div class=metric>+1.09%</div><div>40,515 周期</div></div><div class=card><div class=muted>图像</div><div class=metric>一致</div><div>PPM SHA-256 相同</div></div></div><div class=callout warn>两次 result commit 都是 647,343，选定事件数都是 2,683,162，输出图像也相同；但事件顺序在第 59,561 行、约 cycle 58,488 首次分叉，最终周期和普通统计哈希不同。这是时序/调度确定性问题。修复前，SPNZA 保留为诊断场景，不参与性能平均。</div></section>
<section id=next><h2>结论与下一步</h2><ul>{findings}</ul><ol>{next_actions}</ol><div class=callout good><strong>后续固定回归集合：</strong>继续保留 WKND/18、SPNZA/0、REF/0、ROBOT/0 四项。所有修改先跑四项资格检查；性能结论只来自精确可重复的场景。SPNZA 修复后再升级为第四个正式 Profiling 样本。</div></section>
<footer>证据清单：<code>{html.escape(data['evidence_manifest'])}</code> · 模拟库 SHA-256：<code>{data['library_sha256'][:20]}…</code>。{html.escape(data['method_limit'])}</footer></main></body></html>"""


if __name__ == "__main__":
    main()
