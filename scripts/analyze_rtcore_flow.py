#!/usr/bin/env python3
"""Build a non-overlapping RTcore CPU tree from one window-profile report.

This is an offline observer. Legacy labels describe C++ call locations, not
hardware ownership. Each edge must have the same per-owner sampling fraction;
unmeasured work stays in a named residual. Activity is a separate observer.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

from parse_host_sim_profile import parse_log
from parse_replay_activity import parse as parse_activity


def ref(kind, name):
    return [(kind, name, 1)]


def node(key, label, refs, children=(), residual="未单独计时的工作"):
    return dict(key=key, label=label, refs=refs, children=list(children),
                residual_label=residual)


R, A, C = "window_rt_stage", "window_replay_stage", "window_replay_consume_stage"
D = "window_rt_detail_stage"


def a(key, label):
    return node(key, label, ref(A, key))


COMMON = node("common_result_commit", "公共 ResultCommit 完成服务",
    ref(A, "node_result_commit"), [
        a("result_address", "后继地址准备 / 预取"),
        a("result_collect", "收集可推进 / 可完成事务"),
        a("result_arbitrate", "事务仲裁与 service_cycle"),
        a("result_apply", "应用完成结果 / RequestControl 更新 / 后继发布"),
    ], "公共提交服务其余工作（含入口准备、检查及观察代码；未进一步分时）")
NODE_LOCAL = node("node_local", "Node 自身及 producer-side 接受",
    ref(A, "node") + [(A, "node_result_commit", -1)], [
        a("node_order", "Node 顺序 / 候选准备"),
        a("node_service", "Node timing service（含结果捕获 / try_accept）"),
        a("node_pmu", "Node PMU 更新"), a("node_log", "Node 日志路径"),
    ], "Node 其余工作 / 公共服务调用前后的包装")
ADVANCE = node("replay_advance", "Replay advance", ref(R, "replay_advance"), [
    a("scheduler_begin", "周期调度状态准备"),
    a("base_tick", "基础 replay tick"),
    a("private139", "Private139 本地 payload 服务（含本地写 ACK）"),
    a("root_control", "Root / RequestControl admission"),
    NODE_LOCAL, COMMON,
    a("stacks", "短栈 / 栈服务路径"),
    a("instance", "Instance（含 enter 接受；restore 使用独立路径）"),
    a("primitive", "Primitive（含结果接受及 native return ingress）"),
    a("complex", "Complex stack 操作与结果接受"),
    a("boundary_recovery", "终态 / native boundary / restore recovery"),
    a("runtime_writes", "运行期写仲裁"),
    a("sideband", "identity / 访存描述符导出及事件检查"),
    a("pmu_finalize", "PMU finalize / frontier 刷新"),
], "advance 包装及未细分工作（不能据此判为空闲）")
L1D = [node(key, label, ref(C, key)) for key, label in [
    ("l1d_prepare", "L1D 请求基础准备"),
    ("l1d_route", "地址空间 / storage 路由"),
    ("l1d_frontend", "L1D 前端仲裁与拒绝路径"),
    ("l1d_memfetch_prepare", "mem_fetch 分配与请求元数据"),
    ("l1d_cache_access", "Cache access 及访问观察"),
    ("l1d_backend", "Cache 返回后的状态 / 接受处理"),
]]
OFFERS = node("offers_combined", "直接及队列 offer（合并以容纳公共子计时）",
    ref(C, "direct_offers") + ref(C, "queue_offers"), [
        node("shared_offer", "Shared memory offer", ref(C, "shared_offer")),
        node("global_offer", "Global / L1D memory offer", ref(C, "global_offer"),
             L1D, "Global offer 外层分流及未细分工作"),
        node("offer_accounting", "接受 / 拒绝结果记账", ref(C, "offer_accounting")),
    ], "offer 循环、快照构造与未细分工作")
CONSUME = node("replay_consume", "Replay consume：向 SM-local memory 接入请求",
    ref(R, "replay_consume"), [
        node("setup", "consume 准备", ref(C, "setup")),
        node("ready_accounting", "就绪 / backlog 记账", ref(C, "ready_accounting")),
        OFFERS, node("queue_policy", "队列 drain / scan 策略", ref(C, "queue_policy")),
        node("deferred_accounting", "延期请求记账", ref(C, "deferred_accounting")),
        node("consume_pmu", "consume PMU", ref(C, "pmu")),
    ], "consume 尾部、包装及未细分工作")
TREE = node("rt_unit", "RT 功能单元调用区段（cycle + caller/issue）",
    ref("window_shader_stage", "rt_unit"), [
        node("replay_prepare", "周期入口 / resident 准备", ref(R, "replay_prepare")),
        ADVANCE, CONSUME,
        node("ingress_retire", "新任务接入及 retire transaction", ref(R, "ingress_retire")),
        node("request_state", "request / warp / MSHR 状态观察", ref(R, "request_state")),
        node("response_writeback", "legacy RT FIFO / writeback / L0 cache tick",
             ref(R, "response_writeback")),
        node("memory_schedule", "legacy memory schedule / replay stall", ref(R, "memory_schedule")),
        node("completion", "完成检查、scoreboard / warp 释放", ref(R, "completion")),
    ], "RT cycle 尾部与 caller active_lanes / issue 等未单独计时工作")


def with_detail_tree(base):
    tree = copy.deepcopy(base)

    def find(item, key):
        if item["key"] == key:
            return item
        for child in item["children"]:
            found = find(child, key)
            if found is not None:
                return found
        return None

    common = find(tree, "common_result_commit")
    body = node("common_body", "公共提交 impl 函数体", ref(D, "common_body"),
        [node("common_setup", "impl 初始化 / 检查 / 观察准备", ref(D, "common_setup"))]
        + common["children"], "body 尾部与未覆盖工作 / 观察边界成本")
    common["children"] = [node("common_call", "公共提交外层调用", ref(D, "common_call"),
        [body], "callee 入口帧、返回及观察边界成本（不能精确等同 stack probe）")]
    common["residual_label"] = "公共服务调用前后 gate / 检查 / 包装与观察工作"
    for parent, key, label in [
        ("node_service", "node_accept", "Node 结果接受 helper（含入口帧）"),
        ("instance", "instance_enter_accept", "Instance-enter 结果接受 helper"),
        ("instance", "instance_restore_accept", "Instance restore 结果捕获 helper"),
        ("primitive", "primitive_accept", "Primitive 结果接受 helper（含入口帧）"),
        ("complex", "complex_result", "Complex ready-result 处理"),
    ]:
        find(tree, parent)["children"].append(node(key, label, ref(D, key)))
    # Immediate ACKs are already in the L1D post-cache segment. Deferred
    # responses and native acceptance have multiple caller contexts and stay
    # separate; they must not be added to this RT-unit root.
    backend = find(tree, "l1d_backend")
    backend["children"] = [
        node("context_ack_offer", "L1D offer 内 Context ACK handler", ref(D, "context_ack_offer")),
        node("pds_ack_offer", "L1D offer 内 PDS ACK handler", ref(D, "pds_ack_offer")),
    ]
    return tree


def build(host_path, activity_path=None):
    records, _ = parse_log(Path(host_path).read_text().splitlines())
    summaries = [r for r in records if r["record_type"] == "host" and r.get("kind") == "summary"]
    if len(summaries) != 1 or summaries[0].get("mode") != "window":
        raise ValueError("require exactly one window-profile report")
    owner_count = summaries[0]["configured_sms"]
    detailed = any(r.get("kind") == D for r in records)
    selected = [r for r in records if r.get("kind") in {R, A, C, D, "window_shader_stage"}]
    rows = {}
    for row in selected:
        key = (row["kind"], row["name"], row["id"])
        if key in rows:
            raise ValueError(f"duplicate owner/stage: {key}")
        if not 0 <= row["id"] < owner_count:
            raise ValueError(f"unexpected owner: {key}")
        rows[key] = row
    checks = []

    def evaluate(spec):
        raw, estimated, fractions = [], [], []
        for owner in range(owner_count):
            raw_total, est_total, fraction = 0, 0, None
            for kind, name, coefficient in spec["refs"]:
                key = (kind, name, owner)
                if key not in rows:
                    raise ValueError(f"missing owner/stage: {key}")
                row = rows[key]
                f = (row["logical_cycles"], row["scope_samples"])
                if f[1] <= 0 or f[1] > f[0]:
                    raise ValueError(f"invalid sample fraction: {key}")
                if fraction is not None and f != fraction:
                    raise ValueError(f"mixed sample fractions: {spec['key']}/{owner}")
                if row["cpu_ns"] < 0 or row["estimated_cpu_ns"] < 0:
                    raise ValueError(f"negative counter: {key}")
                expanded = row["cpu_ns"] * f[0] / f[1]
                if abs(expanded - row["estimated_cpu_ns"]) > 2:
                    raise ValueError(f"reported expansion mismatch: {key}")
                fraction = f
                raw_total += coefficient * row["cpu_ns"]
                est_total += coefficient * row["estimated_cpu_ns"]
            if raw_total < 0 or est_total < 0:
                raise ValueError(f"negative composite: {spec['key']}/{owner}")
            raw.append(raw_total)
            estimated.append(est_total)
            fractions.append(fraction)
        children = [evaluate(child) for child in spec["children"]]
        residuals = []
        for owner in range(owner_count):
            if any(child["_fractions"][owner] != fractions[owner] for child in children):
                raise ValueError(f"parent/child sampling mismatch: {spec['key']}/{owner}")
            remainder = raw[owner] - sum(child["_raw"][owner] for child in children)
            estimate = estimated[owner] - sum(child["_estimated"][owner] for child in children)
            # At most two ns of expansion rounding per source record.
            tolerance = 2 * (len(spec["refs"]) + sum(len(c["refs"]) for c in spec["children"]))
            if remainder < 0 or estimate < -tolerance:
                raise ValueError(f"overlapping or non-contained children: {spec['key']}/{owner}")
            residuals.append(estimate)
            if children:
                checks.append(dict(stage=spec["key"], owner=owner,
                                   raw_parent_ns=raw[owner], raw_residual_ns=remainder,
                                   sampling_fraction=list(fractions[owner]), passed=True))
        result = dict(key=spec["key"], label=spec["label"],
                      legacy_refs=spec["refs"], estimated_cpu_s=sum(estimated) / 1e9,
                      children=children, _raw=raw, _estimated=estimated, _fractions=fractions)
        if children:
            result["residual"] = dict(label=spec["residual_label"],
                                      estimated_cpu_s=sum(residuals) / 1e9)
        return result

    tree = evaluate(with_detail_tree(TREE) if detailed else TREE)
    root_cpu = tree["estimated_cpu_s"]

    def finalize(item, parent_cpu):
        item["pct_parent"] = 100 * item["estimated_cpu_s"] / parent_cpu if parent_cpu else 0
        item["pct_rt_unit"] = 100 * item["estimated_cpu_s"] / root_cpu
        for key in ("_raw", "_estimated", "_fractions"):
            item.pop(key)
        for child in item["children"]:
            finalize(child, item["estimated_cpu_s"])
        if "residual" in item:
            item["residual"]["pct_parent"] = 100 * item["residual"]["estimated_cpu_s"] / item["estimated_cpu_s"]
            item["residual"]["pct_rt_unit"] = 100 * item["residual"]["estimated_cpu_s"] / root_cpu
            error = item["estimated_cpu_s"] - sum(c["estimated_cpu_s"] for c in item["children"]) - item["residual"]["estimated_cpu_s"]
            if abs(error) > 1e-9:
                raise ValueError(f"estimated closure failed: {item['key']}")

    finalize(tree, root_cpu)
    result = dict(schema=1, production_behavior_changed=False,
        owners=owner_count, input_host_sha256=hashlib.sha256(Path(host_path).read_bytes()).hexdigest(),
        method="One observer; owner-wise raw containment and identical sampling fractions; reported per-owner expansion; explicit residuals",
        tree=tree, owner_edge_checks=checks, checks_passed=True,
        offer_caller_totals_cpu_s={name:sum(rows[C, name, o]["estimated_cpu_ns"] for o in range(owner_count)) / 1e9
                                   for name in ("direct_offers", "queue_offers")},
        limits=["CPU seconds are summed across owners, not elapsed seconds or simulated latency",
                "producer result preparation/try_accept remains inside Node/Instance/Primitive/Complex/native-return scopes",
                "local Private139 ACK work is inside Private139; external response/ACK work is not separately attributed here",
                "legacy response_writeback is not a complete Generation-2 ACK timer",
                "global/shared offer counters combine direct and queued callers",
                "residual is measured parent-minus-children, not proof of idle or dispensable work",
                "periodic samples have phase bias and observer overhead; no confidence interval or speedup claim"])
    if detailed:
        result["detail_observer"] = True
        result["limits"].remove("local Private139 ACK work is inside Private139; external response/ACK work is not separately attributed here")
        result["limits"].extend([
            "ACK offer scopes are nested in L1D backend; response scopes remain separate from the RT-unit root",
            "native acceptance can nest within common apply; its standalone inclusive time must not be added again",
            "producer scopes measure helper attempts including backpressure, not unique successful accepts",
            "call-minus-body is a frame/return/observer-boundary estimate, not a pure stack-probe measurement",
        ])
        result["detail_counters"] = {}
        for name in sorted({name for kind, name, owner in rows if kind == D}):
            values = [rows[D, name, owner] for owner in range(owner_count)]
            result["detail_counters"][name] = dict(
                estimated_cpu_s=sum(v["estimated_cpu_ns"] for v in values) / 1e9,
                sampled_calls=sum(v["calls"] for v in values),
                minimum_sampled_calls_per_owner=min(v["calls"] for v in values),
                by_owner=[{k: v[k] for k in ("id", "calls", "cpu_ns", "estimated_cpu_ns", "logical_cycles", "scope_samples")} for v in values])
        result["unattached_inclusive_details"] = []
        for key, label in [
            ("native_accept", "Native resubmit 接受：可嵌套于公共 apply 或 Primitive"),
            ("context_ack_handler", "后续 response 路径的 Context ACK handler"),
            ("pds_ack_handler", "后续 response 路径的 PDS ACK handler"),
        ]:
            detail = evaluate(node(key, label, ref(D, key)))
            finalize(detail, root_cpu)
            detail["sampled_calls"] = sum(rows[D, key, o]["calls"] for o in range(owner_count))
            result["unattached_inclusive_details"].append(detail)
    if activity_path:
        activity = parse_activity(activity_path)
        if set(activity["owners"]) != set(range(owner_count)):
            raise ValueError("activity/host owner set mismatch")
        result["separate_activity_observer"] = dict(
            input_sha256=hashlib.sha256(Path(activity_path).read_bytes()).hexdigest(),
            estimated=activity["estimated"], checks_passed=activity["checks_passed"],
            raw_advance_estimated_cpu_s=sum(r["advance"]["inclusive_ns"] * r["advance"]["opportunities"] / r["advance"]["samples"] for r in activity["owners"].values()) / 1e9,
            merge_into_host_tree=False, limits=activity["limits"])
    return result


def markdown(result):
    lines = ["| 层级 / 阶段 | 累计 CPU 秒 | 占父阶段 | 占 RT 调用 |",
             "| --- | ---: | ---: | ---: |"]

    def visit(item, depth):
        lines.append(f"| {'　' * depth}{item['label']} | {item['estimated_cpu_s']:.3f} | {item['pct_parent']:.2f}% | {item['pct_rt_unit']:.2f}% |")
        for child in item["children"]:
            visit(child, depth + 1)
        if "residual" in item:
            r = item["residual"]
            lines.append(f"| {'　' * (depth + 1)}余项：{r['label']} | {r['estimated_cpu_s']:.3f} | {r['pct_parent']:.2f}% | {r['pct_rt_unit']:.2f}% |")

    visit(result["tree"], 0)
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host_log", type=Path)
    parser.add_argument("--activity-log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    report = build(args.host_log, args.activity_log)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                      sort_keys=True) + "\n")
    if args.table:
        args.table.write_text(markdown(report))
    print(json.dumps(dict(checks_passed=report["checks_passed"], owners=report["owners"],
                         owner_edge_checks=len(report["owner_edge_checks"]),
                         rt_unit_estimated_cpu_s=report["tree"]["estimated_cpu_s"])))
