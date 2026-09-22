#!/usr/bin/env python3
"""Inject diagnostic-only list probes into a clean benchmark checkout, never the working tree."""
from pathlib import Path
import argparse,shutil,subprocess
p=argparse.ArgumentParser();p.add_argument('checkout',type=Path);a=p.parse_args();root=a.checkout.resolve()
assert root != Path(__file__).resolve().parents[2], 'Use a separate clean benchmark checkout'
f=root/'src/cuda-sim/vulkan_ray_tracing.cc';s=f.read_text();assert 'host_list_audit.h' not in s
start=s.index('static bool rtcore_v05_step_private139_live_service(')
# Only the five specifically audited local vectors are instrumented.
items=[('writes','atomic_write_iterator','pending.private139_write_atomic_tag = tag;', 'left->second.private139_write_queue_cycle','left->second.owner','write'),('frontiers','atomic_frontier_iterator','operation.private139_frontier_attempt = attempt;', 'left->second.private139_frontier_queue_cycle',None,None),('pauses','atomic_pause_iterator','pending.atomic_attempt = attempt;','left->second.queue_cycle',None,None),('returned_targets','returned_target_iterator',None,'0',None,None),('waiting','pending_iterator','pending.atomic_read_attempt = attempt;','left->second.reservation.reservation_age','left->second.reservation.owner','exec')]
for name,typ,grant,age,owner,policy in items:
 decl=f'std::vector<{typ}> {name};';pos=s.index(decl,start)
 repl=f'host_list_audit::Probe audit_{name}(owner_hw_sid, "{name}", service_cycle);\n    host_list_audit::Vector<{typ}> {name}(&audit_{name});'
 s=s[:pos]+s[pos:].replace(decl,repl,1)
 pos=s.index(repl,start)+len(repl)
 if policy:
  x=s.index(f'const rtcore_v05_private139_stage_policy_kind {policy}_policy',pos)
  s=s[:x]+f'audit_{name}.phase("priority");\n    '+s[x:]
 if name=='returned_targets':
  x=s.index('for (std::vector<returned_target_iterator>::const_iterator active',pos)
 else:x=s.index(f'std::sort({name}.begin()',pos)
 fields=f'''host_list_audit::Record row = {{{{left->first.owner_hw_sid, left->first.request_identity, left->first.request_generation, left->first.producer_operation_seq, {age}, 0, 0, 0, 0, 0, 0, 0}}}};'''
 if policy:
  fields+=f'''\n        row[6]={policy}_policy;
        if ({policy}_policy != RTCORE_V05_PRIVATE139_STAGE_INHERIT) {{
          rtcore::v05::request_control::owner_key_v1 key = {{}};
          if(!rtcore_v05_owner_key_from_private_owner({owner}, &key))std::abort();
          row[5]=key.request_control_index;
          if ({policy}_policy == RTCORE_V05_PRIVATE139_STAGE_RR) row[7]={policy}_cursor;
          if ({policy}_policy == RTCORE_V05_PRIVATE139_STAGE_OLDEST_WARP || {policy}_policy == RTCORE_V05_PRIVATE139_STAGE_FEWEST_REMAINING) {{
            const auto &p={policy}_priorities[key.request_control_index];row[8]=p.primary;row[9]=p.secondary;row[10]=p.tertiary;row[11]=p.valid;
          }}
        }}'''
 observe=f'''audit_{name}.phase(nullptr);
    audit_{name}.observe({name}, [&](const {typ} &left) {{
        {fields}
        return row;
    }});
    '''
 if name=='returned_targets':observe+=f'audit_{name}.ordered({name});\n    '
 else:observe+=f'audit_{name}.phase("sort");\n    '
 s=s[:x]+observe+s[x:]
 if name!='returned_targets':
  x=s.index(f'std::sort({name}.begin()',pos);end=s.index('});',x)+3
  s=s[:end]+f'\n    audit_{name}.phase(nullptr);\n    audit_{name}.ordered({name});'+s[end:]
 if grant:
  x=s.index(grant,pos);s=s[:x]+f'audit_{name}.grant();\n            '+s[x:]
 else:
  x=s.index('const rtcore::v05::private139_atomic_sram::completion_kind',pos)
  s=s[:x]+f'if (issued) audit_{name}.grant();\n            '+s[x:]
s='#include "host_list_audit.h"\nvoid host_list_audit_report() { host_list_audit::registry().report(); }\n'+s
f.write_text(s);shutil.copyfile(Path(__file__).with_name('audit.h'),f.with_name('host_list_audit.h'))
print('Injected five list probes into',root)

g=root/'src/gpgpu-sim/gpu-sim.cc';t=g.read_text();assert t.count('host_sim_profile::report(stdout);')==1
g.write_text('void host_list_audit_report();\n'+t.replace('host_sim_profile::report(stdout);','host_sim_profile::report(stdout);\n  host_list_audit_report();'))
