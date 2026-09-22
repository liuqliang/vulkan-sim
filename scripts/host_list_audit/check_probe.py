#!/usr/bin/env python3
"""Check change classification, SM separation, gaps, grants and timer separation."""
from pathlib import Path
import subprocess,tempfile,os,json
source=r'''
#include "audit.h"
struct Key {unsigned owner_hw_sid,request_identity,request_generation,producer_operation_seq;};
struct Item{Key first;unsigned second;};
int main(){Item a={{0,10,1,1},2},b={{0,11,1,1},3};
 for(unsigned c=1;c<=6;c++){
  host_list_audit::Probe p(0,"test",c);host_list_audit::Vector<Item*> v(&p);v.reserve(2);
  if(c!=6){if(c==3)b.second=4;v.push_back(c==4?&b:&a);v.push_back(c==4?&a:&b);}
  p.phase(nullptr);p.observe(v,[](Item* i){return host_list_audit::Record{{i->first.owner_hw_sid,i->first.request_identity,i->first.request_generation,i->first.producer_operation_seq,i->second,0,0,0,0,0,0,0}};});
  p.phase("sort");std::sort(v.begin(),v.end(),[](Item*a,Item*b){return a->second<b->second;});p.phase(nullptr);p.ordered(v);if(c==1)p.grant();
 }
 for(unsigned c:{2u,4u}){host_list_audit::Probe p(1,"test",c);host_list_audit::Vector<Item*> v(&p);v.push_back(&a);p.phase(nullptr);p.observe(v,[](Item*i){return host_list_audit::Record{{1,10,1,1,0,0,0,0,0,0,0,0}};});p.ordered(v);}
}
'''
with tempfile.TemporaryDirectory() as t:
 p=Path(t);(p/'probe.cc').write_text(source);subprocess.run(['g++','-std=c++11','-O2','-I',str(Path(__file__).resolve().parent),str(p/'probe.cc'),'-o',str(p/'probe')],check=True)
 for mode in ['off','counts','timing']:
  out=p/(mode+'.json');env=dict(os.environ,VULKAN_SIM_HOST_LIST_AUDIT=mode,VULKAN_SIM_HOST_LIST_AUDIT_OUTPUT=str(out));subprocess.run([str(p/'probe')],env=env,check=True)
  if mode=='off':assert not out.exists();continue
  d=json.loads(out.read_text());s=d['lists'][0]
  if mode=='counts':
   assert (s['calls'],s['nonempty'],s['same_members'],s['same_inputs'],s['same_member_new_keys'],s['same_order'],s['grants'],s['grant_cycles'],s['same_inputs_no_grant'])==(6,5,4,1,1,4,1,1,1),s
   assert s['allocs']==6 and s['frees']==6 and not s['timers'];assert d['lists'][1]['pairs']==0
  else:assert s['timers']['priority']['samples'] if 'priority' in s['timers'] else s['timers']['sort']['samples']==1
print('Probe fixture PASS: identity/key/order changes, gaps, separate SMs, grants, allocation/free, off/counts/timing')
