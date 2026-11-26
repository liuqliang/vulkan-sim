#!/usr/bin/env python3
"""Seed legal held results; execute production drivers under every refusal mask."""
import json,subprocess,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[2]
names=['rtcore_v05_conservation_recorder', 'rtcore_v05_fetch_target_queue', 'rtcore_v05_functional_driver', 'rtcore_v05_functional_primitive_driver', 'rtcore_v05_instance_timing_driver', 'rtcore_v05_node_timing_driver', 'rtcore_v05_primitive_timing_driver', 'rtcore_v05_private139_address_prefetch', 'rtcore_v05_private_frontier_layout', 'rtcore_v05_private_state_139_codec', 'rtcore_v05_private_state_352_codec', 'rtcore_v05_private_state_352_live_bridge', 'rtcore_v05_private_state_384_codec', 'rtcore_v05_request_control', 'rtcore_v05_request_owner_binding', 'rtcore_v05_result_semantic_applier', 'rtcore_v05_short_stack_replay', 'rtcore_v05_short_stack_shared_codec', 'rtcore_v05_stall_attribution', 'rtcore_v05_timing_driver', 'rtcore_v05_typed_blas_decode_context', 'rtcore_v05_typed_diagnostic_collector', 'rtcore_v05_typed_instance_kernel', 'rtcore_v05_typed_node_kernel', 'rtcore_v05_typed_primitive_kernel', 'rtcore_v05_typed_stack_kernel']
with tempfile.TemporaryDirectory(prefix='producer-admission-') as td:
 for mode,flags in [('O0',['-O0']),('O3',['-O3']),('san',['-O1','-fsanitize=address,undefined','-fno-sanitize-recover=all','-fno-omit-frame-pointer','-no-pie'])]:
  for kind in ['node','instance','leaf']:
   exe=Path(td)/(kind+'-'+mode)
   cmd=['g++','-std=c++14','-Wall','-Wextra','-Werror','-ffunction-sections','-fdata-sections','-Wl,--gc-sections',*flags,'-I'+str(root/'src/cuda-sim'),str(Path(__file__).with_name(kind+'.cc')),*[str(root/'src/cuda-sim'/(n+'.cc')) for n in names],'-o',str(exe)]
   subprocess.run(cmd,check=True)
   subprocess.run([str(exe)],check=True)
   print(kind,mode,'PASS',flush=True)
