#!/usr/bin/env python3
import os,subprocess,tempfile
from pathlib import Path
P=Path(__file__).resolve().parent
cases=[({},['0','0','1']),({'VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT':'0'},['0','0','1']),({'VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT':'1'},['1','0','1']),({'VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT':'true'},['1','0','1']),({'VULKAN_SIM_RTCORE_V05_EXECUTION_POLICY':'functional_fast','PTX_SIM_MODE_FUNC':'1','VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT':'1'},['0','1','0']),({'VULKAN_SIM_RTCORE_V05_EXECUTION_POLICY':'functional_fast','PTX_SIM_MODE_FUNC':'1','VULKAN_SIM_RTCORE_LEGACY_DIFFERENTIAL_AUDIT':'1','VULKAN_SIM_RTCORE_V05_FUNCTIONAL_DETAILED_OBSERVATION':'1'},['1','1','1'])]
with tempfile.TemporaryDirectory() as tmp:
 for opt in ['-O0','-O3']:
  exe=Path(tmp)/'test'
  subprocess.run(['g++','-std=c++11',opt,'-fsanitize=address,undefined','-fno-omit-frame-pointer','-I'+str(P.parents[1]/'src/cuda-sim'),str(P/'test.cc'),'-o',str(exe)],check=True)
  for extra,expected in cases:
   env={k:v for k,v in os.environ.items() if not k.startswith('VULKAN_SIM_RTCORE_') and k!='PTX_SIM_MODE_FUNC'};env.update(extra)
   subprocess.run([str(exe)]+expected,env=env,check=True)
print('PASS: 6 policy combinations at O0/O3 with ASan/UBSan; timing/functional execution policy unchanged')
