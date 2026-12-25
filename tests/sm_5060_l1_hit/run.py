#!/usr/bin/env python3
"""Replay scalar u64 and v2.u32 on the same 16-hit/16-miss and fully resident sectors."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--workspace', type=Path, required=True)
ap.add_argument('--sim-root', type=Path, required=True)
ap.add_argument('--dso', type=Path, required=True)
ap.add_argument('--output', type=Path, required=True)
ap.add_argument('--cuda', type=Path, default=Path('/usr/local/cuda-11.8'))
ap.add_argument('--ccbin', default='/usr/bin/g++-11')
args = ap.parse_args()
workspace, dso, output = (p.resolve() for p in (args.workspace, args.dso, args.output))
output.mkdir(parents=True, exist_ok=False)
if workspace.name == 'Simulator':
    workspace = workspace.parents[1] if workspace.parent.name == 'code' else workspace.parent
assets = workspace / 'code/Simulator'
if not assets.is_dir():
    assets = workspace / 'Simulator' if (workspace / 'Simulator').is_dir() else workspace
embree = Path(os.environ.get('EMBREE_DIR', assets / 'embree-3.13.4.x86_64.linux'))
audits = workspace / 'experiments/ISPASS'
if not audits.is_dir():
    audits = workspace / 'Experiments/ISPASS'
ref = audits / 'ispass-cache-profile-refresh-20261112/current'
env = dict(os.environ, **json.loads((ref / 'metadata.json').read_text())['environment'])
env.update(GPGPUSIM_ROOT=str(args.sim_root.resolve()), CUDA_INSTALL_PATH=str(args.cuda),
           PATH=str(args.cuda/'bin')+':'+os.environ['PATH'],
           LD_LIBRARY_PATH=str(dso.parent)+':'+str(embree / 'lib'),
           VULKAN_SIM_SM_5060_L1_HIT_CANDIDATE='1', VULKAN_SIM_SM_5060_L1_HIT_TRACE='1',
           VULKAN_SIM_TEST_ORDINARY_LSU_ORDER='1', VULKAN_SIM_SM_5060_L1_BUFFERED_CANDIDATE='1',
           OMP_NUM_THREADS='1')
exe = output / 'width_policy'
source = Path(__file__).with_name('width_policy.cu')
subprocess.run([args.cuda/'bin/nvcc','-ccbin',args.ccbin,'-std=c++14','-O2','-arch=compute_75',
                '-code=sm_75,compute_75','--cudart','shared','-o',exe,source],check=True)
linked = subprocess.check_output(['ldd',exe],env=env,text=True)
assert dso.samefile(re.search(r'libcudart.so.11.0 => (\S+)', linked)[1])
rows = []
for gate in (0,1):
    for kind, policy in enumerate(('ca','cs','nc','cg','ca.v2.u32')):
        work = output/f'{gate}-{kind}'; work.mkdir()
        shutil.copy2(ref/'calibrated/gpgpusim.config',work)
        for config in (audits/'ispass-5060-calibration-20261104/config').glob('*.icnt'):
            shutil.copy2(config,work)
        with (work/'run.log').open('w') as f:
            subprocess.run([exe,str(kind)],cwd=work,env=dict(env,VULKAN_SIM_SM_5060_L1_WIDE_CANDIDATE=str(gate)),
                           stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
        log = (work/'run.log').read_text()
        assert f'U64_POLICY_OK {kind}' in log
        hits = re.findall(r'SM5060_L1_HIT sid=(\d+) uid=(\d+) .*?cycle=(\d+) due=(\d+)',log)
        returned = re.findall(r'SM5060_L1_RETURN sid=(\d+) uid=(\d+) cycle=(\d+)',log)
        assert sorted((sid,uid,due) for sid,uid,_,due in hits)==sorted(returned)
        # The first scalar load is cold. The next accesses alternate old and
        # fresh lines. Only the final scalar .ca can qualify for wide service.
        assert len(hits)==(1 if gate and kind==0 else 0),(gate,policy,hits)
        by_pc=defaultdict(Counter)
        for status,pc in re.findall(r'ORDINARY_LSU_ORDER sid=\d+ uid=\d+ address=\S+ bytes=32 write=0 '
                                    r'kind=0 cycle=\d+ phase=cache status=(\d+) inst=\d+ pc=(\S+) warp=0',log):
            by_pc[pc][status]+=1
        if kind in (0,4):
            assert list(by_pc.values())==[{'2':32},{'0':16,'2':16},{'0':32}],(gate,policy,by_pc)
        rows.append(dict(wide_gate=gate,policy=policy,hot_instructions=len(hits),sector_status=by_pc))
(output/'results.json').write_text(json.dumps(dict(rows=rows,dso_sha256=hashlib.file_digest(dso.open('rb'),'sha256').hexdigest()),indent=2)+'\n')
print('10/10 scalar, vector and cache-policy cases passed')
