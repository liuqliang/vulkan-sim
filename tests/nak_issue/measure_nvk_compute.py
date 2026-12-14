"""Time the same SPIR-V through stock GB206 Vulkan drivers on the RTX 5060 host."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(values):
    deciles = statistics.quantiles(values, n=10, method='inclusive')
    return dict(n=len(values), p10=deciles[0], median=statistics.median(values), p90=deciles[-1])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('probe', type=Path)
    p.add_argument('spirv', type=Path)
    p.add_argument('output', type=Path, help='new result JSON')
    p.add_argument('--drivers', choices=('nvk','nvidia'), nargs='+', default=['nvk','nvidia'])
    p.add_argument('--nvk-compile-shim', type=Path, help='optional GB206 compile-only device if native NVK is unavailable')
    p.add_argument('--icd-dir', type=Path, default=Path('/usr/share/vulkan/icd.d'))
    args = p.parse_args()
    shader, probe = args.spirv.resolve(strict=True), args.probe.resolve(strict=True)
    if args.output.exists() or len(set(args.drivers)) != len(args.drivers):
        p.error('supply a new result path and unique driver names')
    drivers = list(args.drivers)
    host = dict(node=platform.node(), kernel=platform.release(), machine=platform.machine())
    # nvidia-smi is normally unavailable in the Nouveau boot. PCI sysfs identifies the card in either boot.
    devices = []
    for path in Path('/sys/bus/pci/devices').glob('*'):
        if (path/'vendor').read_text().strip()=='0x10de' and (path/'device').read_text().strip()=='0x2f06':
            devices.append(dict(pci=path.name,driver=(path/'driver').resolve().name))
    if len(devices)!=1:
        raise ValueError(f'expected one physical GB206 RTX 5060, found {devices}')
    host['pci']=devices[0]
    if devices[0]['driver']=='nvidia':
        host['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version,pci.bus_id,compute_cap',
                                             '--format=csv,noheader'],text=True).strip()
    result = dict(host=host, spirv_sha256=digest(shader), probe_sha256=digest(probe), drivers={})
    envs = {}
    for name in drivers:
        icd=args.icd_dir/('nouveau_icd.json' if name=='nvk' else 'nvidia_icd.json')
        env={k:v for k,v in os.environ.items() if k not in ('VK_ICD_FILENAMES','VK_DRIVER_FILES','VK_LAYER_PATH',
             'VK_INSTANCE_LAYERS','LD_PRELOAD','NOUVEAU_CHIPSET','NAK_DEBUG','NVK_DEBUG','MESA_SHADER_CACHE_DIR')}
        env.update(VK_DRIVER_FILES=str(icd), MESA_SHADER_CACHE_DISABLE='true',__GL_SHADER_DISK_CACHE='0')
        visibility=subprocess.run([probe,shader,name,'probe'],capture_output=True,text=True,env=env,timeout=30)
        native = visibility.returncode==0
        row = result['drivers'][name]=dict(icd=str(icd), native_available=native,
            enumeration=(visibility.stdout+visibility.stderr).strip(), gpu_ns=None, pipeline_ns=None)
        compile_env = dict(env)
        if not native:
            if name=='nvk' and args.nvk_compile_shim:
                shim=args.nvk_compile_shim.resolve(strict=True)
                compile_env.update(LD_PRELOAD=str(shim),NOUVEAU_CHIPSET='1b6')
                row['compile_device']='GB206 DRM shim'
                row['shim_sha256']=digest(shim)
            else:
                continue
        else:
            row['compile_device']='physical'
        row['pipeline_samples']=[]
        envs[name]=(env,compile_env)
    rng=random.Random(1439)
    for trial in range(-3,31):
        order=list(envs)
        rng.shuffle(order)
        for name in order:
            run=subprocess.run([probe,shader,name,'compile'],env=envs[name][1],capture_output=True,text=True,timeout=30)
            if run.returncode: raise RuntimeError(run.stdout+run.stderr)
            sample,=(r.split() for r in run.stdout.splitlines() if r.startswith('compile_ns '))
            _,wall,flags,feedback=sample
            assert trial<0 or not int(flags)&2, 'unexpected application pipeline cache hit'
            if trial>=0:
                result['drivers'][name]['pipeline_samples'].append(dict(trial=trial,wall_ns=int(wall),flags=int(flags),
                        feedback_ns=int(feedback) if int(flags)&1 else None))
    for name,(env,_) in envs.items():
        row=result['drivers'][name]
        row['pipeline_ns']=summary([s['wall_ns'] for s in row['pipeline_samples']])
        if not row['native_available']: continue
        run=subprocess.run([probe,shader,name,'dispatch'],capture_output=True,text=True,env=env,timeout=60)
        if run.returncode: raise RuntimeError(run.stdout+run.stderr)
        lines=run.stdout.splitlines()
        row['native_log']=lines
        row['gpu_samples_ns']=[float(s.split()[2]) for s in lines if s.startswith('dispatch_ns ')]
        assert len(row['gpu_samples_ns'])==51 and min(row['gpu_samples_ns'])>0 and 'verified_words 65536' in lines
        row['gpu_ns']=summary(row['gpu_samples_ns'])
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    if not envs:
        raise SystemExit('no usable Vulkan device for the selected drivers')


if __name__=='__main__':
    main()
