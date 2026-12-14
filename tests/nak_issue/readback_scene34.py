"""Read both storage images from the single-frame RayTracer on the RTX 5060."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path, help='directory containing RayTracer, assets/ and capture_inputs.so')
    parser.add_argument('probe', type=Path, help='compiled capture_rt_images.so')
    parser.add_argument('output', type=Path, help='new capture directory')
    parser.add_argument('--width', type=int, default=8)
    parser.add_argument('--height', type=int, default=8)
    parser.add_argument('--scene', type=int, default=34)
    parser.add_argument('--shader-type', type=int, default=29)
    parser.add_argument('--shadow-rays', type=int, default=16)
    args = parser.parse_args()
    if min(args.width, args.height, args.shadow_rays) < 1:
        parser.error('dimensions and shadow-ray count must be positive')
    bundle, probe, out = args.bundle.resolve(strict=True), args.probe.resolve(strict=True), args.output.resolve()
    renderer = bundle / 'RayTracer'
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,compute_cap',
                                   '--format=csv,noheader'], text=True).strip()
    if not gpu.startswith('NVIDIA GeForce RTX 5060,'):
        raise ValueError(f'unexpected GPU {gpu}')
    out.mkdir(parents=True, exist_ok=False)
    (out / 'bin').mkdir()
    (out / 'modules').mkdir()
    (out / 'assets').symlink_to(bundle / 'assets', target_is_directory=True)
    env = os.environ.copy()
    for key in ('PTX_SIM_USE_PTX_FILE', 'VK_ICD_FILENAMES', 'VK_INSTANCE_LAYERS', 'VK_LAYER_PATH'):
        env.pop(key, None)
    env.update(VK_DRIVER_FILES='/usr/share/vulkan/icd.d/nvidia_icd.json',
               LD_PRELOAD=f'{probe}:{bundle / "capture_inputs.so"}', RT_INPUT_DIR=str(out / 'modules'),
               RT_READBACK_DIR=str(out), RT_READBACK_WIDTH=str(args.width), RT_READBACK_HEIGHT=str(args.height))
    options = ['--scene', str(args.scene), '--width', str(args.width), '--height', str(args.height), '--samples', '1', '--max-samples', '1',
               '--shader-type', str(args.shader_type), '--shadowrays', str(args.shadow_rays)]
    with (out / 'render.log').open('w') as log:
        rc = subprocess.run([renderer, *options], cwd=out / 'bin', env=env, stdout=log, stderr=log).returncode
    (out / 'run.json').write_text(json.dumps(dict(exit_code=rc, gpu=gpu, args=options,
        renderer_sha256=hashlib.sha256(renderer.read_bytes()).hexdigest()), indent=2) + '\n')
    planes = [out / f'binding-{i}.rgba32f' for i in (1, 2)]
    if rc or any(not p.is_file() or p.stat().st_size != args.width * args.height * 16 for p in planes):
        raise SystemExit(f'Scene {args.scene} readback failed ({rc}), see {out / "render.log"}')


if __name__ == '__main__':
    main()
