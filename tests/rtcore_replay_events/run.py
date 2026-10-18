from pathlib import Path
import os,subprocess,tempfile
root=Path(__file__).resolve().parents[2]
with tempfile.TemporaryDirectory(prefix='replay-events-') as td:
 for name,flags in [('O0',['-O0']),('O3',['-O3']),('san',['-O1','-g','-fsanitize=address,undefined','-fno-omit-frame-pointer','-no-pie'])]:
  exe=Path(td)/name
  subprocess.run(['g++','-std=c++11','-pthread',*flags,'-I'+str(root/'src/cuda-sim'),str(Path(__file__).with_name('mailbox.cc')),'-o',str(exe)],check=True)
  subprocess.run([str(exe)],check=True,timeout=30)
  for arg in ['duplicate','missing','range','remove']:
   r=subprocess.run([str(exe),arg],capture_output=True,timeout=30);assert r.returncode!=0 and b'RTCORE_REPLAY_EVENTS_FAULT' in r.stderr
  r=subprocess.run([str(exe),'mode'],env=dict(os.environ,VULKAN_SIM_RTCORE_REPLAY_EVENTS='invalid'),capture_output=True,timeout=30);assert r.returncode!=0 and b'invalid_mode' in r.stderr
  subprocess.run(['g++','-std=c++11',*flags,'-I'+str(root/'src/cuda-sim'),str(Path(__file__).with_name('calendar.cc')),'-o',str(exe)],check=True)
  subprocess.run([str(exe)],check=True,timeout=30)
  print(name,'PASS mailbox and calendar')
