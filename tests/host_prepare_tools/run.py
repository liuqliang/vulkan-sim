#!/usr/bin/env python3
"""Exercise the production spawn helper, including args, failure and EINTR."""
import ctypes
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[2]
header = root / "src/host_prepare_tools.h"
mesa_header = root.parent / "mesa-vulkan-sim/src/gallium/frontends/lavapipe/host_prepare_tools.h"
assert header.read_bytes() == mesa_header.read_bytes()
with tempfile.TemporaryDirectory(prefix="prepare fixture ") as tmp:
    work = Path(tmp)
    shim = work / "shim.c"
    shim.write_text('#include "host_prepare_tools.h"\n'
                    'int probe(char *const args[]) { return vsim_run_prepare_tool(args); }\n')
    library = work / "probe.so"
    subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC",
                    "-shared", "-I", str(header.parent), str(shim), "-o", str(library)], check=True)
    lib = ctypes.CDLL(str(library), use_errno=True)
    lib.probe.argtypes = [ctypes.POINTER(ctypes.c_char_p)]
    lib.probe.restype = ctypes.c_int

    def call(args):
        array = (ctypes.c_char_p * (len(args) + 1))(
            *(os.fsencode(a) for a in args), None)
        return lib.probe(array)

    script = work / "child with spaces.py"
    script.write_text("import json,os,sys,time\n"
                      "from pathlib import Path\n"
                      "time.sleep(float(sys.argv[3]))\n"
                      "Path(sys.argv[1]).write_text(json.dumps(dict(arg=sys.argv[2], "
                      "preload=os.environ.get('LD_PRELOAD'), keep=os.environ.get('PREPARE_FIXTURE_KEEP'), "
                      "path=os.environ.get('PATH'), libs=os.environ.get('LD_LIBRARY_PATH'))))\n")
    before = dict(os.environ)
    os.environ.update(LD_PRELOAD="should-not-reach-children.so", PREPARE_FIXTURE_KEEP="retained",
                      LD_LIBRARY_PATH="/fixture libraries with spaces")
    expected = dict(os.environ)
    argument = "literal space; $not_a_shell `not_a_command` 'quoted'"

    def child(index, pause="0"):
        output = work / f"output {index}.json"
        assert call(["python3", script, output, argument, pause]) == 0
        d = json.loads(output.read_text())
        assert d == dict(arg=argument, preload=None, keep="retained",
                         path=expected["PATH"], libs=expected["LD_LIBRARY_PATH"])

    try:
        child(0)
        assert call([sys.executable, "-c", "raise SystemExit(7)"]) == 7 * 256
        assert call([sys.executable, "-c", "import os,signal;os.kill(os.getpid(),signal.SIGTERM)"]) == signal.SIGTERM
        ctypes.set_errno(0)
        assert call(["/no/such/prepare-tool"]) == -1 and ctypes.get_errno() == errno.ENOENT
        signal.signal(signal.SIGALRM, lambda *_: None)
        signal.siginterrupt(signal.SIGALRM, True)
        signal.setitimer(signal.ITIMER_REAL, .02)
        child(1, ".1")
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(child, range(2, 10)))
        assert dict(os.environ) == expected
        try:
            os.waitpid(-1, os.WNOHANG)
            raise AssertionError("unreaped child")
        except ChildProcessError:
            pass
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        os.environ.clear()
        os.environ.update(before)
print(json.dumps(dict(production_helper=True, c_and_cpp_header=True,
    clean_child_environment=True, unchanged_parent=True, literal_argv=True,
    exit_and_signal_status=True, spawn_failure=True, interrupted_wait=True,
    concurrent_calls=True, no_unreaped_children=True)))
