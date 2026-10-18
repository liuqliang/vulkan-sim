"""Run this small fixture under the test observer, without Simulator preload."""
import ctypes
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile

libc = ctypes.CDLL(None)
libc.system.argtypes = [ctypes.c_char_p]
libc.system.restype = ctypes.c_int
mode = os.environ["STARTUP_CHILD_MODE"]
assert mode in ("off", "strip")
before = os.environ["LD_PRELOAD"]
assert libc.system(None) != 0
with tempfile.TemporaryDirectory(prefix="startup-system-fixture-") as tmp:
    root = Path(tmp)
    script = root / "generate_rt_ptxinfo.py"
    script.write_text("import os,sys\nfrom pathlib import Path\n"
                      "Path(sys.argv[1]).write_text(os.environ.get('LD_PRELOAD',''))\n")
    child = root / "child-env.txt"
    call = "python3 " + shlex.quote(str(script)) + " " + shlex.quote(str(child))
    assert libc.system(call.encode()) == 0
    assert child.read_text() == (before if mode == "off" else "")
    # A command outside the whitelist stays untouched in both modes.
    generic = root / "generic-env.txt"
    call = "python3 -c " + shlex.quote(
        "import os;from pathlib import Path;Path(" + repr(str(generic)) +
        ").write_text(os.environ.get('LD_PRELOAD',''))")
    assert libc.system(call.encode()) == 0
    assert generic.read_text() == before
    directory = root / "created"
    assert libc.system(("mkdir -p " + shlex.quote(str(directory)) + "; exit 7").encode()) == 7 * 256
    assert directory.is_dir()
    assert libc.system(("rm -rf " + shlex.quote(str(directory))).encode()) == 0
    assert not directory.exists()
    assert os.environ["LD_PRELOAD"] == before
print(json.dumps(dict(mode=mode, null_call=True, child_environment=True,
    parent_environment_unchanged=True, unlisted_command_unchanged=True,
    return_status_preserved=True)))
