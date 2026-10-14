# Preparation child-environment probe

This is an explicitly preloaded, test-only observer; it is not a Simulator
feature or a production launcher. See
`doc/startup_prepare_investigation_experiment_20261014.md` for the experiment.

Build and check without preloading the Simulator itself:

```sh
gcc -Wall -Wextra -Werror -O2 -fPIC -shared system_probe.c \
  -o system_probe.so -ldl -pthread
STARTUP_CHILD_MODE=off LD_PRELOAD="$PWD/system_probe.so" python3 fixture.py
STARTUP_CHILD_MODE=strip LD_PRELOAD="$PWD/system_probe.so" python3 fixture.py
```

Both modes forward the real libc `system()`. `off` forwards the exact command;
`strip` prefixes only `python3 .../generate_rt_ptxinfo.py ...`, `mkdir -p ...`
and `rm -rf ...` with the shell builtin `unset LD_PRELOAD;`. Unlisted commands
and `system(NULL)` are unchanged. The parent environment is never modified.
The first shell still loads the preloaded libraries before executing `unset`.
The whitelist is for the frozen experiment, not a general command parser.

Set `STARTUP_SYSTEM_LOG` to an absolute path for an append-only TSV, with fields:
PID, TID, category, stripped, monotonic start/end, self CPU delta, caller thread
CPU delta, child CPU delta, child minor/major faults, return status, command.
Commands must contain no tabs/newlines for this diagnostic format; the frozen
preparation commands satisfy that condition. Validate records before analysis.

Self CPU includes other threads executing while `system()` waits. It is not
the caller's CPU or an additional wall phase. Nested process records overlap
ancestor child rusage, so aggregate only the renderer's records. The experiment
checks that renderer call intervals do not overlap. These fields are Simulator
measurement/validation metadata; no hardware resource, carrier or tag is added.

The fixture verifies parent/child environment separation, forwarding of an
unlisted command and `system(NULL)`, and encoded exit status preservation.
It does not replace the complete shader, PMU, image and timing-model oracle.
