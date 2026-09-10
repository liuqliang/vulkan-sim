# Continuation-megakernel foundation tests

Run from the Vulkan-Sim worktree root (assertions must remain enabled):

```sh
mkdir -p .build/continuation-megakernel
cc -std=c11 -Wall -Wextra -Werror -Isrc \
  tests/continuation_megakernel/test_mode_c.c \
  -o .build/continuation-megakernel/test_mode_c
.build/continuation-megakernel/test_mode_c
g++ -std=c++11 -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer -g -Isrc \
  tests/continuation_megakernel/test_foundation.cc \
  -o .build/continuation-megakernel/test_foundation
.build/continuation-megakernel/test_foundation
```

Coverage: isolated immutable kernel contracts; C mode interface; explicit
little-endian private139, complete Context regions, checkpoint, frame footer,
SIMT image and compiler layout metadata codecs; relative-reference and address
overflow; semantic POST_DOMINATOR export/import with CALL and RETURN records,
serialized-only `continue_pc` redirection and atomic invalid-image rejection;
64B-bounded per-physical-warp CF auxiliary protocol, ordered CONTROL transfer
and its shared 32B/cycle read/write port (a full 32-lane operation takes four
cycles); invalid-field nonmutation; all 64 handoff slots; both
RT-completion/SM-unbind orders; single-port retry and slot reuse.
It also covers the finite 64-row dispatch table, 32 RT headers, 256 paired
request entries, one-lane-per-cycle loader/arrival aggregation, grouped
private139 bank ports with two-cycle read returns, two-cycle pipelined
handoff/dispatch reads with independent 1R+1W table service,
128-register-granule interval allocation, and dynamic
componentwise-max recovery protection including a dirty rescan.

These are component tests, **not detached execution or timing evidence**. The
handoff table's publication/resource booleans are test inputs, not native ACKs.
Its inspection accessors are test-only; production reads must use the modeled
tagged request/return interfaces. Compiler lowering,
native resource release/bootstrap,
memory completion and resource protection remain integration work. The live
`simt_stack` now calls the same semantic adapter. The four parsed CF families
are routed as one warp-level operation through a dedicated SM-side execution
unit and one shared 32B/cycle control port. Helper PC/mask advancement is kept
separate from the frozen user SIMT image, BEGIN.SAVE is drain-gated, and
RESTORE imports atomically before replacing per-lane PCs. The full build checks
this integration; this standalone suite still tests only its reusable protocol
and codec components. Compiler-generated save/restore and physical detach are
not yet evidence supplied by this suite.

Mesa dispatch uses the currently bound ray-tracing pipeline and the additive
`gpgpusim_vkCmdTraceRaysKHR_with_execution_mode` API carries independently
checked requested and compiled modes. Continuation artifact lowering is still
explicitly rejected until the native save/release path is connected.
