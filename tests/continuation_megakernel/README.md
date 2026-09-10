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

These are component tests, **not detached execution or timing evidence**. The
handoff table's publication/resource booleans are test inputs, not native ACKs.
Its inspection accessor does not model read-port costs. Compiler lowering,
native resource release/bootstrap,
memory completion and resource protection remain integration work. The live
`simt_stack` now calls the same semantic adapter. The tested CF protocol is the
finite state/port contract, not an issue-pipeline hook or compiler-generated
save/restore implementation.
The parser now recognizes `rt_cf_begin`, `rt_cf_read`, `rt_cf_write`, and
`rt_cf_resume` with strict operand counts/classes, but their functional stubs
abort with `native_issue_protocol_not_connected` until that hook exists.

Mesa dispatch uses the currently bound ray-tracing pipeline and the additive
`gpgpusim_vkCmdTraceRaysKHR_with_execution_mode` API carries independently
checked requested and compiled modes. Continuation artifact lowering is still
explicitly rejected until the native save/release path is connected.
