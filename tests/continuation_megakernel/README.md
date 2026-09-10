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
overflow; invalid-field nonmutation; all 64 handoff slots; both
RT-completion/SM-unbind orders; single-port retry and slot reuse.

These are component tests, **not detached execution or timing evidence**. The
handoff table's publication/resource booleans are test inputs, not native ACKs.
Its inspection accessor does not model read-port costs. Compiler lowering,
native resource release/bootstrap,
memory completion and resource protection remain integration work.

The existing Mesa dispatch still uses the resident entry. The additive
`gpgpusim_vkCmdTraceRaysKHR_with_execution_mode` API carries requested and
compiled modes; actual compiler artifact tagging/selection is not connected.
Continuation launch is explicitly rejected until the native path is connected.
