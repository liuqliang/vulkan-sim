# RTcore megakernel execution-mode contract

The legacy launch entry and an omitted mode both select
`resident-megakernel`. A requested mode and its compiled artifact marker must
match before the kernel is admitted. The current main path deliberately
rejects `continuation-megakernel`; it must never alias to resident execution.

Run from the Vulkan-Sim repository root:

```sh
mkdir -p .build/rtcore-execution-mode
cc -std=c11 -Wall -Wextra -Werror -Isrc \
  tests/rtcore_execution_mode/test_mode_c.c \
  -o .build/rtcore-execution-mode/test_mode_c
c++ -std=c++11 -Wall -Wextra -Werror -Isrc \
  tests/rtcore_execution_mode/test_contract.cc \
  -o .build/rtcore-execution-mode/test_contract
.build/rtcore-execution-mode/test_mode_c
.build/rtcore-execution-mode/test_contract
```
