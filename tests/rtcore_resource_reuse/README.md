# RTCore request/private resource-reuse test

This native test runs the production request-owner allocator through 257
single-lane admission/release transactions.  The final transaction reuses the
first resident, request-control, and private locator with a newer generation.
It checks that the old binding and old prepared release cannot affect the new
owner, then checks final resource quiescence.

Run from the Vulkan-Sim repository root:

```sh
tests/rtcore_resource_reuse/run.sh
```
