# RTCore semantic-audit scaffold

`run.sh` builds the same observer call sites twice.  The ordinary build uses
`RTCORE_SEMANTIC_AUDIT=0`; audit symbols and output must be absent even when an
audit runtime variable is set.  The audit build uses
`RTCORE_SEMANTIC_AUDIT=1` and executes two closed lifetimes, including immediate
legal reuse.  It emits sparse lifetime events, a certificate at each quiescent
retirement, and one `rtcore_foundation_closure_v1` summary after the workload.
Fine-grained request/response, holder and publication pairs are checked online
and are not printed in boundary mode.  The same workload checks all five
foundation restore-edge fingerprints while executing the production public
input codec, typed Instance enter/parent-restore operators, continuation
resubmit lifecycle, and a second Instance enter.  It also checks a capacity
rejection that leaves the allocator unchanged.

The scaffold is passive verification code.  It is not a functional freshness,
scheduling, allocation, or progress mechanism.
