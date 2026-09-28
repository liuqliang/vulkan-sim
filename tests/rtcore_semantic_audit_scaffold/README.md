# RTCore semantic-audit scaffold

`run.sh` builds the same observer call sites twice.  The ordinary build uses
`RTCORE_SEMANTIC_AUDIT=0`; audit symbols and output must be absent even when an
audit runtime variable is set.  The audit build uses
`RTCORE_SEMANTIC_AUDIT=1` and emits four sparse lifetime events plus one final
certificate.  Fine-grained request/response and publication pairs are checked
online and are not printed in boundary mode.

The scaffold is passive verification code.  It is not a functional freshness,
scheduling, allocation, or progress mechanism.
