# Context480 command and owner-range migration

Run `bash tests/context480_runtime_migration/run.sh` from the Simulator root.
The component test uses ASan, UBSan and checked STL containers.

Coverage:

- Context commands carry the lane pointer directly; lane/warp indexing uses
  the existing 64-byte prefix and 480-byte lane stride, including adjacent
  warp allocations whose bases are not all 128-byte aligned.
- Context-only owner registration contains one Context range per active lane.
  There is no second handoff allocation, range, stride or publication coverage.
  Publish, bind and release restore the final live-range inventory to zero.
- Read-only owner preflight resolves the live Context identity and rejects a
  different lane, without allocating a memory transaction.
- Historical packed handoff words exist only as a C++ validation projection.
  The tests check stage-dependent C/E/T selection, preserved packed SBT bounds
  and C0 return-effect decoding. This array is not a serialized memory ABI.

The lifecycle regression also arms a shader round and drives actual C0 store
preflight, LSU preaccept, acceptance and completion. A vector hit-payload store
cannot release the round; both lanes must complete their final 4-byte control
stores, then the publication fence may release and nonzero-generation resubmit
validation succeeds. Duplicate completion and a tagged C1 store are rejected.

The `functional_only` oracle explicitly has no timing model. It writes C/E/T
shadow state and reads a Context-derived return projection. The native backend
must instead use real timed B/C0 requests and Result Commit publication; these
component checks do not establish native rendering correctness. Full rendering
and RTL integration are verified by the parent implementation task.

The initial-publication regression checks B inverse/payload stores while the
owner is provisional, the external `stores_done`/scoreboard release guard, and
rejection of the same B writes after live binding. Context-only publication
requires the generated Global publication fence before RT_TRAVERSE;
a later CTA fence alone does not satisfy this contract. Begin/commit/validate
cannot bind a Context-only owner while the initial fence is still armed. Its real LSU stores are not converted to handoff transactions.
