# Bounded fault close/drain fixture

Run `bash tests/rtcore_fault_drain/run.sh` from the Simulator repository. Both
O0 and O3 use ASan/UBSan, checked STL and strict warnings. The fixture uses the
same read frontend, 16-block Memory write buffer, one-entry Private payload
register and completion bit tracker as the default-off backend components.

Three hundred deterministic histories cover 128/1/3 read records and 16/1/2
write slots, receiver refusal, shuffled late responses and ACKs, full capacity,
stable data after source reuse, partial sector acceptance and next-edge reuse.
Each Memory block has four real capture/completion bits. Failed dispatch work
has an additional **never-issued** action, which is never captured or ACKed.
Report acceptance and drain are independent; the driver discards failed
software control state only after all accepted responsibilities have drained.
No ordinary success publication or RT_RELEASE is used to report failure.

`close_fixture.h` and its owner inventories are test-only M/V state. Packets,
deterministic fault injection and simulated response deadlines are also test
carriers; they do not define a new hardware packet, identity, tag, fault
transport or reset latency. The test's healthy dispatch exercises independent
component progress, not system-level fault isolation. The actual Simulator
runtime still uses its existing fail-fast scope. Candidate section 4.1 permits
this bounded fixture and requires that distinction; these results cannot close
the full runtime transport/isolation gap or qualify S08 by themselves.
