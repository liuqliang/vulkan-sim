#include <cassert>
#include <cstdio>
#include <random>
#include "cuda-sim/rtcore_continuation_cf_protocol.h"
#include "cuda-sim/rtcore_continuation_codec.h"
#include "cuda-sim/rtcore_continuation_context_codec.h"
#include "cuda-sim/rtcore_continuation_handoff.h"
#include "cuda-sim/rtcore_continuation_resources.h"
#include "cuda-sim/rtcore_continuation_simt_adapter.h"
#include "cuda-sim/rtcore_megakernel_mode.h"

using namespace rtcore::continuation;
using namespace rtcore::megakernel;

static void modes() {
  KernelContract resident, detached, other;
  assert(resident.mode() == RTCORE_RESIDENT_MEGAKERNEL);
  assert(detached.configure(1, 0) == LaunchStatus::artifact_mismatch);
  assert(!detached.sealed());
  assert(detached.configure(2, 2) == LaunchStatus::invalid_mode);
  assert(detached.configure(1, 1) == LaunchStatus::ok);
  assert(detached.configure(0, 0) == LaunchStatus::contract_sealed);
  assert(resident.mode() == 0 && other.mode() == 0 && detached.mode() == 1);
  other.seal_default();
  assert(other.configure(1, 1) == LaunchStatus::contract_sealed);
  uint32_t out = 77;
  assert(!rtcore_parse_megakernel_mode(nullptr, &out) && out == 77);
  assert(!rtcore_parse_megakernel_mode("continuation", &out) && out == 77);
  assert(rtcore_parse_megakernel_mode("resident-megakernel", &out) && out == 0);
  assert(rtcore_parse_megakernel_mode("continuation-megakernel", &out) &&
         out == 1);
}

static void codecs() {
  std::mt19937 random(1521);
  for (unsigned mask = 0; mask < 64; ++mask) {
    for (unsigned trial = 0; trial < 16; ++trial) {
      PrivateState s;
      s.as_base = (uint64_t(random()) << 32) | random();
      s.hot_valid = uint8_t(trial & 3);
      s.instance_metadata_base = uint64_t(random()) << 32;
      s.instance_index = random();
      s.instance_custom_index = random();
      s.instance_sbt_contribution = random();
      s.ray_flags = random();
      s.cull_mask = uint8_t(random());
      s.instance_policy = uint8_t(random());
      s.t_min = bits_float(0x80000000);
      s.current_t_max = 13.25f;
      for (unsigned i = 0; i < 3; ++i) {
        s.origin[i] = float(random() % 100);
        s.direction[i] = float(i) - 1;
        s.inverse_direction[i] = bits_float(0x7fc01000u + i);
      }
      for (unsigned i = 0; i < 6; ++i) {
        s.frontier[i].block_index = random();
        s.frontier[i].near_t_bits = random();
        s.frontier[i].payload_kind = (mask & (1u << i)) ? uint8_t(i % 2) : 255;
        s.frontier[i].control = uint8_t(random());
      }
      PrivateImage b, again;
      PrivateState decoded;
      assert(encode_private(s, uint8_t(mask), &b));
      // Poison inactive entries: decoding must not inspect their payload kind.
      for (unsigned i = 0; i < 6; ++i)
        if (!(mask & (1u << i))) b[79 + 10 * i + 8] = 255;
      assert(decode_private(b, uint8_t(mask), &decoded));
      assert(decoded.as_base == s.as_base && decoded.cull_mask == s.cull_mask);
      assert(float_bits(decoded.t_min) == 0x80000000u);
      assert(float_bits(decoded.inverse_direction[2]) == 0x7fc01002u);
      assert(encode_private(decoded, uint8_t(mask), &again));
      for (unsigned i = 0; i < 6; ++i)
        if (!(mask & (1u << i))) b[79 + 10 * i + 8] = 0;
      assert(b == again);
      PrivateImage unchanged;
      unchanged.fill(0xcc);
      PrivateImage bad = unchanged;
      s.hot_valid = 4;
      assert(!encode_private(s, uint8_t(mask), &bad) && bad == unchanged);
    }
  }
  uint32_t block = 91;
  uint64_t address = 92;
  assert(make_block_reference(0x123400000000ull, 64, 1, &block, &address));
  assert(block == 1 && address == 0x123400000040ull);
  assert(
      make_block_reference(0, (uint64_t(1) << 38) - 64, 0, &block, &address));
  assert(block == 0xffffffffu);
  const auto old_block = block;
  const auto old_address = address;
  assert(
      !make_block_reference(0, (uint64_t(1) << 38) - 64, 1, &block, &address));
  assert(!make_block_reference(UINT64_MAX - 31, 0, 0, &block, &address));
  assert(!make_block_reference(0, 1, 0, &block, &address));
  assert(!make_block_reference(0, 0, 2, &block, &address));
  assert(block == old_block && address == old_address);
  FooterImage footer;
  FrameView frame;
  assert(encode_footer(96, 3, &footer));
  assert(decode_footer(0x100000000ull, 1024, 160, footer, 4, &frame));
  assert(frame.restored_top == 64 && frame.frame_base == 0x100000040ull);
  assert(!decode_footer(0, 1024, 64, footer, 4, &frame));
  assert(!decode_footer(0, 1024, 160, footer, 3, &frame));
  assert(!decode_footer(UINT64_MAX - 32, 1024, 160, footer, 4, &frame));
  assert(!encode_footer(8, 0, &footer));
  assert(lane_context_address(0x100000000ull, 31, &address));
  assert(address == 0x100000000ull + 64 + 31 * 480);
  assert(!lane_context_address(0, 32, &address));
  ControlRecord r, restored;
  ControlRecordImage image;
  r.next_pc = 0x200000000ull;
  r.reconvergence_pc = 0x200000100ull;
  r.lane_mask = 0x80000001;
  r.control = 2;
  assert(encode_control_record(r, &image) &&
         decode_control_record(image, &restored));
  assert(restored.next_pc == r.next_pc && restored.lane_mask == r.lane_mask);
  r.control = 6;
  assert(!encode_control_record(r, &image));
  r.control = 0;
  assert(!encode_control_record(r, &image));
}

static void handoff() {
  using T = HandoffTable;
  for (unsigned order = 0; order < 2; ++order) {
    T t;
    uint64_t cycle = 0;
    auto tick = [&]() { assert(t.begin_cycle(++cycle)); };
    assert(t.allocate(0, 0x1000, 0x10000, 0) == T::port_busy);
    tick();
    assert(t.allocate(0, 0x1000, 0x10000, 0) == T::ok);
    assert(t.allocate(1, 0x8000, 0x20000, 0) == T::port_busy);
    assert(t.begin_cycle(cycle));
    assert(t.allocate(1, 0x8000, 0x20000, 0) == T::port_busy);
    tick();
    auto before = *t.row(0);
    assert(t.issue_read(0, 0x20 + order) == T::ok);
    assert(t.submit(0, true, T::rt_service, 96, false, true) == T::waiting);
    assert(*t.row(0) == before);
    // Independent 1R+1W ports permit the accepted transition in the same
    // cycle as the descriptor snapshot.
    assert(t.submit(0, true, T::rt_service, 96, true, true) == T::ok);
    tick();
    T::Row read_row;
    assert(t.take_read(0x20 + order, &read_row) == T::waiting);
    if (order == 0) {
      assert(t.rt_complete(0, true, true) == T::ok);
      tick();
      assert(t.take_read(0x20 + order, &read_row) == T::ok);
      assert(T::phase(read_row) == T::sm);
      assert(t.claim(0, true) == T::waiting);
      assert(t.unbind(0) == T::ok);
    } else {
      assert(t.unbind(0) == T::ok);
      // Same-cycle update must retry without dropping the completion.
      assert(t.rt_complete(0, true, true) == T::port_busy);
      tick();
      assert(t.take_read(0x20 + order, &read_row) == T::ok);
      assert(T::phase(read_row) == T::sm);
      assert(t.rt_complete(0, true, true) == T::ok);
    }
    tick();
    assert(t.claim(0, false) == T::waiting);
    assert(t.claim(0, true) == T::ok);
    tick();
    assert(t.claim(0, true) == T::bad_state);
    assert(t.started(0) == T::ok);
    tick();
    assert(t.restored_top(0, 0, false) == T::waiting);
    assert(t.restored_top(0, 0, true) == T::ok);
    tick();
    assert(t.finish(0, true, true) == T::ok);
    tick();
    assert(t.recycle(0, true) == T::bad_state);
    assert(t.unbind(0) == T::ok);
    tick();
    assert(t.recycle(0, false) == T::waiting);
    assert(t.recycle(0, true) == T::ok);
    tick();
    assert(t.allocate(0, 0x8000, 0x20000, 63) == T::ok);
    assert(get64(t.row(0)->data()) == 0x8000);
    tick();
    assert(t.submit(0, false, T::callable, 32, true, true) == T::ok);
    assert(T::phase(*t.row(0)) == T::ready);
    tick();
    assert(t.rt_complete(0, true, true) == T::bad_state);
  }
}

static void handoff_capacity() {
  using T = HandoffTable;
  T t;
  assert(t.row(64) == nullptr);
  for (unsigned slot = 0; slot < 64; ++slot) {
    assert(t.begin_cycle(slot));
    assert(t.allocate(slot, 0x10000ull + slot * 0x4000ull,
                      0x1000000ull + slot * 0x10000ull, slot) == T::ok);
  }
  assert(t.begin_cycle(64));
  assert(!t.begin_cycle(63));
  assert(t.allocate(64, 0x1000, 0x10000, 0) == T::bad_slot);
  for (unsigned slot = 0; slot < 64; ++slot) {
    const auto before = *t.row(slot);
    assert(t.allocate(slot, 0x1000, 0x10000, 0) == T::bad_state);
    assert(*t.row(slot) == before);
    assert(get64(before.data()) == 0x10000ull + slot * 0x4000ull);
  }
}

static void final_reenter_handoff() {
  using T = HandoffTable;
  T t;
  assert(t.begin_cycle(1));
  assert(t.allocate(7, 0x1000, 0x10000, 3) == T::ok);
  assert(t.begin_cycle(2));
  assert(t.submit(7, true, T::final_reenter, 64, true, true) == T::bad_input);
  assert(t.submit(7, false, T::final_reenter, 64, false, true) == T::waiting);
  assert(t.submit(7, false, T::final_reenter, 64, true, true) == T::ok);
  const T::Row *row = t.row(7);
  assert(row != nullptr && T::phase(*row) == T::ready);
  assert(((T::control(*row) >> 3) & 7) == T::final_reenter);
  assert(t.begin_cycle(3));
  assert(t.claim(7, true) == T::waiting);  // Old SM binding still owns it.
  assert(t.unbind(7) == T::ok);
  assert(t.begin_cycle(4));
  assert(t.claim(7, true) == T::ok);
  assert(t.begin_cycle(5));
  assert(t.started(7) == T::ok);
}

static void finite_resources() {
  DispatchTable dispatch;
  DispatchTable::Row row;
  // The first assembled kernel entry may legitimately have PC zero.
  assert(dispatch.register_loading(0, 1, 0, 0x2000, 16, 32, 0, 96) ==
         DispatchTable::port_busy);
  assert(dispatch.begin_cycle(1));
  assert(dispatch.register_loading(0, 1, 0, 0x2000, 16, 32, 0, 96) ==
         DispatchTable::ok);
  assert(dispatch.register_loading(1, 2, 0x1000, 0x2000, 16, 32, 0, 96) ==
         DispatchTable::port_busy);
  assert(dispatch.issue_read(0, 0x10) == DispatchTable::ok);
  assert(dispatch.take_read(0x10, &row) == DispatchTable::waiting);
  assert(dispatch.issue_read(0, 0x11) == DispatchTable::port_busy);
  assert(dispatch.begin_cycle(2));
  assert(dispatch.publish(0) == DispatchTable::ok);
  assert(dispatch.take_read(0x10, &row) == DispatchTable::waiting);
  assert(dispatch.acquire_task(0) == DispatchTable::port_busy);
  assert(dispatch.begin_cycle(3));
  assert(dispatch.take_read(0x10, &row) == DispatchTable::ok);
  assert(DispatchTable::state(row) == DispatchTable::loading);
  assert(dispatch.acquire_task(0) == DispatchTable::ok);
  assert(dispatch.begin_cycle(4));
  assert(dispatch.acquire_reader(0) == DispatchTable::ok);
  assert(dispatch.begin_cycle(5));
  assert(dispatch.begin_retire(0) == DispatchTable::ok);
  assert(dispatch.begin_cycle(6));
  assert(dispatch.acquire_task(0) == DispatchTable::bad_state);
  assert(dispatch.recycle(0) == DispatchTable::waiting);
  assert(dispatch.release_task(0) == DispatchTable::ok);
  assert(dispatch.begin_cycle(7));
  assert(dispatch.release_reader(0) == DispatchTable::ok);
  assert(dispatch.begin_cycle(8));
  assert(dispatch.recycle(0) == DispatchTable::ok);

  RtAdmissionPool admission;
  unsigned header = 99;
  assert(admission.allocate_header(3, RtAdmissionPool::new_trace, 0x5,
                                   &header) == RtAdmissionPool::port_busy);
  assert(admission.begin_cycle(0));
  assert(admission.allocate_header(3, RtAdmissionPool::new_trace, 0x5,
                                   &header) == RtAdmissionPool::ok);
  assert(header < 32);
  unsigned request0 = 999, request1 = 999;
  assert(admission.load_one(&request0) == RtAdmissionPool::ok);
  assert(admission.load_one(&request1) == RtAdmissionPool::port_busy);
  assert(admission.begin_cycle(1));
  assert(admission.load_one(&request1) == RtAdmissionPool::ok);
  assert(admission.active_requests() == 2);
  assert(admission.publish_request(request0, false) == RtAdmissionPool::ok);
  assert(admission.publish_request(request1, true) == RtAdmissionPool::ok);
  unsigned arrived_header = 99;
  assert(admission.aggregate_one(&arrived_header) == RtAdmissionPool::ok);
  assert(admission.aggregate_one(&arrived_header) == RtAdmissionPool::port_busy);
  assert(admission.begin_cycle(2));
  assert(admission.aggregate_one(&arrived_header) == RtAdmissionPool::ok);
  assert(arrived_header == header && admission.return_ready(header));
  assert(admission.header(header)->terminal_mask != 0);
  assert(admission.publish_return(header) == RtAdmissionPool::ok);
  assert(admission.recycle_header(header) == RtAdmissionPool::ok);
  assert(admission.active_headers() == 0 && admission.active_requests() == 0);

  PrivateStateStore private_store;
  std::array<uint8_t, 60> input{}, mask{}, output{};
  input.fill(0xa5);
  mask.fill(1);
  assert(private_store.write(1, PrivateStateStore::ray, 0, input.data(),
                             mask.data(), input.size()) ==
         PrivateStateStore::ok);
  assert(private_store.issue_read(1, PrivateStateStore::ray, 4, 1) ==
         PrivateStateStore::port_busy);
  assert(private_store.issue_read(1, PrivateStateStore::ray, 1, 1) ==
         PrivateStateStore::ok);
  assert(private_store.take_read(2, 1, output.data(), output.size()) ==
         PrivateStateStore::waiting);
  assert(private_store.take_read(3, 1, output.data(), output.size()) ==
         PrivateStateStore::ok);
  assert(private_store.issue_read(3, PrivateStateStore::ray, 0, 2) ==
         PrivateStateStore::ok);
  assert(private_store.take_read(5, 2, output.data(), output.size()) ==
         PrivateStateStore::ok);
  assert(output[0] == 0xa5 && output[kRayBytes - 1] == 0xa5);
  mask.fill(0);
  mask[7] = 1;
  input[7] = 0x5a;
  assert(private_store.write(3, PrivateStateStore::frontier, 7,
                             input.data(), mask.data(), input.size()) ==
         PrivateStateStore::ok);
  assert((*private_store.peek(7))[kFrontierOffset + 7] == 0x5a);

  RegisterIntervalAllocator rf(2048);
  RegisterIntervalAllocator::Allocation a, b, c;
  assert(rf.allocate(1, 12, &a) == RegisterIntervalAllocator::ok);
  assert(a.base == 0 && a.length == 384);
  assert(rf.allocate(2, 20, &b) == RegisterIntervalAllocator::ok);
  assert(b.base == 384 && b.length == 640);
  assert(rf.release(1) == RegisterIntervalAllocator::ok);
  assert(rf.allocate(3, 16, &c) == RegisterIntervalAllocator::ok);
  assert(c.base == 1024 && c.length == 512);
  assert(rf.total_free() == 896 && rf.largest_free_interval() == 512);

  RecoveryProtection protection;
  RecoveryProtection::Demand low, high, middle;
  low.registers_per_lane = 12;
  low.simt_entries = 4;
  high.registers_per_lane = 48;
  high.simt_entries = 20;
  high.shared_bytes = 256;
  middle.registers_per_lane = 24;
  middle.simt_entries = 8;
  assert(protection.add_or_update(0, low) == RecoveryProtection::ok);
  assert(protection.add_or_update(1, high) == RecoveryProtection::ok);
  assert(protection.protected_demand().registers_per_lane == 48);
  assert(protection.remove(1) == RecoveryProtection::ok);
  for (uint64_t cycle = 1; cycle <= 16; ++cycle) {
    assert(protection.begin_cycle(cycle));
    assert(protection.service_scan() == RecoveryProtection::ok);
    assert(protection.begin_cycle(cycle));
    assert(protection.service_scan() == RecoveryProtection::port_busy);
  }
  // An increase during a downward scan is protected immediately and makes
  // the first scan stale.
  assert(protection.add_or_update(2, middle) == RecoveryProtection::ok);
  for (uint64_t cycle = 17; protection.scanning(); ++cycle) {
    assert(protection.begin_cycle(cycle));
    assert(protection.service_scan() == RecoveryProtection::ok);
  }
  assert(protection.protected_demand().registers_per_lane == 24);
  assert(protection.protected_demand().simt_entries == 8);
}

static void context_codecs() {
  ContextImage context;
  context.fill(0xa5);
  ContextRoot root, root2;
  root.launch_linear_base = 0x100000000ull;
  root.member_mask = 0x80ffffffu;
  root.permanent_done_mask = 0x80000001u;
  root.object_base = 0x200000000ull;
  root.object_capacity = 65536;
  root.fault_code = 17;
  RootImage ri, ri2;
  assert(encode_root(root, &ri));
  assert(decode_root(ri, &root2));
  assert(encode_root(root2, &ri2) && ri == ri2);
  assert(put_context_root(&context, ri));
  ContextCall call, call2;
  call.call_kind = 1;
  call.dispatch_phase = 1;
  call.call_mask = 0xf0f0;
  call.terminal_mask = 0x1010;
  call.shader_done_mask = 0x1010;
  call.object_layer = 3;
  call.round_mask = 0x4040;
  CallImage ci, ci2;
  assert(encode_call(call, &ci));
  assert(decode_call(ci, &call2));
  assert(encode_call(call2, &ci2) && ci == ci2);
  assert(call2.call_mask == 0xf0f0 && call2.round_mask == 0x4040);
  ContextCall invalid_progress = call;
  invalid_progress.shader_done_mask = 0x2020;
  assert(!encode_call(invalid_progress, &ci2));
  invalid_progress = call;
  invalid_progress.dispatch_phase = 2;
  assert(!encode_call(invalid_progress, &ci2));
  invalid_progress.terminal_mask = invalid_progress.call_mask;
  assert(encode_call(invalid_progress, &ci2));
  assert(put_context_call(&context, ci));
  for (unsigned lane = 0; lane < 32; ++lane) {
    LaneSoftware sw, sw2;
    sw.callable_data_base = 0x300000000ull + lane * 32;
    sw.callable_data_bytes = 16;
    sw.callable_record_index = lane;
    sw.trace_depth = lane;
    sw.callable_depth = uint16_t(31 - lane);
    LaneSoftwareImage si, si2;
    assert(encode_lane_software(sw, &si) && decode_lane_software(si, &sw2));
    assert(encode_lane_software(sw2, &si2) && si == si2);
    assert(put_context_region(&context, lane, kLaneSoftware, si));
    InputB in, in2;
    in.tlas_base = 0x400000000ull;
    in.payload_base = 0x500000000ull + lane * 64;
    in.payload_bytes = 32;
    in.root_block_index = lane;
    in.cull_mask = uint8_t(lane);
    in.origin[0] = bits_float(0x80000000u);
    in.direction[2] = bits_float(0x7fc01234u);
    InputImage ii, ii2;
    assert(encode_input(in, &ii) && decode_input(ii, &in2));
    assert(encode_input(in2, &ii2) && ii == ii2);
    assert(put_context_region(&context, lane, kLaneInput, ii));
    CommittedC hit, hit2;
    hit.valid_fields = 7;
    hit.hit_kind = lane;
    hit.hit_t_bits = 0x3f800000u + lane;
    hit.instance_metadata_base = 0x600000000ull + lane * 8;
    hit.attributes[15] = uint8_t(lane);
    hit.geometry_type = uint8_t(lane & 1u);
    hit.attribute_word_count = 4;
    hit.attribute_location = 1;
    hit.attribute_format = uint8_t(1 + (lane & 1u));
    hit.policy_flags = 0x100u + lane;
    CommittedImage hi, hi2;
    assert(encode_committed(hit, &hi) && decode_committed(hi, &hit2));
    assert(encode_committed(hit2, &hi2) && hi == hi2);
    assert(put_context_region(&context, lane, kLaneCommitted, hi));
    CheckpointT checkpoint;
    checkpoint.resume_kind = 1;
    checkpoint.active_as_base = 0x400000000ull;
    CheckpointImage ti;
    assert(encode_checkpoint(checkpoint, &ti));
    assert(put_context_region(&context, lane, kLaneCheckpoint, ti));
    EventE event, event2;
    event.event_kind = lane % 6 + 1;
    event.valid_fields = 31;
    event.candidate_t_bits = lane;
    event.instance_metadata_base = 0x700000000ull + lane * 8;
    event.attributes[0] = uint8_t(lane);
    EventImage ei, ei2;
    assert(encode_event(event, &ei) && decode_event(ei, &event2));
    assert(encode_event(event2, &ei2) && ei == ei2);
    assert(put_context_region(&context, lane, kLaneEvent, ei));
    ReturnR ret, ret2;
    ret.valid_fields = 7;
    ret.current_t_max_bits = lane;
    ReturnImage rti, rti2;
    assert(encode_return(ret, &rti) && decode_return(rti, &ret2));
    assert(encode_return(ret2, &rti2) && rti == rti2);
    assert(put_context_region(&context, lane, kLaneReturn, rti));
  }
  assert(context[0] == 0 && context[31] == 0 && context[32] == 1);
  LaneSoftwareImage last;
  assert(get_context_region(context, 31, kLaneSoftware, &last));
  LaneSoftware decoded;
  assert(decode_lane_software(last, &decoded) && decoded.trace_depth == 31);
  assert(!get_context_region(context, 32, kLaneSoftware, &last));
  RootImage read_root;
  CallImage read_call;
  assert(get_context_root(context, &read_root) && read_root == ri);
  assert(get_context_call(context, &read_call) && read_call == ci);

  RootImage bad_root = ri;
  put32(bad_root.data() + 12, ~root.member_mask);
  ContextRoot unchanged = root2;
  assert(!decode_root(bad_root, &unchanged));
  CallImage bad_call = ci;
  bad_call[2] = 1;
  assert(!decode_call(bad_call, &call2));
  bad_call = ci;
  put32(bad_call.data() + 20, 0x1);
  assert(!decode_call(bad_call, &call2));
  InputImage bad_input{};
  InputB invalid_input;
  assert(!decode_input(bad_input, &invalid_input));
  CommittedC inactive;
  inactive.valid_fields = 0;
  inactive.hit_kind = 99;
  inactive.attributes.fill(0xee);
  CommittedImage clean;
  assert(encode_committed(inactive, &clean));
  assert(bytes_zero(clean.data() + 4, 52));
}

static void checkpoint_codecs() {
  for (unsigned count = 0; count <= 6; ++count)
    for (unsigned top = 0; top < 6; ++top) {
      if (!count && top) continue;
      CheckpointT t, t2;
      t.stack_count = uint8_t(count);
      t.stack_top = uint8_t(top);
      t.entry_valid_mask = expected_frontier_mask(t.stack_count, t.stack_top);
      t.state_flags = 8 | 16 | 32 | 128;
      t.resume_kind = uint8_t(1 + (top & 1));
      t.selected_slot_class = uint8_t(1 + (top % 4));
      t.active_as_base = 0x100000000ull;
      t.instance_metadata_base = 0x200000000ull;
      t.primitive_leaf_base = 0x300000000ull;
      t.primitive_remaining_mask = 0x55aa;
      for (unsigned i = 0; i < 6; ++i) {
        t.frontier[i].payload_kind = uint8_t(i & 1);
        t.frontier[i].block_index = i;
      }
      t.selected_entry.payload_kind = 1;
      t.pending_parent_entry.payload_kind = 0;
      CheckpointImage image, again;
      assert(encode_checkpoint(t, &image));
      for (unsigned i = 0; i < 6; ++i)
        if (!(t.entry_valid_mask & (1u << i))) image[88 + 10 * i + 8] = 255;
      assert(decode_checkpoint(image, &t2));
      assert(encode_checkpoint(t2, &again));
      for (unsigned i = 0; i < 6; ++i)
        if (!(t.entry_valid_mask & (1u << i))) image[88 + 10 * i + 8] = 0;
      assert(image == again);
    }
  CheckpointT bad;
  bad.entry_valid_mask = 1;
  CheckpointImage unchanged;
  unchanged.fill(0xa5);
  CheckpointImage before = unchanged;
  assert(!encode_checkpoint(bad, &unchanged) && unchanged == before);
  bad = CheckpointT();
  bad.state_flags = 8;
  bad.selected_slot_class = 0;
  assert(!encode_checkpoint(bad, &unchanged));
}

static void simt_image_codec() {
  SimtHeader h, h2;
  h.entry_count = 5;
  h.saved_live_mask = 0xff00ff00;
  h.saved_call_mask = 0x0f000f00;
  SimtHeaderImage header;
  assert(encode_simt_header(h, 8, &header) &&
         decode_simt_header(header, 8, &h2));
  uint32_t valid = 0, reserved = 0;
  assert(simt_image_sizes(5, 8, &valid, &reserved));
  assert(valid == 136 && reserved == 224);
  std::array<uint8_t, 224> image{};
  std::copy(header.begin(), header.end(), image.begin());
  for (uint32_t i = 0; i < 5; ++i) {
    ControlRecord r;
    r.next_pc = 0x1000 + 8 * i;
    r.lane_mask = 1u << i;
    r.control = (i & 1) ? 2 : 0;
    r.reconvergence_pc = (i & 1) ? 0x2000 + 8 * i : 0;
    assert(encode_simt_record_at(r, i, 5, image.data(), image.size()));
  }
  for (uint32_t i = 0; i < 5; ++i) {
    ControlRecord r;
    assert(decode_simt_record_at(image.data(), valid, i, 5, &r));
    assert(r.next_pc == 0x1000 + 8 * i && r.lane_mask == (1u << i));
  }
  assert(!encode_simt_record_at(ControlRecord(), 5, 5, image.data(),
                                image.size()));
  header[12] = 1;
  assert(!decode_simt_header(header, 8, &h2));
  h.entry_count = 9;
  assert(!encode_simt_header(h, 8, &header));
  assert(!simt_image_sizes(0, 8, &valid, &reserved));
}

static void postdominator_adapter() {
  const uint64_t code_base = 0x1000, code_bytes = 0x1000;
  PostDominatorState state;
  state.saved_live_mask = 0x0000ffff;
  state.saved_call_mask = 0x0000000f;
  PostDominatorEntry entry;
  entry.next_pc = 0x1100;
  entry.lane_mask = 0x0000ffff;
  state.entries.push_back(entry);
  entry.next_pc = 0x1200;
  entry.reconvergence_pc = 0x1500;
  entry.lane_mask = 0x0000ffff;
  entry.call_boundary = true;
  entry.reconvergence = POSTDOM_RECONVERGENCE_ADDRESS;
  state.entries.push_back(entry);
  entry.next_pc = 0x1300;
  entry.reconvergence_pc = 0;
  entry.lane_mask = state.saved_call_mask;
  entry.call_boundary = false;
  entry.reconvergence = POSTDOM_RECONVERGENCE_RETURN;
  state.entries.push_back(entry);

  std::array<uint8_t, 224> image;
  image.fill(0xcc);
  uint32_t valid = 17;
  assert(export_postdominator_control(state, 0x1800, code_base, code_bytes, 8,
                                      image.data(), image.size(), &valid));
  assert(valid == 16 + 3 * 24);
  // Saving redirects only the serialized current path.
  assert(state.entries.back().next_pc == 0x1300);
  ControlRecord top;
  assert(decode_simt_record_at(image.data(), valid, 2, 3, &top));
  assert(top.next_pc == 0x1800 && top.control == 4);

  PostDominatorState restored;
  restored.saved_live_mask = 0xdeadbeef;
  assert(import_postdominator_control(image.data(), valid, code_base,
                                      code_bytes, 8, 0x00ffffff, &restored));
  assert(restored.saved_live_mask == state.saved_live_mask);
  assert(restored.saved_call_mask == state.saved_call_mask);
  assert(restored.entries.size() == 3);
  assert(restored.entries[1].call_boundary);
  assert(restored.entries[1].reconvergence == POSTDOM_RECONVERGENCE_ADDRESS);
  assert(restored.entries[1].reconvergence_pc == 0x1500);
  assert(restored.entries[2].reconvergence == POSTDOM_RECONVERGENCE_RETURN);
  assert(restored.entries[2].next_pc == 0x1800);

  const PostDominatorState unchanged = restored;
  image[16 + 20] |= 0x80;
  assert(!import_postdominator_control(image.data(), valid, code_base,
                                       code_bytes, 8, 0x00ffffff, &restored));
  assert(restored.saved_live_mask == unchanged.saved_live_mask &&
         restored.entries.size() == unchanged.entries.size() &&
         restored.entries.back().next_pc == unchanged.entries.back().next_pc);
  image[16 + 20] &= ~0x80;
  assert(!import_postdominator_control(image.data(), valid, code_base,
                                       code_bytes, 8, 0x000000ff, &restored));

  std::array<uint8_t, 224> untouched;
  untouched.fill(0xa5);
  const std::array<uint8_t, 224> before = untouched;
  valid = 17;
  state.saved_call_mask = 0x3;
  assert(!export_postdominator_control(state, 0x1800, code_base, code_bytes, 8,
                                       untouched.data(), untouched.size(),
                                       &valid));
  assert(untouched == before && valid == 17);
  state.saved_call_mask = 0xf;
  state.entries[0].next_pc = 0x2000;
  assert(!export_postdominator_control(state, 0x1800, code_base, code_bytes, 8,
                                       untouched.data(), untouched.size(),
                                       &valid));
  assert(untouched == before && valid == 17);
}

static void cf_protocol() {
  uint32_t valid_control = 0, layout_control = 0, actual_frame = 0;
  assert(compact_simt_frame_sizes(2, 32, 6752, &valid_control,
                                  &layout_control, &actual_frame));
  assert(valid_control == 64 && layout_control == 64 &&
         actual_frame == 6016);
  assert(compact_simt_frame_sizes(32, 32, 6752, &valid_control,
                                  &layout_control, &actual_frame));
  assert(valid_control == 784 && layout_control == 800 &&
         actual_frame == 6752);
  assert(!compact_simt_frame_sizes(33, 32, 6752, &valid_control,
                                   &layout_control, &actual_frame));

  CfProtocol protocol;
  CfControlPort port;
  uint64_t cycle = 0;
  assert(protocol.mode() == CfProtocol::idle);
  assert(protocol.activate_initial_user() == CfProtocol::ok);
  assert(protocol.activate_initial_user() == CfProtocol::bad_state);

  CfProtocol::BeginSave save;
  save.frame_base = 0x10000;
  save.frame_bytes = 1024;
  save.new_top = 2048;
  save.continue_pc = 0x20000;
  save.live_mask = 0xffff;
  save.call_mask = 0xf;
  save.entry_count = 6;
  save.record_bound = 8;
  assert(protocol.begin_save(save, false, true) == CfProtocol::waiting);
  assert(protocol.mode() == CfProtocol::user);
  assert(protocol.begin_save(save, true, false) == CfProtocol::waiting);
  assert(protocol.begin_save(save, true, true) == CfProtocol::ok);
  assert(protocol.user_control_frozen() && protocol.helper_uses_all_lanes());
  assert(protocol.valid_control_words() == 40);
  uint32_t meta = 0;
  assert(protocol.read_meta(CfProtocol::meta_entry_count, &meta) ==
             CfProtocol::ok &&
         meta == 6);
  assert(protocol.read_meta(CfProtocol::meta_saved_call_mask, &meta) ==
             CfProtocol::ok &&
         meta == 0xf);
  assert(protocol.read_meta(CfProtocol::meta_frame_base_low, &meta) ==
             CfProtocol::ok &&
         meta == uint32_t(save.frame_base));
  assert(protocol.read_meta(CfProtocol::meta_frame_base_high, &meta) ==
             CfProtocol::ok &&
         meta == uint32_t(save.frame_base >> 32));
  assert(protocol.read_meta(CfProtocol::meta_pending_top, &meta) ==
             CfProtocol::ok &&
         meta == save.new_top);

  assert(protocol.start_control_read(0) == CfProtocol::ok);
  assert(protocol.start_control_read(0) == CfProtocol::busy);
  assert(port.service(++cycle, &protocol) == CfProtocol::waiting);
  assert(port.service(cycle, &protocol) == CfProtocol::busy);
  assert(port.service(cycle - 1, &protocol) == CfProtocol::invalid);
  for (unsigned grant = 0; grant < 2; ++grant)
    assert(port.service(++cycle, &protocol) == CfProtocol::waiting);
  assert(port.service(++cycle, &protocol) == CfProtocol::ok);
  assert(protocol.control_cursor() == 32);
  assert(protocol.start_control_read(0) == CfProtocol::bounds);
  assert(protocol.start_control_read(32) == CfProtocol::ok);
  assert(port.service(++cycle, &protocol) == CfProtocol::ok);
  assert(protocol.control_cursor() == 40);
  assert(!protocol.save_image_complete());
  assert(protocol.predicate_transfer_complete() == CfProtocol::ok);
  assert(protocol.save_image_complete());
  assert(protocol.release_after_accept(false, true) == CfProtocol::waiting);
  assert(protocol.release_after_accept(true, false) == CfProtocol::waiting);
  assert(protocol.release_after_accept(true, true) == CfProtocol::ok);
  assert(protocol.mode() == CfProtocol::idle);

  CfProtocol::BeginRestore restore;
  restore.frame_base = save.frame_base;
  restore.frame_bytes = save.frame_bytes;
  restore.restored_top = 1024;
  restore.live_mask = save.live_mask;
  restore.call_mask = save.call_mask;
  restore.entry_count = save.entry_count;
  restore.record_bound = save.record_bound;
  assert(protocol.begin_restore(restore, false) == CfProtocol::waiting);
  assert(protocol.mode() == CfProtocol::idle);
  assert(protocol.begin_restore(restore, true) == CfProtocol::ok);
  assert(protocol.start_control_read(0) == CfProtocol::bad_state);
  assert(protocol.start_control_write(0) == CfProtocol::ok);
  for (unsigned grant = 0; grant < 3; ++grant)
    assert(port.service(++cycle, &protocol) == CfProtocol::waiting);
  assert(port.service(++cycle, &protocol) == CfProtocol::ok);
  assert(protocol.start_control_write(32) == CfProtocol::ok);
  assert(port.service(++cycle, &protocol) == CfProtocol::ok);
  assert(protocol.predicate_transfer_complete() == CfProtocol::ok);
  assert(protocol.resume(false, true, true) == CfProtocol::waiting);
  assert(protocol.resume(true, false, true) == CfProtocol::waiting);
  assert(protocol.resume(true, true, false) == CfProtocol::waiting);
  assert(protocol.resume(true, true, true) == CfProtocol::ok);
  assert(protocol.mode() == CfProtocol::user);
  assert(protocol.release_user_return() == CfProtocol::ok);
  assert(protocol.mode() == CfProtocol::idle);
  assert(protocol.release_user_return() == CfProtocol::bad_state);

  CfProtocol in_place;
  save.entry_count = 1;
  assert(in_place.activate_initial_user() == CfProtocol::ok);
  assert(in_place.begin_save(save, true, true) == CfProtocol::ok);
  assert(in_place.continue_in_place_after_save(true) ==
         CfProtocol::waiting);
  assert(in_place.start_control_read(0) == CfProtocol::ok);
  assert(port.service(++cycle, &in_place) == CfProtocol::waiting);
  assert(port.service(++cycle, &in_place) == CfProtocol::ok);
  assert(in_place.predicate_transfer_complete() == CfProtocol::ok);
  assert(in_place.continue_in_place_after_save(false) ==
         CfProtocol::waiting);
  assert(in_place.continue_in_place_after_save(true) == CfProtocol::ok);
  assert(in_place.mode() == CfProtocol::idle);
  restore.entry_count = 1;
  assert(in_place.begin_restore(restore, true) == CfProtocol::ok);
  assert(in_place.start_control_write(0) == CfProtocol::ok);
  assert(port.service(++cycle, &in_place) == CfProtocol::waiting);
  assert(port.service(++cycle, &in_place) == CfProtocol::ok);
  assert(in_place.predicate_transfer_complete() == CfProtocol::ok);
  assert(in_place.resume_in_place(true, true, true) == CfProtocol::ok);
  assert(in_place.mode() == CfProtocol::idle);

  protocol.fail();
  assert(protocol.mode() == CfProtocol::fault);
  assert(protocol.activate_initial_user() == CfProtocol::bad_state);

  CfProtocol invalid;
  assert(invalid.activate_initial_user() == CfProtocol::ok);
  save.call_mask = 0x10000;
  assert(invalid.begin_save(save, true, true) == CfProtocol::invalid);
  assert(invalid.mode() == CfProtocol::user);
}

static void layout_codecs() {
  ExecutableBounds bounds;
  bounds.code_base = 0x100000000ull;
  bounds.code_bytes = 0x10000;
  bounds.layout_table_bytes = 4096;
  ResumeEntry entry, entry2;
  entry.reload_pc = bounds.code_base + 0x100;
  entry.continue_pc = bounds.code_base + 0x200;
  entry.layout_offset = 64;
  entry.layout_bytes = 512;
  entry.frame_bytes = 1024;
  entry.simt_record_bound = 8;
  entry.call_kind = 1;
  ResumeEntryImage re, re2;
  assert(encode_resume_entry(entry, bounds, &re));
  assert(decode_resume_entry(re, bounds, &entry2));
  assert(encode_resume_entry(entry2, bounds, &re2) && re == re2);
  re[23] = 1;
  assert(!decode_resume_entry(re, bounds, &entry2));
  entry.reload_pc = bounds.code_base + bounds.code_bytes;
  assert(!encode_resume_entry(entry, bounds, &re));

  LayoutHeader h, h2;
  h.item_count = 2;
  h.mask_rule_count = 3;
  h.items_offset = 32;
  h.rules_offset = 96;
  h.simt_reserved_bytes = 224;
  h.body_end = 768;
  h.parent_call_offset = 224;
  LayoutHeaderImage hi, hi2;
  assert(encode_layout_header(h, 512, 1024, &hi));
  assert(decode_layout_header(hi, 512, 1024, &h2));
  assert(encode_layout_header(h2, 512, 1024, &hi2) && hi == hi2);
  hi[28] = 1;
  assert(!decode_layout_header(hi, 512, 1024, &h2));
  h.rules_offset = 48;
  assert(!encode_layout_header(h, 512, 1024, &hi));

  LayoutItem item, item2;
  item.offset = 256;
  item.element_bytes = 4;
  item.alignment = 4;
  item.source_index = 11;
  item.mask_rule_index = 2;
  item.source_kind = 0;
  item.flags = 1;
  item.restore_index = 12;
  LayoutItemImage li, li2;
  assert(encode_layout_item(item, 3, 768, &li));
  assert(decode_layout_item(li, 3, 768, &item2));
  assert(encode_layout_item(item2, 3, 768, &li2) && li == li2);
  item.flags = 4;
  assert(!encode_layout_item(item, 3, 768, &li));
  item.flags = 1;
  item.offset = 766;
  assert(!encode_layout_item(item, 3, 768, &li));

  std::array<MaskRule, 8> rules;
  rules[0].opcode = 0;
  rules[0].operand_a = 0xffffffffu;
  rules[1].opcode = 1;
  rules[2].opcode = 2;
  rules[3].opcode = 3;
  rules[3].control_type = 1;
  rules[3].pc = 0x1010;
  rules[4].opcode = 4;
  rules[4].operand_a = 1;
  rules[4].operand_b = 3;
  rules[5].opcode = 5;
  rules[5].operand_a = 2;
  rules[5].operand_b = 4;
  rules[6].opcode = 6;
  rules[6].operand_a = 5;
  rules[7].opcode = 7;
  rules[7].operand_a = 128;
  for (uint32_t i = 0; i < rules.size(); ++i) {
    MaskRule decoded;
    MaskRuleImage mi, mi2;
    assert(encode_mask_rule(rules[i], i, 1024, &mi) &&
           decode_mask_rule(mi, i, 1024, &decoded));
    assert(encode_mask_rule(decoded, i, 1024, &mi2) && mi == mi2);
  }
  rules[4].operand_a = 4;
  MaskRuleImage bad;
  assert(!encode_mask_rule(rules[4], 4, 1024, &bad));
  rules[7].operand_a = UINT32_MAX;
  assert(!encode_mask_rule(rules[7], 7, 1024, &bad));
}

int main() {
  modes();
  codecs();
  context_codecs();
  checkpoint_codecs();
  simt_image_codec();
  postdominator_adapter();
  cf_protocol();
  layout_codecs();
  handoff();
  handoff_capacity();
  final_reenter_handoff();
  finite_resources();
  std::puts(
      "continuation foundation passed: isolated modes, private139, full "
      "Context/checkpoint/SIMT/layout codecs, atomic POST_DOMINATOR adapter, "
      "finite CF control port, both return orders, finite-port retries, "
      "dispatch/header/request/private/RF resource bounds");
}
