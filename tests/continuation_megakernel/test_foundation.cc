#include "cuda-sim/rtcore_megakernel_mode.h"
#include "cuda-sim/rtcore_continuation_codec.h"
#include "cuda-sim/rtcore_continuation_handoff.h"
#include <cassert>
#include <cstdio>
#include <random>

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
  assert(resident.native_launch_status() == LaunchStatus::ok);
  assert(detached.native_launch_status() == LaunchStatus::continuation_native_not_implemented);
  other.seal_default();
  assert(other.configure(1, 1) == LaunchStatus::contract_sealed);
  uint32_t out = 77;
  assert(!rtcore_parse_megakernel_mode(nullptr, &out) && out == 77);
  assert(!rtcore_parse_megakernel_mode("continuation", &out) && out == 77);
  assert(rtcore_parse_megakernel_mode("resident-megakernel", &out) && out == 0);
  assert(rtcore_parse_megakernel_mode("continuation-megakernel", &out) && out == 1);
}

static void codecs() {
  std::mt19937 random(1521);
  for (unsigned mask = 0; mask < 64; ++mask) {
    for (unsigned trial = 0; trial < 16; ++trial) {
      PrivateState s;
      s.as_base = (uint64_t(random()) << 32) | random();
      s.hot_valid = uint8_t(trial & 3);
      s.instance_metadata_base = uint64_t(random()) << 32;
      s.instance_index = random(); s.instance_custom_index = random();
      s.instance_sbt_contribution = random(); s.ray_flags = random();
      s.cull_mask = uint8_t(random()); s.instance_policy = uint8_t(random());
      s.t_min = bits_float(0x80000000); s.current_t_max = 13.25f;
      for (unsigned i = 0; i < 3; ++i) {
        s.origin[i] = float(random() % 100); s.direction[i] = float(i)-1;
        s.inverse_direction[i] = bits_float(0x7fc01000u + i);
      }
      for (unsigned i = 0; i < 6; ++i) {
        s.frontier[i].block_index = random();
        s.frontier[i].near_t_bits = random();
        s.frontier[i].payload_kind = (mask & (1u << i)) ? uint8_t(i%2) : 255;
        s.frontier[i].control = uint8_t(random());
      }
      PrivateImage b, again; PrivateState decoded;
      assert(encode_private(s, uint8_t(mask), &b));
      // Poison inactive entries: decoding must not inspect their payload kind.
      for (unsigned i = 0; i < 6; ++i) if (!(mask & (1u << i))) b[79+10*i+8] = 255;
      assert(decode_private(b, uint8_t(mask), &decoded));
      assert(decoded.as_base == s.as_base && decoded.cull_mask == s.cull_mask);
      assert(float_bits(decoded.t_min) == 0x80000000u);
      assert(float_bits(decoded.inverse_direction[2]) == 0x7fc01002u);
      assert(encode_private(decoded, uint8_t(mask), &again));
      for (unsigned i = 0; i < 6; ++i) if (!(mask & (1u << i))) b[79+10*i+8] = 0;
      assert(b == again);
      PrivateImage unchanged; unchanged.fill(0xcc);
      PrivateImage bad = unchanged; s.hot_valid = 4;
      assert(!encode_private(s, uint8_t(mask), &bad) && bad == unchanged);
    }
  }
  uint32_t block = 91; uint64_t address = 92;
  assert(make_block_reference(0x123400000000ull, 64, 1, &block, &address));
  assert(block == 1 && address == 0x123400000040ull);
  assert(make_block_reference(0, (uint64_t(1)<<38)-64, 0, &block, &address));
  assert(block == 0xffffffffu);
  const auto old_block = block; const auto old_address = address;
  assert(!make_block_reference(0, (uint64_t(1)<<38)-64, 1, &block, &address));
  assert(!make_block_reference(UINT64_MAX-31, 0, 0, &block, &address));
  assert(!make_block_reference(0, 1, 0, &block, &address));
  assert(!make_block_reference(0, 0, 2, &block, &address));
  assert(block == old_block && address == old_address);
  FooterImage footer; FrameView frame;
  assert(encode_footer(96, 3, &footer));
  assert(decode_footer(0x100000000ull, 1024, 160, footer, 4, &frame));
  assert(frame.restored_top == 64 && frame.frame_base == 0x100000040ull);
  assert(!decode_footer(0, 1024, 64, footer, 4, &frame));
  assert(!decode_footer(0, 1024, 160, footer, 3, &frame));
  assert(!decode_footer(UINT64_MAX-32, 1024, 160, footer, 4, &frame));
  assert(!encode_footer(8, 0, &footer));
  assert(lane_context_address(0x100000000ull, 31, &address));
  assert(address == 0x100000000ull+64+31*480);
  assert(!lane_context_address(0, 32, &address));
  ControlRecord r, restored; ControlRecordImage image;
  r.next_pc = 0x200000000ull; r.reconvergence_pc = 0x200000100ull;
  r.lane_mask = 0x80000001; r.control = 2;
  assert(encode_control_record(r, &image) && decode_control_record(image, &restored));
  assert(restored.next_pc == r.next_pc && restored.lane_mask == r.lane_mask);
  r.control = 6; assert(!encode_control_record(r, &image));
  r.control = 0; assert(!encode_control_record(r, &image));
}

static void handoff() {
  using T = HandoffTable;
  for (unsigned order = 0; order < 2; ++order) {
    T t; uint64_t cycle = 0;
    auto tick = [&]() { assert(t.begin_cycle(++cycle)); };
    assert(t.allocate(0, 0x1000, 0x10000, 0) == T::port_busy);
    tick(); assert(t.allocate(0, 0x1000, 0x10000, 0) == T::ok);
    assert(t.allocate(1, 0x8000, 0x20000, 0) == T::port_busy);
    assert(t.begin_cycle(cycle));
    assert(t.allocate(1, 0x8000, 0x20000, 0) == T::port_busy);
    tick(); auto before = *t.row(0);
    assert(t.submit(0, true, T::rt_service, 96, false, true) == T::waiting);
    assert(*t.row(0) == before);
    assert(t.submit(0, true, T::rt_service, 96, true, true) == T::ok);
    tick();
    if (order == 0) {
      assert(t.rt_complete(0, true, true) == T::ok);
      tick(); assert(t.claim(0, true) == T::waiting);
      assert(t.unbind(0) == T::ok);
    } else {
      assert(t.unbind(0) == T::ok);
      // Same-cycle update must retry without dropping the completion.
      assert(t.rt_complete(0, true, true) == T::port_busy);
      tick(); assert(t.rt_complete(0, true, true) == T::ok);
    }
    tick(); assert(t.claim(0, false) == T::waiting);
    assert(t.claim(0, true) == T::ok);
    tick(); assert(t.claim(0, true) == T::bad_state);
    assert(t.started(0) == T::ok);
    tick(); assert(t.restored_top(0, 0, false) == T::waiting);
    assert(t.restored_top(0, 0, true) == T::ok);
    tick(); assert(t.finish(0, true, true) == T::ok);
    tick(); assert(t.recycle(0, true) == T::bad_state);
    assert(t.unbind(0) == T::ok);
    tick(); assert(t.recycle(0, false) == T::waiting);
    assert(t.recycle(0, true) == T::ok);
    tick(); assert(t.allocate(0, 0x8000, 0x20000, 63) == T::ok);
    assert(get64(t.row(0)->data()) == 0x8000);
    tick(); assert(t.submit(0, false, T::callable, 32, true, true) == T::ok);
    assert(T::phase(*t.row(0)) == T::ready);
    tick(); assert(t.rt_complete(0, true, true) == T::bad_state);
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

int main() {
  modes(); codecs(); handoff(); handoff_capacity();
  std::puts("continuation foundation passed: isolated modes,1024 private round trips,"
            " bounds/footer/SIMT, both return orders, finite-port retries");
}
