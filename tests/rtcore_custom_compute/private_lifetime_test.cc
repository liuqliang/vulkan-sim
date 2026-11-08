#include "rtcore_v05_private_state_139_codec.h"
#include "rtcore_v05_private139_atomic_sram.h"
#include "rtcore_v05_instance_timing_driver.h"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <memory>

namespace p = rtcore::v05::private_state_139;
namespace a = rtcore::v05::private139_atomic_sram;
namespace f = rtcore::v05::private139_field_contract;
namespace i = rtcore::v05::instance_timing;

int main() {
  auto storage = std::unique_ptr<p::array_v1>(new p::array_v1{});
  storage->control_bindings_enabled = 1;
  storage->prepared_enabled = 1;
  a::model_v1 timing{};
  assert(a::initialize(&timing, 4, 2) == a::kStatusOk);
  const auto advance = [&](uint64_t cycle) {
    if (!timing.cycle_started) assert(a::step(&timing, cycle) == a::kStatusOk);
    while (timing.last_cycle < cycle)
      assert(a::step(&timing, timing.last_cycle + 1) == a::kStatusOk);
  };
  p::image_v1 initial{};
  initial.active_as[1] = 1;
  p::prepared_ray_v1 observed{};
  for (unsigned row = 0; row < 256; ++row) {
    assert(p::install(storage.get(), row, row + 1, 1, initial, 0) == p::kStatusOk);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusPreparationNotReady);
  }
  unsigned paired = 0;
  for (unsigned row = 0; row < 256; ++row) {
    const uint64_t cycle = 1 + row * 8;
    advance(cycle);
    a::write_request_v1 write{};
    write.owner = row + 1; write.private_epoch = 1; write.commit_epoch = 1;
    write.age = row + 1; write.request_index = row; write.operation_seq = 1;
    write.field_masks[p::kGroupRay] = f::kRayAll;
    a::write_tag_v1 wtag{};
    assert(a::issue_write(&timing, write, cycle, &wtag) == a::kStatusOk);
    assert(a::complete_write(&timing, wtag) == a::kStatusNotReady);
    // Same bank is occupied by the real Private write. Companion storage does
    // not create a second grant; a read must use the same original bank service.
    a::read_request_v1 read{};
    read.owner = row + 1; read.private_epoch = 1; read.reservation_id = row + 1;
    read.age = row + 1; read.request_index = row; read.operation_seq = 2;
    read.slot_generation = 1; read.target = 1; read.unit_id = 0; read.attempt = 1;
    read.field_masks[p::kGroupRay] = 7;
    a::read_tag_v1 rtag{};
    assert(a::issue_read(&timing, read, cycle, &rtag) == a::kStatusRequestBusy);
    auto other = read;
    other.request_index = (row + 4) % 256;
    other.owner = other.request_index + 1;
    assert(a::issue_read(&timing, other, cycle, &rtag) == a::kStatusBankConflict);

    p::image_v1 result = initial;
    for (unsigned b = 0; b < 36; ++b) result.ray[b] = row + b;
    p::prepared_ray_v1 prep{};
    for (unsigned b = 0; b < 9; ++b) prep.bytes[b] = row ^ (b * 7);
    const auto before = *storage;
    // Partial ray writes cannot claim paired completion, and rejected writes
    // do not mutate either side. Owner checks remain Simulator validation.
    assert(p::write_group(storage.get(), row, row + 1, 1, p::kGroupRay,
                          result.ray, p::kRayBytes, 3, &prep) == p::kStatusInvalidMask);
    assert(std::memcmp(storage.get(), &before, sizeof(before)) == 0);
    assert(p::write_group(storage.get(), row, row + 1, 2, p::kGroupRay,
                          result.ray, p::kRayBytes, 7, &prep) == p::kStatusOwnerMismatch);
    // Candidate data is applied at the SRAM write edge, independently of
    // the delayed control ACK. A following delta can use the input register.
    assert(p::write_group(storage.get(), row, row + 1, 1, p::kGroupRay,
                          result.ray, p::kRayBytes, f::kRayAll, &prep) == p::kStatusOk);
    advance(cycle + 1);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusOk);
    assert(std::memcmp(&observed, &prep, sizeof(prep)) == 0);
    assert(a::complete_write(&timing, wtag) == a::kStatusNotReady);
    advance(cycle + 2);
    assert(a::complete_write(&timing, wtag) == a::kStatusOk);
    assert(a::complete_write(&timing, wtag) == a::kStatusStale);
    ++paired;
    assert(a::issue_read(&timing, read, cycle + 2, &rtag) == a::kStatusOk);
    advance(cycle + 4);
    uint8_t ray[p::kRayBytes];
    assert(p::read_group(*storage, row, row + 1, 1, p::kGroupRay, ray, sizeof(ray)) == p::kStatusOk);
    assert(std::memcmp(ray, result.ray, 36) == 0);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusOk);
    assert(a::complete(&timing, rtag, a::kCompletionAccepted) == a::kStatusOk);
    // Shader resident pause/tMax change keeps the exact preparation.
    result.ray[40] ^= 1;
    assert(p::write_group(storage.get(), row, row + 1, 1, p::kGroupRay,
                          result.ray, p::kRayBytes, 1u << f::kRayCurrentTMax) == p::kStatusOk);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusOk);
    assert(std::memcmp(&observed, &prep, sizeof(prep)) == 0);
    // Same numerical bits still invalidate on a new ray write: no comparator.
    assert(p::write_group(storage.get(), row, row + 1, 1, p::kGroupRay,
                          result.ray, p::kRayBytes, 1u << f::kRayOrigin) == p::kStatusOk);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusPreparationNotReady);
    assert(p::write_group(storage.get(), row, row + 1, 1, p::kGroupRay,
                          result.ray, p::kRayBytes, 7, &prep) == p::kStatusOk);
    assert(p::release(storage.get(), row, row + 1, 1) == p::kStatusOk);
    assert(p::install(storage.get(), row, row + 1, 2, initial, 0) == p::kStatusOk);
    assert(p::read_prepared(*storage, row, row + 1, 1, &observed) == p::kStatusOwnerMismatch);
    assert(p::read_prepared(*storage, row, row + 1, 2, &observed) == p::kStatusPreparationNotReady);
    assert(p::release(storage.get(), row, row + 1, 2) == p::kStatusOk);
  }
  assert(a::inflight_count(timing) == 0 && a::inflight_write_count(timing) == 0);
  assert(timing.counters.write_grants == paired && timing.counters.write_acks == paired);
  assert(timing.counters.grants == paired && timing.counters.response_accepted == paired);

  auto instance = std::unique_ptr<i::state_v0>(new i::state_v0{});
  auto config = i::candidate_profile_config();
  config.instance_unit_count = config.instance_issue_width = config.pipeline_capacity = config.post_capacity = 1;
  assert(i::initialize(instance.get(), config) == i::kStatusOk);
  // Seed an owned completed compute for the post handoff subtest only. This is
  // not a claim that Initialize/Return have reached the live runtime driver.
  auto& post = instance->posts[0];
  post.value.valid = 1;
  auto& packet = post.value.operation_packet;
  packet.target_operation_seq = 3;
  packet.owner.request_identity = 7; packet.owner.generation = 1;
  p::prepared_ray_v1 prep{{1,2,3,4,5,6,7,8,9}};
  uint8_t slot = 255;
  assert(i::store_private_result(instance.get(), packet.owner, 3, initial, &slot, &prep));
  assert(!i::private_prepared_result(*instance, slot, packet.owner, 3));
  post.forwarded = 1;
  assert(i::private_prepared_result(*instance, slot, packet.owner, 3));
  const auto copied = *instance;
  assert(i::capture_private_result(instance.get(), slot, packet.owner, 3));
  assert(!i::private_result(*instance, slot, packet.owner, 3));
  assert(!i::private_prepared_result(*instance, slot, packet.owner, 3));
  assert(i::private_prepared_result(copied, slot, packet.owner, 3));
  assert(!i::capture_private_result(instance.get(), slot, packet.owner, 3));
  std::printf("PREPARED_PRIVATE_PASS rows=%u writes=%llu reads=%llu post_pair_capture=1 staged_copy_independent=1\n",
              paired, (unsigned long long)timing.counters.write_acks,
              (unsigned long long)timing.counters.response_accepted);
}
