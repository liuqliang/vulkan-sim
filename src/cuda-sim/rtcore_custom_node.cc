#include "rtcore_custom_node.h"
#include <algorithm>
#include <cstring>
namespace rtcore { namespace custom_compute {
namespace {
uint32_t bits(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
float value(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
}
node_numeric::node_numeric() : arithmetic_(kind::aabb) {}
bool node_numeric::start(unsigned slot, const v05::typed_node::route_input_v0 &input,
    const v05::typed_node::replay_cursor_v0 &cursor, const compact_ray &prep) {
  if (slot >= 3 || work_[slot].used) return false;
  auto &w = work_[slot]; w = work();
  w.input = input; w.cursor = cursor;
  w.candidates = v05::typed_node::decode_candidates(input.candidate, w.bounds);
  if (w.candidates.status != v05::typed_node::kStatusOk) return false;
  ray_bits ray{}; inverse_words inverse{};
  std::memcpy(ray.data(), input.candidate.ray.origin, 12);
  std::memcpy(ray.data() + 3, input.candidate.ray.direction, 12);
  std::memcpy(inverse.data(), input.candidate.ray.inverse_direction, 12);
  w.ray = for_aabb(expand(ray, inverse, prep));
  w.all_received = cycle_ ? cycle_ - 1 : 0;
  w.used = true;
  return true;
}
bool node_numeric::idle() const {
  return !work_[0].used && !work_[1].used && !work_[2].used;
}
bool node_numeric::step(uint8_t *completed, v05::typed_node::route_result_v0 results[3]) {
  if (!completed || !results) return false;
  *completed = 0;
  // All decisions below observe state at the beginning of the modeled cycle.
  // A response cannot enter sorting, or a freed decoder accept work, that edge.
  int pick_slot = -1, pick_child = -1, sort_pick = -1;
  if (decode_slot_ < 0) {
    for (unsigned i = 0; i < 3 && pick_slot < 0; ++i) {
      const unsigned slot = (rr_ + i) % 3;
      const auto &w = work_[slot];
      if (!w.used) continue;
      for (unsigned child = 0; child < 6; ++child)
        if ((w.candidates.evaluated_child_mask & (1u << child)) && !(w.issued & (1u << child))) {
          pick_slot = slot; pick_child = child; break;
        }
    }
  }
  if (sorting_ < 0) {
    for (unsigned i = 0; i < 3; ++i) {
      const unsigned slot = (sort_rr_ + i) % 3;
      auto &w = work_[slot];
      if (w.used && w.received == w.candidates.evaluated_child_mask &&
          cycle_ > w.all_received + 1) { sort_pick = slot; break; }
    }
  }
  const bool offering = decode_slot_ >= 0 && cycle_ >= offer_cycle_;
  const auto edge = arithmetic_.step(offering ? &offer_ : nullptr, true);
  if (edge.accepted) {
    work_[decode_slot_].issued |= 1u << decode_child_;
    rr_ = (decode_slot_ + 1) % 3;
    decode_slot_ = decode_child_ = -1;
  }
  if (edge.consumed) {
    const unsigned slot = edge.result.tag >> 3, child = edge.result.tag & 7;
    if (slot >= 3 || child >= 6 || edge.result.status || !work_[slot].used ||
        !(work_[slot].issued & (1u << child)) || (work_[slot].received & (1u << child))) return false;
    auto &w = work_[slot];
    w.received |= 1u << child;
    w.candidates.near_t_bits[child] = edge.result.data[0];
    if (edge.result.hit && (w.candidates.node_ray_mask & w.input.candidate.policy.cull_mask))
      w.candidates.hit_child_mask |= 1u << child;
    if (w.received == w.candidates.evaluated_child_mask) w.all_received = cycle_;
  }
  if (sorting_ >= 0 && cycle_ == sort_done_) {
    auto &w = work_[sorting_]; auto &c = w.candidates;
    for (unsigned i = 0; i < 6; ++i)
      if (c.hit_child_mask & (1u << i)) c.ordered_child_slots[c.candidate_count++] = i;
    std::stable_sort(c.ordered_child_slots, c.ordered_child_slots + c.candidate_count,
      [&](uint8_t a, uint8_t b) { return value(c.near_t_bits[a]) < value(c.near_t_bits[b]); });
    results[sorting_] = v05::typed_node::finish_route(w.input, w.cursor, c);
    if (results[sorting_].status != v05::typed_node::kStatusOk) return false;
    *completed |= 1u << sorting_; sort_rr_ = (sorting_ + 1) % 3; w = work(); sorting_ = -1;
  }
  if (sort_pick >= 0) {
    sorting_ = sort_pick;
    // Start, six compare phases, parent capture, then visible completion.
    sort_done_ = cycle_ + (work_[sort_pick].candidates.hit_child_mask ? 8 : 2);
  }
  if (pick_slot >= 0) {
    decode_slot_ = pick_slot; decode_child_ = pick_child;
    const auto &w = work_[pick_slot];
    std::array<uint32_t, 6> bounds{};
    std::copy_n(w.bounds[pick_child], 6, bounds.begin());
    offer_ = request(); offer_.ray = w.ray; offer_.tag = (pick_slot << 3) | pick_child;
    offer_.data = aabb_operands(bounds, bits(w.input.candidate.ray.t_min),
        bits(std::min(w.input.candidate.ray.t_max, w.input.candidate.committed_t)));
    // Three axis issues to paired four-cycle add lanes; one registered offer.
    offer_cycle_ = cycle_ + 8;
  }
  ++cycle_;
  return true;
}
} }
