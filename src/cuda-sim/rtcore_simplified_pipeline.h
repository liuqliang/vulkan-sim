#ifndef RTCORE_SIMPLIFIED_PIPELINE_H
#define RTCORE_SIMPLIFIED_PIPELINE_H
#include <stdexcept>
#include <vector>
#include "rtcore_simplified_numeric.h"
namespace rtcore {
namespace custom_compute {
// Candidate II=1 pipeline: AABB globally stalls; Triangle is stage-elastic.
// The AABB rotating index is M only:
// each cell represents one stage, NOT an additional completion queue. Native
// results are computed early but cannot be observed before the final stage.
class simplified_pipeline {
 public:
  simplified_pipeline(kind unit, unsigned latency)
      : unit_(unit), stages_(checked_latency(unit, latency)) {}
  edge_result step(const request* offer, bool ready) {
    edge_result out{};
    if (unit_ == kind::triangle) {
      // Elastic stages: a bubble propagates readiness toward stage zero.
      // This can receive an already-reserved Private response while the output
      // is blocked, provided a pipeline credit was kept free for that response.
      const auto& output = stages_.back();
      out.response_valid = output.valid;
      if (output.valid) out.result = output.result;
      out.consumed = output.valid && ready;
      bool next_ready = ready;
      for (size_t n = stages_.size(); n > 0; --n) {
        const size_t i = n - 1;
        const bool advance = !stages_[i].valid || next_ready;
        if (advance) {
          if (i)
            stages_[i] = stages_[i - 1];
          else {
            stages_[0].valid = offer != nullptr;
            if (offer) stages_[0].result = evaluate_simplified(unit_, *offer);
          }
        }
        next_ready = advance;
      }
      out.request_ready = next_ready;
      out.accepted = offer && next_ready;
      return out;
    }
    auto& last = stages_[head_];
    out.response_valid = last.valid;
    if (last.valid) out.result = last.result;
    out.request_ready = !last.valid || ready;
    out.consumed = last.valid && ready;
    out.accepted = offer && out.request_ready;
    if (out.request_ready) {
      // Read the old last stage BEFORE replacing it with the new first stage.
      if (offer) last.result = evaluate_simplified(unit_, *offer);
      last.valid = offer != nullptr;
      head_ = (head_ + 1) % stages_.size();
    }
    return out;
  }
  void reset() {
    for (auto& s : stages_) s.valid = false;
    head_ = 0;
  }

 private:
  static unsigned checked_latency(kind unit, unsigned latency) {
    if ((unit != kind::aabb && unit != kind::triangle) || !latency ||
        latency > 4095)
      throw std::invalid_argument("invalid simplified pipeline kind/latency");
    return latency;
  }
  struct stage {
    bool valid = false;
    response result{};
  };
  kind unit_;
  std::vector<stage> stages_;
  size_t head_ = 0;
};
}  // namespace custom_compute
}  // namespace rtcore
#endif
