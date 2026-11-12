#ifndef RTCORE_SIMPLIFIED_PIPELINE_H
#define RTCORE_SIMPLIFIED_PIPELINE_H
#include <stdexcept>
#include <vector>
#include "rtcore_simplified_numeric.h"
namespace rtcore {
namespace custom_compute {
// Candidate globally-stalled II=1 pipeline. The rotating index is M only:
// each cell represents one stage, NOT an additional completion queue. Native
// results are computed early but cannot be observed before the final stage.
class simplified_pipeline {
 public:
  simplified_pipeline(kind unit, unsigned latency)
      : unit_(unit), stages_(checked_latency(unit, latency)) {}
  edge_result step(const request* offer, bool ready) {
    edge_result out{};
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
