#ifndef RTCORE_BACKEND_V1_PAYLOAD_H
#define RTCORE_BACKEND_V1_PAYLOAD_H
#include "rtcore_backend_v1_lifetime.h"

namespace rtcore { namespace backend_v1 {
// A real one-entry downstream register, not a reservation token. Routing may
// contain adapter validation metadata; Payload contains every still-needed
// functional field. SRAM service must read data() instead of the old producer.
template <typename Payload, typename Routing> class payload_register {
 public:
  bool can_capture(uint64_t cycle) const { return slots_.available(cycle) == 0; }
  protocol_status capture(const Payload &data, const Routing &route, uint64_t cycle) {
    if (slots_.allocate(cycle) < 0) return protocol_status::backpressure;
    data_ = data; route_ = route; capture_cycle_ = cycle; ++captures_;
    return protocol_status::ok;
  }
  const Payload *data(uint64_t cycle) const {
    return live() && cycle > capture_cycle_ ? &data_ : nullptr;
  }
  const Routing *route() const { return live() ? &route_ : nullptr; }
  protocol_status release(uint64_t cycle) {
    if (!data(cycle)) return protocol_status::not_ready;
    const auto status = slots_.release(0, cycle);
    if (status == protocol_status::ok) {
      data_ = Payload{}; route_ = Routing{}; ++releases_;
    }
    return status;
  }
  bool live() const { return slots_.live(0); }
  uint64_t captures() const { return captures_; }
  uint64_t releases() const { return releases_; }
 private:
  slot_pool<1> slots_;
  Payload data_{};
  Routing route_{};
  uint64_t capture_cycle_ = 0, captures_ = 0, releases_ = 0;
};
}} // namespace rtcore::backend_v1
#endif
