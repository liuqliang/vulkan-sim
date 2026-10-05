#ifndef RTCORE_TEST_CLOSE_FIXTURE_H
#define RTCORE_TEST_CLOSE_FIXTURE_H
#include <cstdint>

// TEST-ONLY reference driver for candidate section 4.1. The current runtime
// retains fail-fast; this is not a fault transport, reset, cancellation or
// hardware isolation implementation. Absolute cycles and inventory are M/V.
namespace rtcore_test {
struct close_inventory {
  unsigned reads = 0, landings = 0, write_payloads = 0;
  unsigned write_acks = 0, local_work = 0;
  bool empty() const {
    return !(reads || landings || write_payloads || write_acks || local_work);
  }
};
class close_fixture {
 public:
  void discover_fault(uint64_t cycle) {
    if (!failed_) { failed_ = true; fault_cycle_ = cycle; }
  }
  // Response discovery precedes commit of internal next state. An already
  // completed external handshake is recorded separately and is never undone.
  bool permit_normal(bool fault_this_cycle = false) const {
    return !failed_ && !fault_this_cycle;
  }
  bool offer_report() const { return failed_ && !reported_; }
  bool report_accept() {
    if (!offer_report()) return false;
    reported_ = true; return true;
  }
  bool drained(const close_inventory &i) const { return failed_ && i.empty(); }
  bool reclaimable(const close_inventory &i) const {
    return reported_ && drained(i);
  }
  bool failed() const { return failed_; }
  bool reported() const { return reported_; }
  uint64_t fault_cycle() const { return fault_cycle_; }
 private:
  bool failed_ = false, reported_ = false;
  uint64_t fault_cycle_ = 0;
};
} // namespace rtcore_test
#endif
