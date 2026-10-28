#ifndef RTCORE_V05_METADATA_QUERY_H
#define RTCORE_V05_METADATA_QUERY_H
#include "rtcore_v05_metadata_sidecar.h"
namespace rtcore { namespace v05 { namespace metadata_sidecar {
// H: search/descriptor/parent protocol. Status diagnostics are V only;
// runtime consumers abort on a diagnostic, never publish an error completion.
// No host registry lookup or extra payload queue. Caller owns Memory tags.
class query_v1 {
 public:
  enum status : uint8_t { ok, not_found, invalid_query,
                         invalid_directory = 4, invalid_descriptor, payload_range, invalid_parent };
  struct offer { uint64_t sector_address; uint32_t byte_mask; uint8_t phase; };
  struct result { descriptor_v1 descriptor; short_stack::parent_edge_v0 parent; uint8_t status; };
  bool idle() const { return phase_ == idle_phase; }
  bool ready() const { return phase_ == result_phase; }
  bool begin(uint64_t directory, uint32_t count, uint64_t as_base,
             uint64_t payload, bool parent);
  bool begin_embedded(uint64_t as_base, uint64_t as_bytes, uint8_t as_type,
                      uint64_t payload, uint8_t kind);
  bool peek(offer*) const;
  bool accepted();
  bool respond(const uint8_t bytes[32], uint32_t mask);
  const result& output() const { return result_; }
  bool release();
 private:
  enum phase { idle_phase, directory_phase, descriptor_phase, parent_phase, result_phase };
  void finish(uint8_t status);
  phase phase_ = idle_phase;
  bool waiting_ = false, want_parent_ = false, embedded_ = false;
  uint64_t directory_ = 0, as_base_ = 0, payload_ = 0, address_ = 0;
  uint32_t low_ = 0, high_ = 0, middle_ = 0;
  result result_{};
};
}}}
#endif
