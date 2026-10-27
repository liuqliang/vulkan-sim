#ifndef RTCORE_CUSTOM_NODE_H
#define RTCORE_CUSTOM_NODE_H
#include "rtcore_custom_compute.h"
#include "rtcore_v05_typed_node_kernel.h"
namespace rtcore { namespace custom_compute {
// Three work owners share one two-frame single-box engine, one bound decoder,
// and one six-phase stable sorter. Host bookkeeping is not additional storage.
class node_numeric {
 public:
  node_numeric();
  bool start(unsigned slot, const v05::typed_node::route_input_v0 &,
             const v05::typed_node::replay_cursor_v0 &, const compact_ray &);
  bool step(uint8_t *completed, v05::typed_node::route_result_v0 results[3]);
  bool idle() const;
 private:
  struct work {
    bool used = false;
    v05::typed_node::route_input_v0 input{};
    v05::typed_node::replay_cursor_v0 cursor{};
    v05::typed_node::candidate_result_v0 candidates{};
    ray_words ray{};
    uint32_t bounds[6][6]{};
    uint8_t issued = 0, received = 0;
    uint64_t all_received = 0;
  } work_[3];
  engine arithmetic_;
  uint64_t cycle_ = 0, offer_cycle_ = 0, sort_done_ = 0;
  int decode_slot_ = -1, decode_child_ = -1, sorting_ = -1;
  unsigned rr_ = 0, sort_rr_ = 0;
  request offer_{};
};
} }
#endif
