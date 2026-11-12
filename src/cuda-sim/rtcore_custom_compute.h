#ifndef RTCORE_CUSTOM_COMPUTE_H
#define RTCORE_CUSTOM_COMPUTE_H

#include <array>
#include <cstdint>
#include <memory>

namespace rtcore {
namespace custom_compute {

// Candidate numerical/cycle interface. Packet sizes are component transport
// widths, NOT queue storage widths. It is not enabled by the runtime default.
enum class kind { instance, aabb, triangle };
using data_words = std::array<uint32_t, 18>;
using ray_words = std::array<uint32_t, 9>;  // H288: O/D/raw reciprocals.
using result_words = std::array<uint32_t, 22>;  // Padded result transport only.
using inverse_words = std::array<uint32_t, 3>;
using ray_bits = std::array<uint32_t, 6>;

struct request {
  data_words data{};
  ray_words ray{};
  uint16_t tag = 0;          // H: component-local response association.
  uint16_t ray_tag = 0;      // Not an epoch; mapped by the actual adapter.
  bool prepare_only = false;
};

struct response {
  result_words data{};
  inverse_words inverse{};  // H: selected numerical policy's prepared inverse.
  uint16_t tag = 0;
  uint16_t ray_tag = 0;
  uint8_t status = 0;
  bool hit = false;
};

struct edge_result {
  bool request_ready = false;
  bool response_valid = false;
  bool accepted = false;
  bool consumed = false;
  response result{};
};

// One engine models one physical component, including its two internal frames
// and shared pipelined arithmetic. The RTcore driver separately owns its system
// credits (Node three work entries; Instance one compute; Triangle one in FSM
// mode or L in-flight owners in the explicit full-pipeline candidate).
// step samples ready/valid immediately BEFORE the rising edge and advances
// exactly one modeled cycle. A null offer is an input bubble. Blocked outputs
// remain in the component; no implicit response queue or completion shortcut.
// This reference implementation is compiled from the pinned compute dependency;
// its Verilator types remain private. Each instance owns its simulation context.
// The optional simplified numerical policy replaces only functional responses;
// rtl timing uses the same engine; opt-in pipeline timing uses direct C++ for
// AABB/Triangle (explicit latency, II=1, global stall). Instance retains RTL.
class engine {
 public:
  explicit engine(kind unit);
  ~engine();
  engine(const engine&) = delete;
  engine& operator=(const engine&) = delete;
  edge_result step(const request* offer, bool response_ready);
  void reset();  // Synchronous cancellation; caller must reset its own owners.
 private:
  struct implementation;
  std::unique_ptr<implementation> impl_;
};

// Stateless field projections; no memory transaction and no extra cycle.
ray_words expand(const ray_bits& ray, const inverse_words& inverse);
ray_words for_aabb(const result_words& prepared);
ray_words for_triangle(const result_words& prepared);

// H-only operand wiring from the existing RAW layouts. No matrix inversion,
// extra fetch, state preparation, or traversal operation occurs in these calls.
data_words instance_operands(const std::array<uint8_t, 128>& raw,
                             const ray_bits& ray);
data_words triangle_operands(const std::array<uint8_t, 64>& raw,
                             uint32_t t_min, uint32_t t_max);
data_words aabb_operands(const std::array<uint32_t, 6>& decoded_bounds,
                         uint32_t t_min, uint32_t t_max);

}  // namespace custom_compute
}  // namespace rtcore
#endif
