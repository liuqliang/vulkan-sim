#ifndef RTCORE_CONTINUATION_CONTEXT_CODEC_H
#define RTCORE_CONTINUATION_CONTEXT_CODEC_H

#include "rtcore_continuation_codec.h"

#include <algorithm>

namespace rtcore {
namespace continuation {

// These codecs operate on named regions. kContextBytes is reserved capacity;
// callers must account only the records they actually read or write.
using ContextImage = std::array<uint8_t, kContextBytes>;
using RootImage = std::array<uint8_t, 32>;
using CallImage = std::array<uint8_t, 32>;
using LaneSoftwareImage = std::array<uint8_t, 32>;
using InputImage = std::array<uint8_t, 96>;
using CommittedImage = std::array<uint8_t, 64>;
using CheckpointImage = std::array<uint8_t, 192>;
using EventImage = std::array<uint8_t, 64>;
using ReturnImage = std::array<uint8_t, 32>;
using SimtHeaderImage = std::array<uint8_t, 16>;
using ResumeEntryImage = std::array<uint8_t, 32>;
using LayoutHeaderImage = std::array<uint8_t, 32>;
using LayoutItemImage = std::array<uint8_t, 32>;
using MaskRuleImage = std::array<uint8_t, 24>;

constexpr std::size_t kLaneSoftwareBytes =
    std::tuple_size<LaneSoftwareImage>::value;

enum ContextRegion {
  kLaneSoftware = 0,
  kLaneInput = 1,
  kLaneCommitted = 2,
  kLaneCheckpoint = 3,
  kLaneEvent = 4,
  kLaneReturn = 5
};

inline bool bytes_zero(const uint8_t *p, std::size_t n) {
  if (!p) return false;
  for (std::size_t i = 0; i < n; ++i)
    if (p[i]) return false;
  return true;
}

inline bool context_region(unsigned lane, ContextRegion region,
                           std::size_t bytes, std::size_t *offset) {
  static const std::size_t offsets[] = {0, 32, 128, 192, 384, 448};
  static const std::size_t sizes[] = {32, 96, 64, 192, 64, 32};
  if (!offset || lane >= 32 || unsigned(region) >= 6 ||
      bytes != sizes[unsigned(region)])
    return false;
  *offset = kContextWarpBytes + lane * kContextLaneBytes +
            offsets[unsigned(region)];
  return true;
}

template <std::size_t N>
inline bool put_context_region(ContextImage *context, unsigned lane,
                               ContextRegion region,
                               const std::array<uint8_t, N> &record) {
  std::size_t offset;
  if (!context || !context_region(lane, region, N, &offset)) return false;
  std::copy(record.begin(), record.end(), context->begin() + offset);
  return true;
}

template <std::size_t N>
inline bool get_context_region(const ContextImage &context, unsigned lane,
                               ContextRegion region,
                               std::array<uint8_t, N> *record) {
  std::size_t offset;
  if (!record || !context_region(lane, region, N, &offset)) return false;
  std::copy(context.begin() + offset, context.begin() + offset + N,
            record->begin());
  return true;
}

struct ContextRoot {
  uint64_t launch_linear_base = 0, object_base = 0;
  uint32_t member_mask = 0, permanent_done_mask = 0;
  uint32_t object_capacity = 0, fault_code = 0;
};

inline bool encode_root(const ContextRoot &r, RootImage *out) {
  if (!out || (r.permanent_done_mask & ~r.member_mask) ||
      (r.object_capacity && !r.object_base))
    return false;
  RootImage b{};
  put64(b.data(), r.launch_linear_base);
  put32(b.data() + 8, r.member_mask);
  put32(b.data() + 12, r.permanent_done_mask);
  put64(b.data() + 16, r.object_base);
  put32(b.data() + 24, r.object_capacity);
  put32(b.data() + 28, r.fault_code);
  *out = b;
  return true;
}

inline bool decode_root(const RootImage &b, ContextRoot *out) {
  if (!out) return false;
  ContextRoot r;
  r.launch_linear_base = get64(b.data());
  r.member_mask = get32(b.data() + 8);
  r.permanent_done_mask = get32(b.data() + 12);
  r.object_base = get64(b.data() + 16);
  r.object_capacity = get32(b.data() + 24);
  r.fault_code = get32(b.data() + 28);
  if ((r.permanent_done_mask & ~r.member_mask) ||
      (r.object_capacity && !r.object_base))
    return false;
  *out = r;
  return true;
}

inline bool put_context_root(ContextImage *context, const RootImage &root) {
  if (!context) return false;
  std::copy(root.begin(), root.end(), context->begin());
  return true;
}
inline bool get_context_root(const ContextImage &context, RootImage *root) {
  if (!root) return false;
  std::copy(context.begin(), context.begin() + 32, root->begin());
  return true;
}

struct ContextCall {
  uint8_t call_kind = 0, dispatch_phase = 0;
  // call_mask is immutable for this logical TraceRay. round_mask is the
  // current RT submission and may shrink as lanes reach terminal boundaries.
  uint32_t call_mask = 0, terminal_mask = 0, shader_done_mask = 0;
  uint32_t object_layer = 0;
  uint32_t round_mask = 0;
};

inline bool call_valid(const ContextCall &c) {
  return c.call_kind <= 2 && c.dispatch_phase <= 4 &&
         !(c.round_mask & ~c.call_mask) &&
         !(c.terminal_mask & ~c.call_mask) &&
         !(c.shader_done_mask & ~c.call_mask) &&
         !(c.shader_done_mask & ~c.terminal_mask) &&
         (c.dispatch_phase != 2 || c.terminal_mask == c.call_mask) &&
         ((c.call_kind == 0) == (c.object_layer == 0));
}
inline bool context_control_valid(const ContextRoot &r, const ContextCall &c) {
  const uint32_t live = r.member_mask & ~r.permanent_done_mask;
  return call_valid(c) && !(c.call_mask & ~live);
}
inline bool encode_call(const ContextCall &c, CallImage *out) {
  if (!out || !call_valid(c)) return false;
  CallImage b{};
  b[0] = c.call_kind;
  b[1] = c.dispatch_phase;
  put32(b.data() + 4, c.call_mask);
  put32(b.data() + 8, c.terminal_mask);
  put32(b.data() + 12, c.shader_done_mask);
  put32(b.data() + 16, c.object_layer);
  put32(b.data() + 20, c.round_mask);
  *out = b;
  return true;
}
inline bool decode_call(const CallImage &b, ContextCall *out) {
  if (!out || !bytes_zero(b.data() + 2, 2) || !bytes_zero(b.data() + 24, 8))
    return false;
  ContextCall c;
  c.call_kind = b[0];
  c.dispatch_phase = b[1];
  c.call_mask = get32(b.data() + 4);
  c.terminal_mask = get32(b.data() + 8);
  c.shader_done_mask = get32(b.data() + 12);
  c.object_layer = get32(b.data() + 16);
  c.round_mask = get32(b.data() + 20);
  if (!call_valid(c)) return false;
  *out = c;
  return true;
}
inline bool put_context_call(ContextImage *context, const CallImage &call) {
  if (!context) return false;
  std::copy(call.begin(), call.end(), context->begin() + 32);
  return true;
}
inline bool get_context_call(const ContextImage &context, CallImage *call) {
  if (!call) return false;
  std::copy(context.begin() + 32, context.begin() + 64, call->begin());
  return true;
}

struct LaneSoftware {
  uint64_t callable_data_base = 0;
  uint32_t callable_data_bytes = 0, callable_record_index = 0;
  uint16_t trace_depth = 0, callable_depth = 0;
};
inline bool lane_software_valid(const LaneSoftware &s) {
  return !s.callable_data_bytes || s.callable_data_base;
}
inline bool encode_lane_software(const LaneSoftware &s,
                                 LaneSoftwareImage *out) {
  if (!out || !lane_software_valid(s)) return false;
  LaneSoftwareImage b{};
  put64(b.data(), s.callable_data_base);
  put32(b.data() + 8, s.callable_data_bytes);
  put32(b.data() + 12, s.callable_record_index);
  b[16] = uint8_t(s.trace_depth);
  b[17] = uint8_t(s.trace_depth >> 8);
  b[18] = uint8_t(s.callable_depth);
  b[19] = uint8_t(s.callable_depth >> 8);
  *out = b;
  return true;
}
inline bool decode_lane_software(const LaneSoftwareImage &b,
                                 LaneSoftware *out) {
  if (!out || !bytes_zero(b.data() + 20, 12)) return false;
  LaneSoftware s;
  s.callable_data_base = get64(b.data());
  s.callable_data_bytes = get32(b.data() + 8);
  s.callable_record_index = get32(b.data() + 12);
  s.trace_depth = uint16_t(b[16]) | (uint16_t(b[17]) << 8);
  s.callable_depth = uint16_t(b[18]) | (uint16_t(b[19]) << 8);
  if (!lane_software_valid(s)) return false;
  *out = s;
  return true;
}

struct InputB {
  std::array<float, 3> origin{{0, 0, 0}}, direction{{0, 0, 0}};
  float t_min = 0, t_max = 0;
  uint32_t ray_flags = 0;
  uint8_t cull_mask = 0, as_format = 0;
  uint64_t tlas_base = 0, payload_base = 0;
  uint32_t root_block_index = 0, sbt_record_offset = 0, sbt_record_stride = 0,
           miss_index = 0, payload_bytes = 0;
};
inline bool input_valid(const InputB &v) {
  return v.tlas_base && (!v.payload_bytes || v.payload_base);
}
inline bool encode_input(const InputB &v, InputImage *out) {
  if (!out || !input_valid(v)) return false;
  InputImage b{};
  for (unsigned i = 0; i < 3; ++i) {
    put32(b.data() + 4 * i, float_bits(v.origin[i]));
    put32(b.data() + 12 + 4 * i, float_bits(v.direction[i]));
  }
  put32(b.data() + 24, float_bits(v.t_min));
  put32(b.data() + 28, float_bits(v.t_max));
  put32(b.data() + 32, v.ray_flags);
  b[36] = v.cull_mask;
  b[37] = v.as_format;
  put64(b.data() + 40, v.tlas_base);
  put32(b.data() + 48, v.root_block_index);
  put32(b.data() + 52, v.sbt_record_offset);
  put32(b.data() + 56, v.sbt_record_stride);
  put32(b.data() + 60, v.miss_index);
  put64(b.data() + 64, v.payload_base);
  put32(b.data() + 72, v.payload_bytes);
  *out = b;
  return true;
}
inline bool decode_input(const InputImage &b, InputB *out) {
  if (!out || !bytes_zero(b.data() + 38, 2) || !bytes_zero(b.data() + 76, 20))
    return false;
  InputB v;
  for (unsigned i = 0; i < 3; ++i) {
    v.origin[i] = bits_float(get32(b.data() + 4 * i));
    v.direction[i] = bits_float(get32(b.data() + 12 + 4 * i));
  }
  v.t_min = bits_float(get32(b.data() + 24));
  v.t_max = bits_float(get32(b.data() + 28));
  v.ray_flags = get32(b.data() + 32);
  v.cull_mask = b[36];
  v.as_format = b[37];
  v.tlas_base = get64(b.data() + 40);
  v.root_block_index = get32(b.data() + 48);
  v.sbt_record_offset = get32(b.data() + 52);
  v.sbt_record_stride = get32(b.data() + 56);
  v.miss_index = get32(b.data() + 60);
  v.payload_base = get64(b.data() + 64);
  v.payload_bytes = get32(b.data() + 72);
  if (!input_valid(v)) return false;
  *out = v;
  return true;
}

struct CommittedC {
  uint32_t valid_fields = 0, hit_kind = 0, hit_t_bits = 0, primitive_index = 0,
           geometry_index = 0, instance_index = 0, instance_custom_index = 0,
           instance_sbt_contribution = 0;
  uint64_t instance_metadata_base = 0;
  std::array<uint8_t, 16> attributes{{}};
  uint8_t geometry_type = 0, attribute_word_count = 0,
          attribute_location = 0, attribute_format = 0;
  uint32_t policy_flags = 0;
};
inline bool committed_valid(const CommittedC &c) {
  return !(c.valid_fields & ~7u) && c.attribute_word_count <= 4 &&
         c.attribute_location <= 2 && c.attribute_format <= 2 &&
         ((c.valid_fields & 4u) != 0 || c.attribute_word_count == 0);
}
inline bool encode_committed(const CommittedC &c, CommittedImage *out) {
  if (!out || !committed_valid(c)) return false;
  CommittedImage b{};
  put32(b.data(), c.valid_fields);
  if (c.valid_fields & 1) {
    put32(b.data() + 4, c.hit_kind);
    put32(b.data() + 8, c.hit_t_bits);
    put32(b.data() + 12, c.primitive_index);
    put32(b.data() + 16, c.geometry_index);
  }
  if (c.valid_fields & 2) {
    put32(b.data() + 20, c.instance_index);
    put32(b.data() + 24, c.instance_custom_index);
    put32(b.data() + 28, c.instance_sbt_contribution);
    put64(b.data() + 32, c.instance_metadata_base);
  }
  if (c.valid_fields & 4)
    std::copy(c.attributes.begin(), c.attributes.end(), b.begin() + 40);
  b[56] = c.geometry_type;
  b[57] = c.attribute_word_count;
  b[58] = c.attribute_location;
  b[59] = c.attribute_format;
  put32(b.data() + 60, c.policy_flags);
  *out = b;
  return true;
}
inline bool decode_committed(const CommittedImage &b, CommittedC *out) {
  if (!out) return false;
  CommittedC c;
  c.valid_fields = get32(b.data());
  if (!committed_valid(c)) return false;
  if (c.valid_fields & 1) {
    c.hit_kind = get32(b.data() + 4);
    c.hit_t_bits = get32(b.data() + 8);
    c.primitive_index = get32(b.data() + 12);
    c.geometry_index = get32(b.data() + 16);
  }
  if (c.valid_fields & 2) {
    c.instance_index = get32(b.data() + 20);
    c.instance_custom_index = get32(b.data() + 24);
    c.instance_sbt_contribution = get32(b.data() + 28);
    c.instance_metadata_base = get64(b.data() + 32);
  }
  if (c.valid_fields & 4)
    std::copy(b.begin() + 40, b.begin() + 56, c.attributes.begin());
  c.geometry_type = b[56];
  c.attribute_word_count = b[57];
  c.attribute_location = b[58];
  c.attribute_format = b[59];
  c.policy_flags = get32(b.data() + 60);
  if (!committed_valid(c)) return false;
  *out = c;
  return true;
}

inline uint8_t expected_frontier_mask(uint8_t count, uint8_t top) {
  if (count > 6 || top >= 6 || (!count && top)) return 0xff;
  uint8_t mask = 0;
  for (uint8_t i = 0; i < count; ++i) mask |= uint8_t(1u << ((top + i) % 6));
  return mask;
}

struct CheckpointT {
  uint8_t stack_count = 0, stack_top = 0, entry_valid_mask = 0, state_flags = 0,
          resume_kind = 1, instance_policy = 0, selected_slot_class = 0;
  std::array<float, 3> origin{{0, 0, 0}}, direction{{0, 0, 0}},
      inverse_direction{{0, 0, 0}};
  float t_min = 0, current_t_max = 0;
  uint64_t active_as_base = 0, instance_metadata_base = 0;
  uint32_t instance_index = 0, instance_custom_index = 0,
           instance_sbt_contribution = 0;
  std::array<FrontierEntry, 6> frontier;
  FrontierEntry selected_entry, pending_parent_entry;
  uint64_t primitive_leaf_base = 0, primitive_remaining_mask = 0;
};
inline bool checkpoint_valid(const CheckpointT &t) {
  const bool selected = t.state_flags & 8, pending = t.state_flags & 16;
  return t.entry_valid_mask ==
             expected_frontier_mask(t.stack_count, t.stack_top) &&
         (t.resume_kind == 1 || t.resume_kind == 2) &&
         ((!selected && t.selected_slot_class == 0) ||
          (selected && t.selected_slot_class >= 1 &&
           t.selected_slot_class <= 4)) &&
         t.active_as_base && (!(t.state_flags & 32) || t.primitive_leaf_base) &&
         (!pending || payload_bytes(t.pending_parent_entry.payload_kind));
}
inline bool encode_checkpoint(const CheckpointT &t, CheckpointImage *out) {
  if (!out || !checkpoint_valid(t)) return false;
  CheckpointImage b{};
  b[0] = t.stack_count;
  b[1] = t.stack_top;
  b[2] = t.entry_valid_mask;
  b[3] = t.state_flags;
  b[4] = t.resume_kind;
  b[5] = t.instance_policy;
  b[6] = t.selected_slot_class;
  for (unsigned i = 0; i < 3; ++i) {
    put32(b.data() + 8 + 4 * i, float_bits(t.origin[i]));
    put32(b.data() + 20 + 4 * i, float_bits(t.direction[i]));
    put32(b.data() + 32 + 4 * i, float_bits(t.inverse_direction[i]));
  }
  put32(b.data() + 44, float_bits(t.t_min));
  put32(b.data() + 48, float_bits(t.current_t_max));
  put64(b.data() + 56, t.active_as_base);
  if (t.state_flags & 128) {
    put64(b.data() + 64, t.instance_metadata_base);
    put32(b.data() + 72, t.instance_index);
    put32(b.data() + 76, t.instance_custom_index);
    put32(b.data() + 80, t.instance_sbt_contribution);
  }
  for (unsigned i = 0; i < 6; ++i)
    if (t.entry_valid_mask & (1u << i))
      if (!encode_frontier(t.frontier[i], b.data() + 88 + 10 * i)) return false;
  if ((t.state_flags & 8) && !encode_frontier(t.selected_entry, b.data() + 148))
    return false;
  if ((t.state_flags & 16) &&
      !encode_frontier(t.pending_parent_entry, b.data() + 158))
    return false;
  if (t.state_flags & 32) {
    put64(b.data() + 168, t.primitive_leaf_base);
    put64(b.data() + 176, t.primitive_remaining_mask);
  }
  *out = b;
  return true;
}
inline bool decode_checkpoint(const CheckpointImage &b, CheckpointT *out) {
  if (!out || b[7] || !bytes_zero(b.data() + 52, 4) ||
      !bytes_zero(b.data() + 84, 4) || !bytes_zero(b.data() + 184, 8))
    return false;
  CheckpointT t;
  t.stack_count = b[0];
  t.stack_top = b[1];
  t.entry_valid_mask = b[2];
  t.state_flags = b[3];
  t.resume_kind = b[4];
  t.instance_policy = b[5];
  t.selected_slot_class = b[6];
  for (unsigned i = 0; i < 3; ++i) {
    t.origin[i] = bits_float(get32(b.data() + 8 + 4 * i));
    t.direction[i] = bits_float(get32(b.data() + 20 + 4 * i));
    t.inverse_direction[i] = bits_float(get32(b.data() + 32 + 4 * i));
  }
  t.t_min = bits_float(get32(b.data() + 44));
  t.current_t_max = bits_float(get32(b.data() + 48));
  t.active_as_base = get64(b.data() + 56);
  if (t.state_flags & 128) {
    t.instance_metadata_base = get64(b.data() + 64);
    t.instance_index = get32(b.data() + 72);
    t.instance_custom_index = get32(b.data() + 76);
    t.instance_sbt_contribution = get32(b.data() + 80);
  }
  if (t.entry_valid_mask != expected_frontier_mask(t.stack_count, t.stack_top))
    return false;
  for (unsigned i = 0; i < 6; ++i)
    if (t.entry_valid_mask & (1u << i))
      if (!decode_frontier(b.data() + 88 + 10 * i, &t.frontier[i]))
        return false;
  if ((t.state_flags & 8) &&
      !decode_frontier(b.data() + 148, &t.selected_entry))
    return false;
  if ((t.state_flags & 16) &&
      !decode_frontier(b.data() + 158, &t.pending_parent_entry))
    return false;
  if (t.state_flags & 32) {
    t.primitive_leaf_base = get64(b.data() + 168);
    t.primitive_remaining_mask = get64(b.data() + 176);
  }
  if (!checkpoint_valid(t)) return false;
  *out = t;
  return true;
}

struct EventE {
  uint32_t event_kind = 0, valid_fields = 0, candidate_t_bits = 0,
           primitive_index = 0, geometry_index = 0, instance_index = 0,
           instance_custom_index = 0, instance_sbt_contribution = 0;
  uint64_t instance_metadata_base = 0;
  uint32_t instance_policy = 0, geometry_flags = 0, hit_kind = 0;
  std::array<uint8_t, 16> attributes{{}};
};
inline bool event_valid(const EventE &e) {
  return e.event_kind <= 6 && !(e.valid_fields & ~31u) &&
         e.hit_kind <= 0xffu && e.geometry_flags <= 0x00ffffffu &&
         (e.event_kind || !e.valid_fields);
}
inline bool encode_event(const EventE &e, EventImage *out) {
  if (!out || !event_valid(e)) return false;
  EventImage b{};
  put32(b.data(), e.event_kind);
  put32(b.data() + 4, e.valid_fields);
  if (e.valid_fields & 1) put32(b.data() + 8, e.candidate_t_bits);
  if (e.valid_fields & 2) {
    put32(b.data() + 12, e.primitive_index);
    put32(b.data() + 16, e.geometry_index);
  }
  if (e.valid_fields & 4) {
    put32(b.data() + 20, e.instance_index);
    put32(b.data() + 24, e.instance_custom_index);
    put32(b.data() + 28, e.instance_sbt_contribution);
    put64(b.data() + 32, e.instance_metadata_base);
  }
  if (e.valid_fields & 16) {
    put32(b.data() + 40, e.instance_policy);
    put32(b.data() + 44, e.hit_kind | (e.geometry_flags << 8));
  }
  if (e.valid_fields & 8)
    std::copy(e.attributes.begin(), e.attributes.end(), b.begin() + 48);
  *out = b;
  return true;
}
inline bool decode_event(const EventImage &b, EventE *out) {
  if (!out) return false;
  EventE e;
  e.event_kind = get32(b.data());
  e.valid_fields = get32(b.data() + 4);
  if (!event_valid(e)) return false;
  if (e.valid_fields & 1) e.candidate_t_bits = get32(b.data() + 8);
  if (e.valid_fields & 2) {
    e.primitive_index = get32(b.data() + 12);
    e.geometry_index = get32(b.data() + 16);
  }
  if (e.valid_fields & 4) {
    e.instance_index = get32(b.data() + 20);
    e.instance_custom_index = get32(b.data() + 24);
    e.instance_sbt_contribution = get32(b.data() + 28);
    e.instance_metadata_base = get64(b.data() + 32);
  }
  if (e.valid_fields & 16) {
    e.instance_policy = get32(b.data() + 40);
    const uint32_t packed_geometry = get32(b.data() + 44);
    e.hit_kind = packed_geometry & 0xffu;
    e.geometry_flags = packed_geometry >> 8;
  }
  if (e.valid_fields & 8)
    std::copy(b.begin() + 48, b.end(), e.attributes.begin());
  *out = e;
  return true;
}

struct ReturnR {
  uint32_t current_t_max_bits = 0, valid_fields = 0;
};
inline bool encode_return(const ReturnR &r, ReturnImage *out) {
  if (!out || (r.valid_fields & ~7u)) return false;
  ReturnImage b{};
  if (r.valid_fields & 1) put32(b.data(), r.current_t_max_bits);
  put32(b.data() + 4, r.valid_fields);
  *out = b;
  return true;
}
inline bool decode_return(const ReturnImage &b, ReturnR *out) {
  if (!out || !bytes_zero(b.data() + 8, 24)) return false;
  ReturnR r;
  r.valid_fields = get32(b.data() + 4);
  if (r.valid_fields & ~7u) return false;
  if (r.valid_fields & 1) r.current_t_max_bits = get32(b.data());
  *out = r;
  return true;
}

struct SimtHeader {
  uint32_t entry_count = 0, saved_live_mask = 0, saved_call_mask = 0;
};
inline bool simt_header_valid(const SimtHeader &h, uint32_t bound) {
  return h.entry_count && h.entry_count <= bound &&
         !(h.saved_call_mask & ~h.saved_live_mask);
}
inline bool encode_simt_header(const SimtHeader &h, uint32_t bound,
                               SimtHeaderImage *out) {
  if (!out || !simt_header_valid(h, bound)) return false;
  SimtHeaderImage b{};
  put32(b.data(), h.entry_count);
  put32(b.data() + 4, h.saved_live_mask);
  put32(b.data() + 8, h.saved_call_mask);
  *out = b;
  return true;
}
inline bool decode_simt_header(const SimtHeaderImage &b, uint32_t bound,
                               SimtHeader *out) {
  if (!out || get32(b.data() + 12)) return false;
  SimtHeader h;
  h.entry_count = get32(b.data());
  h.saved_live_mask = get32(b.data() + 4);
  h.saved_call_mask = get32(b.data() + 8);
  if (!simt_header_valid(h, bound)) return false;
  *out = h;
  return true;
}
inline bool simt_image_sizes(uint32_t entries, uint32_t bound, uint32_t *valid,
                             uint32_t *reserved) {
  if (!valid || !reserved || !entries || entries > bound ||
      bound > (std::numeric_limits<uint32_t>::max() - 16) / 24)
    return false;
  const uint32_t v = 16 + 24 * entries, b = 16 + 24 * bound;
  if (b > std::numeric_limits<uint32_t>::max() - 31) return false;
  *valid = v;
  *reserved = (b + 31) & ~31u;
  return true;
}
inline bool compact_simt_frame_sizes(uint32_t entries, uint32_t bound,
                                     uint32_t ceiling_frame_bytes,
                                     uint32_t *valid_control_bytes,
                                     uint32_t *layout_control_bytes,
                                     uint32_t *actual_frame_bytes) {
  uint32_t valid = 0, ceiling_control = 0;
  if (!valid_control_bytes || !layout_control_bytes || !actual_frame_bytes ||
      !simt_image_sizes(entries, bound, &valid, &ceiling_control) ||
      ceiling_frame_bytes < ceiling_control) {
    return false;
  }
  if (valid > std::numeric_limits<uint32_t>::max() - 31) return false;
  const uint32_t compact_control = (valid + 31) & ~31u;
  const uint32_t tail = ceiling_frame_bytes - ceiling_control;
  if (tail > std::numeric_limits<uint32_t>::max() - compact_control)
    return false;
  *valid_control_bytes = valid;
  *layout_control_bytes = compact_control;
  *actual_frame_bytes = tail + compact_control;
  return true;
}
inline bool encode_simt_record_at(const ControlRecord &r, uint32_t index,
                                  uint32_t entries, uint8_t *image,
                                  std::size_t bytes) {
  if (!image || index >= entries) return false;
  uint32_t valid, reserved;
  if (!simt_image_sizes(entries, entries, &valid, &reserved) || bytes < valid)
    return false;
  ControlRecordImage record;
  if (!encode_control_record(r, &record)) return false;
  std::copy(record.begin(), record.end(), image + 16 + 24 * index);
  return true;
}
inline bool decode_simt_record_at(const uint8_t *image, std::size_t bytes,
                                  uint32_t index, uint32_t entries,
                                  ControlRecord *out) {
  if (!image || !out || index >= entries) return false;
  uint32_t valid, reserved;
  if (!simt_image_sizes(entries, entries, &valid, &reserved) || bytes < valid)
    return false;
  ControlRecordImage record;
  std::copy(image + 16 + 24 * index, image + 16 + 24 * (index + 1),
            record.begin());
  return decode_control_record(record, out);
}

struct ResumeEntry {
  uint64_t reload_pc = 0, continue_pc = 0;
  uint32_t layout_offset = 0, layout_bytes = 0, frame_bytes = 0;
  uint16_t simt_record_bound = 0;
  uint8_t call_kind = 0;
};
struct ExecutableBounds {
  uint64_t code_base = 0, code_bytes = 0;
  uint32_t layout_table_bytes = 0;
};
inline bool address_in_range(uint64_t address, uint64_t base, uint64_t bytes) {
  return bytes && address >= base && address - base < bytes;
}
inline bool resume_entry_valid(const ResumeEntry &e,
                               const ExecutableBounds &b) {
  return (e.call_kind == 1 || e.call_kind == 2) && e.simt_record_bound &&
         e.frame_bytes >= 32 && !(e.frame_bytes & 31) && e.layout_bytes >= 32 &&
         e.layout_offset <= b.layout_table_bytes &&
         e.layout_bytes <= b.layout_table_bytes - e.layout_offset &&
         address_in_range(e.reload_pc, b.code_base, b.code_bytes) &&
         address_in_range(e.continue_pc, b.code_base, b.code_bytes);
}
inline bool encode_resume_entry(const ResumeEntry &e,
                                const ExecutableBounds &bounds,
                                ResumeEntryImage *out) {
  if (!out || !resume_entry_valid(e, bounds)) return false;
  ResumeEntryImage b{};
  put64(b.data(), e.reload_pc);
  put32(b.data() + 8, e.layout_offset);
  put32(b.data() + 12, e.layout_bytes);
  put32(b.data() + 16, e.frame_bytes);
  b[20] = uint8_t(e.simt_record_bound);
  b[21] = uint8_t(e.simt_record_bound >> 8);
  b[22] = e.call_kind;
  put64(b.data() + 24, e.continue_pc);
  *out = b;
  return true;
}
inline bool decode_resume_entry(const ResumeEntryImage &b,
                                const ExecutableBounds &bounds,
                                ResumeEntry *out) {
  if (!out || b[23]) return false;
  ResumeEntry e;
  e.reload_pc = get64(b.data());
  e.layout_offset = get32(b.data() + 8);
  e.layout_bytes = get32(b.data() + 12);
  e.frame_bytes = get32(b.data() + 16);
  e.simt_record_bound = uint16_t(b[20]) | (uint16_t(b[21]) << 8);
  e.call_kind = b[22];
  e.continue_pc = get64(b.data() + 24);
  if (!resume_entry_valid(e, bounds)) return false;
  *out = e;
  return true;
}

struct LayoutHeader {
  uint32_t item_count = 0, mask_rule_count = 0, items_offset = 0,
           rules_offset = 0, simt_reserved_bytes = 0, body_end = 0,
           parent_call_offset = 0;
};
inline bool layout_header_valid(const LayoutHeader &h, uint32_t layout_bytes,
                                uint32_t frame_bytes) {
  uint64_t items_end = uint64_t(h.items_offset) + uint64_t(h.item_count) * 32;
  uint64_t rules_end =
      uint64_t(h.rules_offset) + uint64_t(h.mask_rule_count) * 24;
  return layout_bytes >= 32 && frame_bytes >= 32 && !(frame_bytes & 31) &&
         h.items_offset >= 32 && h.rules_offset >= 32 &&
         items_end <= layout_bytes && rules_end <= layout_bytes &&
         (items_end <= h.rules_offset || rules_end <= h.items_offset) &&
         h.simt_reserved_bytes >= 32 && !(h.simt_reserved_bytes & 31) &&
         h.body_end <= frame_bytes - 8 && h.body_end >= h.simt_reserved_bytes &&
         (!h.parent_call_offset ||
          (h.parent_call_offset >= h.simt_reserved_bytes &&
           h.parent_call_offset <= h.body_end - 32));
}
inline bool encode_layout_header(const LayoutHeader &h, uint32_t layout_bytes,
                                 uint32_t frame_bytes, LayoutHeaderImage *out) {
  if (!out || !layout_header_valid(h, layout_bytes, frame_bytes)) return false;
  LayoutHeaderImage b{};
  put32(b.data(), h.item_count);
  put32(b.data() + 4, h.mask_rule_count);
  put32(b.data() + 8, h.items_offset);
  put32(b.data() + 12, h.rules_offset);
  put32(b.data() + 16, h.simt_reserved_bytes);
  put32(b.data() + 20, h.body_end);
  put32(b.data() + 24, h.parent_call_offset);
  *out = b;
  return true;
}
inline bool decode_layout_header(const LayoutHeaderImage &b,
                                 uint32_t layout_bytes, uint32_t frame_bytes,
                                 LayoutHeader *out) {
  if (!out || get32(b.data() + 28)) return false;
  LayoutHeader h;
  h.item_count = get32(b.data());
  h.mask_rule_count = get32(b.data() + 4);
  h.items_offset = get32(b.data() + 8);
  h.rules_offset = get32(b.data() + 12);
  h.simt_reserved_bytes = get32(b.data() + 16);
  h.body_end = get32(b.data() + 20);
  h.parent_call_offset = get32(b.data() + 24);
  if (!layout_header_valid(h, layout_bytes, frame_bytes)) return false;
  *out = h;
  return true;
}

struct LayoutItem {
  uint32_t offset = 0, source_index = 0, mask_rule_index = 0, restore_index = 0,
           aux_offset = 0;
  uint16_t element_bytes = 0, alignment = 0, source_kind = 0, flags = 0;
};
inline bool power_of_two(uint16_t value) {
  return value && !(value & (value - 1));
}
inline bool layout_item_valid(const LayoutItem &i, uint32_t rule_count,
                              uint32_t body_end) {
  uint64_t count = (i.flags & 1) ? 32 : 1,
           end = uint64_t(i.offset) + count * i.element_bytes;
  return i.element_bytes && power_of_two(i.alignment) &&
         !(i.offset & (i.alignment - 1)) && i.source_kind <= 4 &&
         !(i.flags & ~3u) && i.mask_rule_index < rule_count &&
         end <= body_end && (((i.flags & 2) != 0) == (i.aux_offset != 0)) &&
         (!(i.flags & 2) || i.aux_offset < body_end);
}
inline bool encode_layout_item(const LayoutItem &i, uint32_t rule_count,
                               uint32_t body_end, LayoutItemImage *out) {
  if (!out || !layout_item_valid(i, rule_count, body_end)) return false;
  LayoutItemImage b{};
  put32(b.data(), i.offset);
  b[4] = uint8_t(i.element_bytes);
  b[5] = uint8_t(i.element_bytes >> 8);
  b[6] = uint8_t(i.alignment);
  b[7] = uint8_t(i.alignment >> 8);
  put32(b.data() + 8, i.source_index);
  put32(b.data() + 12, i.mask_rule_index);
  b[16] = uint8_t(i.source_kind);
  b[17] = uint8_t(i.source_kind >> 8);
  b[18] = uint8_t(i.flags);
  b[19] = uint8_t(i.flags >> 8);
  put32(b.data() + 20, i.restore_index);
  put32(b.data() + 24, i.aux_offset);
  *out = b;
  return true;
}
inline bool decode_layout_item(const LayoutItemImage &b, uint32_t rule_count,
                               uint32_t body_end, LayoutItem *out) {
  if (!out || get32(b.data() + 28)) return false;
  LayoutItem i;
  i.offset = get32(b.data());
  i.element_bytes = uint16_t(b[4]) | (uint16_t(b[5]) << 8);
  i.alignment = uint16_t(b[6]) | (uint16_t(b[7]) << 8);
  i.source_index = get32(b.data() + 8);
  i.mask_rule_index = get32(b.data() + 12);
  i.source_kind = uint16_t(b[16]) | (uint16_t(b[17]) << 8);
  i.flags = uint16_t(b[18]) | (uint16_t(b[19]) << 8);
  i.restore_index = get32(b.data() + 20);
  i.aux_offset = get32(b.data() + 24);
  if (!layout_item_valid(i, rule_count, body_end)) return false;
  *out = i;
  return true;
}

struct MaskRule {
  uint8_t opcode = 0;
  uint32_t operand_a = 0, operand_b = 0, control_type = 0;
  uint64_t pc = 0;
};
inline bool mask_rule_valid(const MaskRule &r, uint32_t index,
                            uint32_t frame_bytes) {
  if (r.opcode > 7) return false;
  switch (r.opcode) {
    case 0:
      return !r.operand_b && !r.control_type && !r.pc;
    case 1:
    case 2:
      return !r.operand_a && !r.operand_b && !r.control_type && !r.pc;
    case 3:
      return !r.operand_a && !r.operand_b && r.control_type <= 1;
    case 4:
    case 5:
      return r.operand_a < index && r.operand_b < index && !r.control_type &&
             !r.pc;
    case 6:
      return r.operand_a < index && !r.operand_b && !r.control_type && !r.pc;
    case 7:
      return uint64_t(r.operand_a) + 4 <= frame_bytes && !r.operand_b &&
             !r.control_type && !r.pc;
  }
  return false;
}
inline bool encode_mask_rule(const MaskRule &r, uint32_t index,
                             uint32_t frame_bytes, MaskRuleImage *out) {
  if (!out || !mask_rule_valid(r, index, frame_bytes)) return false;
  MaskRuleImage b{};
  b[0] = r.opcode;
  put32(b.data() + 4, r.operand_a);
  put32(b.data() + 8, r.operand_b);
  put32(b.data() + 12, r.control_type);
  put64(b.data() + 16, r.pc);
  *out = b;
  return true;
}
inline bool decode_mask_rule(const MaskRuleImage &b, uint32_t index,
                             uint32_t frame_bytes, MaskRule *out) {
  if (!out || !bytes_zero(b.data() + 1, 3)) return false;
  MaskRule r;
  r.opcode = b[0];
  r.operand_a = get32(b.data() + 4);
  r.operand_b = get32(b.data() + 8);
  r.control_type = get32(b.data() + 12);
  r.pc = get64(b.data() + 16);
  if (!mask_rule_valid(r, index, frame_bytes)) return false;
  *out = r;
  return true;
}

static_assert(kContextWarpBytes + 32 * kContextLaneBytes == kContextBytes,
              "Context partition mismatch");

}  // namespace continuation
}  // namespace rtcore
#endif
