#ifndef RTCORE_CONTINUATION_CODEC_H
#define RTCORE_CONTINUATION_CODEC_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace rtcore {
namespace continuation {

// Explicit byte encodings; never sizeof(host_struct), alignment or host pointers.
constexpr std::size_t kPrivateBytes = 139;
constexpr std::size_t kRayBytes = 51;
constexpr std::size_t kAsOffset = 51;
constexpr std::size_t kInstanceOffset = 59;
constexpr std::size_t kFrontierOffset = 79;
constexpr std::size_t kFrontierBytes = 10;
constexpr std::size_t kContextWarpBytes = 64;
constexpr std::size_t kContextLaneBytes = 480;
constexpr std::size_t kContextBytes = kContextWarpBytes + 32 * kContextLaneBytes;
using PrivateImage = std::array<uint8_t, kPrivateBytes>;
using FooterImage = std::array<uint8_t, 8>;
using ControlRecordImage = std::array<uint8_t, 24>;

inline void put32(uint8_t *p, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) p[i] = uint8_t(v >> (8 * i));
}
inline uint32_t get32(const uint8_t *p) {
  uint32_t v = 0;
  for (unsigned i = 0; i < 4; ++i) v |= uint32_t(p[i]) << (8 * i);
  return v;
}
inline void put64(uint8_t *p, uint64_t v) {
  put32(p, uint32_t(v)); put32(p + 4, uint32_t(v >> 32));
}
inline uint64_t get64(const uint8_t *p) {
  return get32(p) | (uint64_t(get32(p + 4)) << 32);
}
inline uint32_t float_bits(float v) {
  static_assert(sizeof(float) == 4, "requires FP32 representation");
  uint32_t bits; std::memcpy(&bits, &v, 4); return bits;
}
inline float bits_float(uint32_t v) {
  float f; std::memcpy(&f, &v, 4); return f;
}

struct FrontierEntry {
  uint32_t block_index = 0;
  uint32_t near_t_bits = 0;
  uint8_t payload_kind = 0;
  uint8_t control = 0;
};

inline unsigned payload_bytes(uint8_t kind) {
  switch (kind) {
    case 0: case 3: case 4: return 64;
    case 1: return 128;
    default: return 0;
  }
}

// Builder/installation representability check, not a per-node AS bounds check.
inline bool make_block_reference(uint64_t base, uint64_t byte_offset,
                                 uint8_t kind, uint32_t *block,
                                 uint64_t *address) {
  const uint64_t bytes = payload_bytes(kind);
  const uint64_t extent = uint64_t(1) << 38;
  if (!block || !address || !bytes || (byte_offset & 63) ||
      byte_offset >= extent || bytes > extent - byte_offset ||
      base > std::numeric_limits<uint64_t>::max() - byte_offset ||
      base + byte_offset > std::numeric_limits<uint64_t>::max() - (bytes - 1))
    return false;
  *block = uint32_t(byte_offset >> 6);
  *address = base + byte_offset;
  return true;
}

inline bool encode_frontier(const FrontierEntry &entry, uint8_t *out) {
  if (!out || !payload_bytes(entry.payload_kind)) return false;
  put32(out, entry.block_index); put32(out + 4, entry.near_t_bits);
  out[8] = entry.payload_kind; out[9] = entry.control;
  return true;
}
inline bool decode_frontier(const uint8_t *in, FrontierEntry *out) {
  if (!in || !out || !payload_bytes(in[8])) return false;
  FrontierEntry decoded;
  decoded.block_index = get32(in); decoded.near_t_bits = get32(in + 4);
  decoded.payload_kind = in[8]; decoded.control = in[9];
  *out = decoded;
  return true;
}

struct PrivateState {
  std::array<float, 3> origin{{0, 0, 0}}, direction{{0, 0, 0}},
      inverse_direction{{0, 0, 0}};
  float t_min = 0, current_t_max = 0;
  uint32_t ray_flags = 0;
  uint8_t cull_mask = 0, instance_policy = 0, hot_valid = 0;
  uint64_t as_base = 0, instance_metadata_base = 0;
  uint32_t instance_index = 0, instance_custom_index = 0,
      instance_sbt_contribution = 0;
  std::array<FrontierEntry, 6> frontier;
};

// valid_mask is RequestControl input, not another persistent field in139B.
// Codec output is a serialization buffer, not a live backing store or traffic plan.
inline bool encode_private(const PrivateState &s, uint8_t valid_mask,
                           PrivateImage *out) {
  if (!out || (valid_mask & ~63u) || (s.hot_valid & ~3u)) return false;
  PrivateImage bytes{};
  for (unsigned i = 0; i < 3; ++i) {
    put32(&bytes[4*i], float_bits(s.origin[i]));
    put32(&bytes[12+4*i], float_bits(s.direction[i]));
    put32(&bytes[24+4*i], float_bits(s.inverse_direction[i]));
  }
  put32(&bytes[36], float_bits(s.t_min));
  put32(&bytes[40], float_bits(s.current_t_max));
  put32(&bytes[44], s.ray_flags);
  bytes[48] = s.cull_mask; bytes[49] = s.instance_policy; bytes[50] = s.hot_valid;
  put64(&bytes[kAsOffset], s.as_base);
  if (s.hot_valid & 2) {
    put64(&bytes[59], s.instance_metadata_base);
    put32(&bytes[67], s.instance_index);
    put32(&bytes[71], s.instance_custom_index);
    put32(&bytes[75], s.instance_sbt_contribution);
  }
  for (unsigned i = 0; i < 6; ++i)
    if ((valid_mask & (1u << i)) &&
        !encode_frontier(s.frontier[i], &bytes[79 + 10*i])) return false;
  *out = bytes;
  return true;
}

inline bool decode_private(const PrivateImage &bytes, uint8_t valid_mask,
                           PrivateState *out) {
  if (!out || (valid_mask & ~63u) || (bytes[50] & ~3u)) return false;
  PrivateState s;
  for (unsigned i = 0; i < 3; ++i) {
    s.origin[i] = bits_float(get32(&bytes[4*i]));
    s.direction[i] = bits_float(get32(&bytes[12+4*i]));
    s.inverse_direction[i] = bits_float(get32(&bytes[24+4*i]));
  }
  s.t_min = bits_float(get32(&bytes[36]));
  s.current_t_max = bits_float(get32(&bytes[40]));
  s.ray_flags = get32(&bytes[44]);
  s.cull_mask = bytes[48]; s.instance_policy = bytes[49]; s.hot_valid = bytes[50];
  s.as_base = get64(&bytes[51]);
  if (s.hot_valid & 2) {
    s.instance_metadata_base = get64(&bytes[59]);
    s.instance_index = get32(&bytes[67]);
    s.instance_custom_index = get32(&bytes[71]);
    s.instance_sbt_contribution = get32(&bytes[75]);
  }
  for (unsigned i = 0; i < 6; ++i)
    if ((valid_mask & (1u << i)) &&
        !decode_frontier(&bytes[79 + 10*i], &s.frontier[i])) return false;
  *out = s;
  return true;
}

struct FrameView {
  uint64_t frame_base = 0, footer_address = 0;
  uint32_t restored_top = 0, frame_bytes = 0, resume_entry = 0;
};

inline bool encode_footer(uint32_t size, uint32_t entry, FooterImage *out) {
  if (!out || size < 32 || (size & 31)) return false;
  FooterImage bytes; put32(bytes.data(), size); put32(bytes.data()+4, entry);
  *out = bytes; return true;
}

inline bool decode_footer(uint64_t stack_base, uint32_t stack_capacity,
                          uint32_t top, const FooterImage &in,
                          uint32_t entry_count, FrameView *out) {
  if (!out || top < 8 || top > stack_capacity || (top & 31) ||
      stack_base > std::numeric_limits<uint64_t>::max() - top) return false;
  const uint32_t size = get32(in.data()), entry = get32(in.data()+4);
  if (size < 32 || (size & 31) || size > top || entry >= entry_count) return false;
  FrameView v;
  v.frame_base = stack_base + top - size; v.footer_address = stack_base + top - 8;
  v.restored_top = top - size; v.frame_bytes = size; v.resume_entry = entry;
  *out = v; return true;
}

inline bool lane_context_address(uint64_t base, unsigned lane,
                                 uint64_t *out) {
  if (!out || lane >= 32 ||
      base > std::numeric_limits<uint64_t>::max() - (kContextBytes-1)) return false;
  *out = base + 64 + lane*kContextLaneBytes; return true;
}

struct ControlRecord {
  uint64_t next_pc = 0, reconvergence_pc = 0;
  uint32_t lane_mask = 0, control = 0;
};

inline bool control_record_valid(const ControlRecord &r) {
  const unsigned reconvergence_kind = (r.control >> 1) & 3;
  return !(r.control & ~7u) && reconvergence_kind != 3 &&
      (reconvergence_kind == 1 || r.reconvergence_pc == 0);
}
inline bool encode_control_record(const ControlRecord &r,
                                  ControlRecordImage *out) {
  if (!out || !control_record_valid(r)) return false;
  ControlRecordImage b;
  put64(b.data(), r.next_pc); put64(b.data()+8, r.reconvergence_pc);
  put32(b.data()+16, r.lane_mask); put32(b.data()+20, r.control);
  *out = b; return true;
}
inline bool decode_control_record(const ControlRecordImage &in,
                                  ControlRecord *out) {
  if (!out) return false;
  ControlRecord r;
  r.next_pc = get64(in.data()); r.reconvergence_pc = get64(in.data()+8);
  r.lane_mask = get32(in.data()+16); r.control = get32(in.data()+20);
  if (!control_record_valid(r)) return false;
  *out = r; return true;
}

static_assert(kFrontierOffset + 6*kFrontierBytes == kPrivateBytes,
              "private139 partition mismatch");
static_assert(kContextBytes == 15424, "Context field map mismatch");

} // namespace continuation
} // namespace rtcore
#endif
