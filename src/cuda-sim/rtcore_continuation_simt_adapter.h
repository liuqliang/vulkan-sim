#ifndef RTCORE_CONTINUATION_SIMT_ADAPTER_H
#define RTCORE_CONTINUATION_SIMT_ADAPTER_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "rtcore_continuation_context_codec.h"

namespace rtcore {
namespace continuation {

enum PostDominatorReconvergence {
  POSTDOM_RECONVERGENCE_NONE = 0,
  POSTDOM_RECONVERGENCE_ADDRESS = 1,
  POSTDOM_RECONVERGENCE_RETURN = 2,
};

struct PostDominatorEntry {
  uint64_t next_pc = 0;
  uint64_t reconvergence_pc = 0;
  uint32_t lane_mask = 0;
  bool call_boundary = false;
  PostDominatorReconvergence reconvergence = POSTDOM_RECONVERGENCE_NONE;
};

struct PostDominatorState {
  uint32_t saved_live_mask = 0;
  uint32_t saved_call_mask = 0;
  std::vector<PostDominatorEntry> entries;
};

inline bool code_address_valid(uint64_t address, uint64_t code_base,
                               uint64_t code_bytes) {
  return code_bytes && address >= code_base && address - code_base < code_bytes;
}

inline bool postdominator_entry_valid(const PostDominatorEntry &entry,
                                      uint32_t saved_live_mask,
                                      uint64_t code_base, uint64_t code_bytes) {
  if (!entry.lane_mask || (entry.lane_mask & ~saved_live_mask) ||
      !code_address_valid(entry.next_pc, code_base, code_bytes)) {
    return false;
  }
  if (entry.reconvergence == POSTDOM_RECONVERGENCE_ADDRESS) {
    return code_address_valid(entry.reconvergence_pc, code_base, code_bytes);
  }
  return (entry.reconvergence == POSTDOM_RECONVERGENCE_NONE ||
          entry.reconvergence == POSTDOM_RECONVERGENCE_RETURN) &&
         entry.reconvergence_pc == 0;
}

// Serialize a semantic POST_DOMINATOR image.  The current calling path is the
// final record and is redirected to continue_pc in the serialized copy only.
// The caller's live state is not modified until a later ownership handoff.
inline bool export_postdominator_control(
    const PostDominatorState &state, uint64_t continue_pc, uint64_t code_base,
    uint64_t code_bytes, uint32_t record_bound, uint8_t *image,
    std::size_t image_bytes, uint32_t *valid_bytes) {
  if (!image || !valid_bytes || state.entries.empty() ||
      state.entries.size() > record_bound || !state.saved_call_mask ||
      (state.saved_call_mask & ~state.saved_live_mask) ||
      state.entries.back().lane_mask != state.saved_call_mask ||
      !code_address_valid(continue_pc, code_base, code_bytes)) {
    return false;
  }

  uint32_t required = 0, reserved = 0;
  if (!simt_image_sizes(static_cast<uint32_t>(state.entries.size()),
                        record_bound, &required, &reserved) ||
      image_bytes < required) {
    return false;
  }

  std::vector<uint8_t> encoded(required, 0);
  SimtHeader header;
  header.entry_count = static_cast<uint32_t>(state.entries.size());
  header.saved_live_mask = state.saved_live_mask;
  header.saved_call_mask = state.saved_call_mask;
  SimtHeaderImage header_image;
  if (!encode_simt_header(header, record_bound, &header_image)) return false;
  std::copy(header_image.begin(), header_image.end(), encoded.begin());

  for (uint32_t index = 0; index < header.entry_count; ++index) {
    PostDominatorEntry entry = state.entries[index];
    if (index + 1 == header.entry_count) entry.next_pc = continue_pc;
    if (!postdominator_entry_valid(entry, state.saved_live_mask, code_base,
                                   code_bytes)) {
      return false;
    }
    ControlRecord record;
    record.next_pc = entry.next_pc;
    record.lane_mask = entry.lane_mask;
    record.control = entry.call_boundary ? 1 : 0;
    if (entry.reconvergence == POSTDOM_RECONVERGENCE_ADDRESS) {
      record.reconvergence_pc = entry.reconvergence_pc;
      record.control |= 2;
    } else if (entry.reconvergence == POSTDOM_RECONVERGENCE_RETURN) {
      record.control |= 4;
    }
    if (!encode_simt_record_at(record, index, header.entry_count,
                               encoded.data(), encoded.size())) {
      return false;
    }
  }

  std::copy(encoded.begin(), encoded.end(), image);
  *valid_bytes = required;
  return true;
}

// Decode into a temporary semantic state and publish it only after every
// record passes validation.  This gives CF_WRITE/CF_RESUME an atomic install
// target rather than partially mutating live SIMT control on malformed input.
inline bool import_postdominator_control(
    const uint8_t *image, std::size_t image_bytes, uint64_t code_base,
    uint64_t code_bytes, uint32_t record_bound, uint32_t allowed_live_mask,
    PostDominatorState *out) {
  if (!image || !out || !code_bytes) return false;

  SimtHeaderImage header_image;
  if (image_bytes < header_image.size()) return false;
  std::copy(image, image + header_image.size(), header_image.begin());
  SimtHeader header;
  if (!decode_simt_header(header_image, record_bound, &header) ||
      !header.saved_call_mask ||
      (header.saved_live_mask & ~allowed_live_mask)) {
    return false;
  }

  uint32_t required = 0, reserved = 0;
  if (!simt_image_sizes(header.entry_count, record_bound, &required,
                        &reserved) ||
      image_bytes < required) {
    return false;
  }

  PostDominatorState decoded;
  decoded.saved_live_mask = header.saved_live_mask;
  decoded.saved_call_mask = header.saved_call_mask;
  decoded.entries.reserve(header.entry_count);
  for (uint32_t index = 0; index < header.entry_count; ++index) {
    ControlRecord record;
    if (!decode_simt_record_at(image, required, index, header.entry_count,
                               &record)) {
      return false;
    }
    PostDominatorEntry entry;
    entry.next_pc = record.next_pc;
    entry.lane_mask = record.lane_mask;
    entry.call_boundary = (record.control & 1) != 0;
    const unsigned kind = (record.control >> 1) & 3;
    if (kind == 0) {
      entry.reconvergence = POSTDOM_RECONVERGENCE_NONE;
    } else if (kind == 1) {
      entry.reconvergence = POSTDOM_RECONVERGENCE_ADDRESS;
      entry.reconvergence_pc = record.reconvergence_pc;
    } else if (kind == 2) {
      entry.reconvergence = POSTDOM_RECONVERGENCE_RETURN;
    } else {
      return false;
    }
    if (!postdominator_entry_valid(entry, header.saved_live_mask, code_base,
                                   code_bytes)) {
      return false;
    }
    decoded.entries.push_back(entry);
  }
  if (decoded.entries.back().lane_mask != decoded.saved_call_mask) return false;

  *out = decoded;
  return true;
}

}  // namespace continuation
}  // namespace rtcore

#endif
