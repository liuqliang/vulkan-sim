#ifndef RTCORE_V05_METADATA_SIDECAR_H
#define RTCORE_V05_METADATA_SIDECAR_H
// Default-off publication helper, not a runtime host-query fallback.
// H bytes have no object identity/generation. Build identity remains V.
#include "rtcore_v05_genrt_replay_metadata.h"
#include <array>
#include <vector>
namespace rtcore { namespace v05 { namespace metadata_sidecar {
struct descriptor_v1 {
  uint64_t root_byte_offset, as_bytes, parent_base;
  uint8_t root_kind, as_type;
};
struct directory_entry_v1 { uint64_t as_base, descriptor_address; };
struct publication_v1 {
  std::array<uint8_t,32> descriptor;
  std::vector<uint8_t> parents;
};
bool encode_descriptor(const descriptor_v1&, std::array<uint8_t,32>*);
bool decode_descriptor(const uint8_t*, descriptor_v1*);
bool encode_parent(const genrt_replay::parent_record_v0&, uint64_t as_bytes,
                   uint64_t root_offset, std::array<uint8_t,8>*);
bool decode_parent(const uint8_t*, uint64_t payload_offset, uint64_t as_bytes,
                   uint64_t root_offset, short_stack::parent_edge_v0*);
bool build_publication(const genrt_replay::image_view_v0&, uint64_t parent_base,
                       publication_v1*);
bool build_directory(std::vector<directory_entry_v1>, std::vector<uint8_t>*);
}}}
#endif
