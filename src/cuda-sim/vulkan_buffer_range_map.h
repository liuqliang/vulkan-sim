#ifndef VULKAN_BUFFER_RANGE_MAP_H
#define VULKAN_BUFFER_RANGE_MAP_H

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <utility>

// Host-only GPU-address-to-native-buffer index. Callers retain their existing
// memory-space lock and own the native storage. Boundaries describe the legacy
// 16-byte overwrite units; they are not simulated cache lines or GPU resources.
class vulkan_buffer_range_map {
 public:
  typedef uint64_t address_type;
  static const address_type block_size = 16;

  void bind(void *host, size_t bytes, address_type base) {
    if (bytes == 0 || (base & (block_size - 1)) != 0) return;
    // Legacy unaligned keys can never match a query rounded down to 16 bytes.
    const address_type last = base +
        (static_cast<address_type>(bytes - 1) & ~(block_size - 1));
    range value = {last, static_cast<unsigned char *>(host), base, bytes};
    if (last >= base) {
      replace(base, last, value);
    } else {
      // Preserve finite address-wrap bindings and their original allocation
      // identity. Checked reads still reject starts below that identity.
      replace(base, std::numeric_limits<address_type>::max() &
                        ~(block_size - 1), value);
      replace(0, last, value);
    }
  }

  bool find(address_type addr, void **host) const {
    const range *value = lookup(addr);
    if (value == NULL) return false;
    *host = value->host + (addr - value->allocation_base);
    return true;
  }

  bool read(address_type addr, size_t bytes, void *destination) const {
    if (bytes == 0) return true;
    if (destination == NULL) return false;
    const range *first = lookup(addr);
    if (first == NULL || addr < first->allocation_base) return false;
    const address_type allocation_offset = addr - first->allocation_base;
    if (allocation_offset > first->allocation_size ||
        bytes > first->allocation_size - allocation_offset) return false;
    const address_type allocation_base = first->allocation_base;
    size_t remaining = bytes;
    size_t copied = 0;
    while (remaining != 0) {
      const range *value = lookup(addr);
      if (value == NULL || value->allocation_base != allocation_base)
        return false;
      const address_type offset = addr - value->allocation_base;
      size_t count = remaining;
      // Keep the original copy order, including defined in-place transfers
      // whose destination aliases a later 16-byte source block.
      const size_t block_remaining = block_size - (addr & (block_size - 1));
      if (count > block_remaining) count = block_remaining;
      if (count > value->allocation_size - offset)
        count = static_cast<size_t>(value->allocation_size - offset);
      std::memcpy(static_cast<unsigned char *>(destination) + copied,
                  value->host + offset, count);
      copied += count;
      remaining -= count;
      addr += count;
    }
    return true;
  }

  void unbind(address_type base) {
    auto it = ranges_.lower_bound(base);
    while (it != ranges_.end() && it->second.allocation_base == base)
      it = ranges_.erase(it);
  }

  size_t range_count() const { return ranges_.size(); }

 private:
  struct range {
    address_type last_block;
    unsigned char *host;
    address_type allocation_base;
    size_t allocation_size;
  };
  typedef std::map<address_type, range> range_map;
  range_map ranges_;

  const range *lookup(address_type addr) const {
    const address_type block = addr & ~(block_size - 1);
    range_map::const_iterator it = ranges_.upper_bound(block);
    if (it == ranges_.begin()) return NULL;
    --it;
    if (it->second.last_block < block ||
        addr - it->second.allocation_base >= it->second.allocation_size)
      return NULL;
    return &it->second;
  }

  void replace(address_type first, address_type last, range value) {
    range_map::iterator it = ranges_.lower_bound(first);
    if (it != ranges_.begin()) {
      range_map::iterator previous = it;
      --previous;
      if (previous->second.last_block >= first) it = previous;
    }
    while (it != ranges_.end() && it->first <= last) {
      const address_type old_first = it->first;
      const range old = it->second;
      it = ranges_.erase(it);
      if (old_first < first) {
        range left = old;
        left.last_block = first - block_size;
        ranges_.insert(std::make_pair(old_first, left));
      }
      if (old.last_block > last) {
        ranges_.insert(std::make_pair(last + block_size, old));
        break;
      }
    }
    value.last_block = last;
    ranges_[first] = value;
  }
};

#endif
