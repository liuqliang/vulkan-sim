#ifndef RTCORE_CONTINUATION_RESOURCES_H
#define RTCORE_CONTINUATION_RESOURCES_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "rtcore_continuation_codec.h"

namespace rtcore {
namespace continuation {

// These components deliberately use fixed arrays.  They model the finite
// storage and ports named by the detached-continuation contract; none of the
// arrays is a host-side substitute for an unbounded hardware queue.

class DispatchTable {
 public:
  enum State { free = 0, loading = 1, valid = 2, retiring = 3 };
  enum Result { ok, bad_slot, bad_state, bad_input, port_busy, waiting };
  using Row = std::array<uint8_t, 48>;
  struct ReadFlight {
    Row row{};
    uint32_t tag = 0;
    uint64_t ready_cycle = 0;
    bool used = false;
  };

  DispatchTable()
      : rows_{}, reads_{}, read_used_(false), write_used_(false),
        has_cycle_(false), cycle_(0) {}

  bool begin_cycle(uint64_t cycle) {
    if (has_cycle_ && cycle < cycle_) return false;
    if (!has_cycle_ || cycle > cycle_) {
      read_used_ = false;
      write_used_ = false;
    }
    has_cycle_ = true;
    cycle_ = cycle;
    return true;
  }

  static State state(const Row &row) { return State(row[35]); }
  static uint64_t launch_association(const Row &row) {
    return get64(row.data());
  }
  static uint64_t bootstrap_pc(const Row &row) {
    return get64(row.data() + 8);
  }
  static uint8_t task_refs(const Row &row) { return row[32]; }
  static uint8_t prepare_refs(const Row &row) { return row[33]; }
  static uint8_t reader_refs(const Row &row) { return row[34]; }

  Result register_loading(unsigned slot, uint64_t launch_association,
                          uint64_t bootstrap_pc, uint64_t metadata_base,
                          uint16_t registers_per_lane,
                          uint16_t simt_entries,
                          uint32_t shared_bytes_per_segment,
                          uint32_t metadata_bytes) {
    if (slot >= rows_.size()) return bad_slot;
    if (state(rows_[slot]) != free) return bad_state;
    // PC zero is a valid kernel entry in the Simulator instruction address
    // space.  The launch association and metadata address provide the row's
    // non-null identity; rejecting bootstrap_pc==0 permanently prevents a
    // continuation kernel at the first assembled instruction from publishing.
    if (!launch_association || !metadata_base ||
        !registers_per_lane || !simt_entries || simt_entries > 32 ||
        metadata_bytes != 96)
      return bad_input;
    Row row{};
    put64(row.data(), launch_association);
    put64(row.data() + 8, bootstrap_pc);
    put64(row.data() + 16, metadata_base);
    row[24] = uint8_t(registers_per_lane);
    row[25] = uint8_t(registers_per_lane >> 8);
    row[26] = uint8_t(simt_entries);
    row[27] = uint8_t(simt_entries >> 8);
    put32(row.data() + 28, shared_bytes_per_segment);
    put32(row.data() + 36, metadata_bytes);
    row[35] = loading;
    return write(slot, row);
  }

  Result publish(unsigned slot) {
    if (slot >= rows_.size()) return bad_slot;
    if (state(rows_[slot]) != loading) return bad_state;
    Row row = rows_[slot];
    row[35] = valid;
    return write(slot, row);
  }

  Result acquire_task(unsigned slot) { return change_ref(slot, 32, true, 64); }
  Result release_task(unsigned slot) { return change_ref(slot, 32, false, 64); }
  Result acquire_prepare(unsigned slot) { return change_ref(slot, 33, true, 1); }
  Result release_prepare(unsigned slot) { return change_ref(slot, 33, false, 1); }
  Result acquire_reader(unsigned slot) { return change_ref(slot, 34, true, 4); }
  Result release_reader(unsigned slot) { return change_ref(slot, 34, false, 4); }

  Result begin_retire(unsigned slot) {
    if (slot >= rows_.size()) return bad_slot;
    if (state(rows_[slot]) != valid) return bad_state;
    Row row = rows_[slot];
    row[35] = retiring;
    return write(slot, row);
  }

  Result recycle(unsigned slot) {
    if (slot >= rows_.size()) return bad_slot;
    const Row &old = rows_[slot];
    if (state(old) != retiring) return bad_state;
    if (task_refs(old) || prepare_refs(old) || reader_refs(old)) return waiting;
    return write(slot, Row{});
  }

  // The descriptor SRAM is fully pipelined at II=1, but returned data is
  // visible two cycles after the read-port grant.  `tag` names the finite
  // consumer-side return association; it is not a host pointer.
  Result issue_read(unsigned slot, uint32_t tag) {
    if (slot >= rows_.size()) return bad_slot;
    if (!has_cycle_ || read_used_) return port_busy;
    for (const auto &flight : reads_)
      if (flight.used && flight.tag == tag) return bad_input;
    for (auto &flight : reads_) {
      if (flight.used) continue;
      flight.row = rows_[slot];
      flight.tag = tag;
      flight.ready_cycle = cycle_ + 2;
      flight.used = true;
      read_used_ = true;
      return ok;
    }
    return waiting;
  }

  Result take_read(uint32_t tag, Row *out) {
    if (!out) return bad_input;
    if (!has_cycle_) return waiting;
    for (auto &flight : reads_) {
      if (!flight.used || flight.tag != tag) continue;
      if (cycle_ < flight.ready_cycle) return waiting;
      *out = flight.row;
      flight = ReadFlight();
      return ok;
    }
    return bad_input;
  }

  unsigned active_rows() const {
    unsigned count = 0;
    for (const auto &row : rows_) count += state(row) != free;
    return count;
  }
  unsigned pending_reads() const {
    unsigned count = 0;
    for (const auto &flight : reads_) count += flight.used;
    return count;
  }

  // Inspection only: this path consumes no modeled port and must not be used
  // by a production consumer as a zero-latency descriptor read.
  const Row *peek(unsigned slot) const {
    return slot < rows_.size() ? &rows_[slot] : nullptr;
  }

 private:
  Result write(unsigned slot, const Row &row) {
    if (!has_cycle_ || write_used_) return port_busy;
    rows_[slot] = row;
    write_used_ = true;
    return ok;
  }

  Result change_ref(unsigned slot, unsigned offset, bool increment,
                    unsigned limit) {
    if (slot >= rows_.size()) return bad_slot;
    const State current = state(rows_[slot]);
    if ((increment && current != valid) ||
        (!increment && current != valid && current != retiring))
      return bad_state;
    const uint8_t old = rows_[slot][offset];
    if ((increment && old >= limit) || (!increment && old == 0))
      return increment ? waiting : bad_state;
    Row row = rows_[slot];
    row[offset] = uint8_t(increment ? old + 1 : old - 1);
    return write(slot, row);
  }

  std::array<Row, 64> rows_;
  // II=1 and latency=2 require two return associations to avoid turning the
  // latency into an artificial issue interval.
  std::array<ReadFlight, 2> reads_;
  bool read_used_, write_used_, has_cycle_;
  uint64_t cycle_;
};

class RtAdmissionPool {
 public:
  enum StartKind { new_trace = 0, resume_trace = 1 };
  enum Result { ok, bad_header, bad_state, bad_input, port_busy, full, waiting };

  struct Header {
    uint16_t boundary_slot = 0;
    uint8_t start_kind = 0, flags = 0;
    uint32_t round_mask = 0, to_load_mask = 0, arrived_mask = 0,
             terminal_mask = 0;
    bool used = false, return_published = false;
  };
  struct Request {
    uint8_t header = 0, lane = 0;
    bool used = false, publication_complete = false, terminal = false;
  };

  RtAdmissionPool()
      : headers_{}, requests_{}, header_used_(false), loader_used_(false),
        arrival_used_(false), has_cycle_(false), cycle_(0), header_rr_(0),
        request_rr_(0) {}

  bool begin_cycle(uint64_t cycle) {
    if (has_cycle_ && cycle < cycle_) return false;
    if (!has_cycle_ || cycle > cycle_) {
      header_used_ = false;
      loader_used_ = false;
      arrival_used_ = false;
    }
    has_cycle_ = true;
    cycle_ = cycle;
    return true;
  }

  Result allocate_header(unsigned boundary_slot, StartKind start,
                         uint32_t mask, unsigned *header_out) {
    if (!header_out || boundary_slot >= 64 || !mask || start > resume_trace)
      return bad_input;
    if (!has_cycle_ || header_used_) return port_busy;
    for (unsigned n = 0; n < headers_.size(); ++n) {
      const unsigned index = (header_rr_ + n) % headers_.size();
      if (!headers_[index].used) {
        Header h;
        h.boundary_slot = uint16_t(boundary_slot);
        h.start_kind = uint8_t(start);
        h.round_mask = mask;
        h.to_load_mask = mask;
        h.used = true;
        headers_[index] = h;
        header_rr_ = (index + 1) % headers_.size();
        header_used_ = true;
        *header_out = index;
        return ok;
      }
    }
    return full;
  }

  bool header_capacity_available() const {
    for (const auto &header : headers_)
      if (!header.used) return true;
    return false;
  }

  // Exactly one request-control/private pair may be initialized per SM cycle.
  Result load_one(unsigned *request_out) {
    if (!request_out) return bad_input;
    if (!has_cycle_ || loader_used_) return port_busy;
    unsigned request = requests_.size();
    for (unsigned n = 0; n < requests_.size(); ++n) {
      const unsigned index = (request_rr_ + n) % requests_.size();
      if (!requests_[index].used) {
        request = index;
        break;
      }
    }
    if (request == requests_.size()) return full;
    for (unsigned n = 0; n < headers_.size(); ++n) {
      const unsigned header = (header_rr_ + n) % headers_.size();
      Header &h = headers_[header];
      if (!h.used || !h.to_load_mask) continue;
      unsigned lane = 0;
      while (!(h.to_load_mask & (uint32_t(1) << lane))) ++lane;
      h.to_load_mask &= ~(uint32_t(1) << lane);
      requests_[request].used = true;
      requests_[request].header = uint8_t(header);
      requests_[request].lane = uint8_t(lane);
      request_rr_ = (request + 1) % requests_.size();
      header_rr_ = (header + 1) % headers_.size();
      loader_used_ = true;
      *request_out = request;
      return ok;
    }
    return waiting;
  }

  Result publish_request(unsigned request, bool terminal) {
    if (request >= requests_.size()) return bad_input;
    Request &r = requests_[request];
    if (!r.used || r.publication_complete) return bad_state;
    r.publication_complete = true;
    r.terminal = terminal;
    return ok;
  }

  // Exactly one published lane is aggregated and released per SM cycle.
  Result aggregate_one(unsigned *header_out) {
    if (!header_out) return bad_input;
    if (!has_cycle_ || arrival_used_) return port_busy;
    for (unsigned n = 0; n < requests_.size(); ++n) {
      const unsigned index = (request_rr_ + n) % requests_.size();
      Request &r = requests_[index];
      if (!r.used || !r.publication_complete) continue;
      Header &h = headers_[r.header];
      if (!h.used || (h.arrived_mask & (uint32_t(1) << r.lane)))
        return bad_state;
      const uint32_t bit = uint32_t(1) << r.lane;
      h.arrived_mask |= bit;
      if (r.terminal) h.terminal_mask |= bit;
      *header_out = r.header;
      r = Request();
      request_rr_ = (index + 1) % requests_.size();
      arrival_used_ = true;
      return ok;
    }
    return waiting;
  }

  bool return_ready(unsigned header) const {
    return header < headers_.size() && headers_[header].used &&
           headers_[header].to_load_mask == 0 &&
           headers_[header].arrived_mask == headers_[header].round_mask;
  }

  Result publish_return(unsigned header) {
    if (header >= headers_.size()) return bad_header;
    Header &h = headers_[header];
    if (!h.used) return bad_state;
    if (!return_ready(header)) return waiting;
    h.return_published = true;
    return ok;
  }

  Result recycle_header(unsigned header) {
    if (header >= headers_.size()) return bad_header;
    if (!headers_[header].used || !headers_[header].return_published)
      return bad_state;
    headers_[header] = Header();
    return ok;
  }

  const Header *header(unsigned index) const {
    return index < headers_.size() ? &headers_[index] : nullptr;
  }
  const Request *request(unsigned index) const {
    return index < requests_.size() ? &requests_[index] : nullptr;
  }
  unsigned active_headers() const {
    unsigned count = 0;
    for (const auto &h : headers_) count += h.used;
    return count;
  }
  unsigned active_requests() const {
    unsigned count = 0;
    for (const auto &r : requests_) count += r.used;
    return count;
  }

 private:
  std::array<Header, 32> headers_;
  std::array<Request, 256> requests_;
  bool header_used_, loader_used_, arrival_used_, has_cycle_;
  uint64_t cycle_;
  unsigned header_rr_, request_rr_;
};

class PrivateStateStore {
 public:
  enum Group { ray = 0, as = 1, instance = 2, frontier = 3 };
  enum Result { ok, bad_input, port_busy, waiting };
  struct ReadFlight {
    std::array<uint8_t, 60> data{};
    uint32_t tag = 0;
    uint64_t ready_cycle = 0;
    uint8_t bytes = 0;
    bool used = false;
  };

  PrivateStateStore() : rows_{}, bank_cycles_{}, reads_{} {
    for (auto &group : bank_cycles_)
      group.fill(std::numeric_limits<uint64_t>::max());
  }

  static unsigned group_offset(Group group) {
    const unsigned offsets[] = {0, unsigned(kAsOffset), unsigned(kInstanceOffset),
                                unsigned(kFrontierOffset)};
    return offsets[group];
  }
  static unsigned group_bytes(Group group) {
    const unsigned bytes[] = {unsigned(kRayBytes), 8, 20, 60};
    return bytes[group];
  }
  static unsigned group_banks(Group group) {
    const unsigned banks[] = {4, 4, 2, 8};
    return banks[group];
  }

  // Each group bank is II=1 with a two-cycle read latency.  A fixed return
  // association is reserved before the bank port is consumed.
  Result issue_read(uint64_t cycle, Group group, unsigned request,
                    uint32_t tag) {
    if (!valid(group, request)) return bad_input;
    for (const auto &flight : reads_)
      if (flight.used && flight.tag == tag) return bad_input;
    ReadFlight *free_flight = nullptr;
    for (auto &flight : reads_)
      if (!flight.used) {
        free_flight = &flight;
        break;
      }
    if (!free_flight) return waiting;
    if (!take_port(cycle, group, request)) return port_busy;
    const unsigned offset = group_offset(group);
    free_flight->tag = tag;
    free_flight->ready_cycle = cycle + 2;
    free_flight->bytes = uint8_t(group_bytes(group));
    free_flight->used = true;
    for (unsigned i = 0; i < group_bytes(group); ++i)
      free_flight->data[i] = rows_[request][offset + i];
    return ok;
  }

  Result take_read(uint64_t cycle, uint32_t tag, uint8_t *out,
                   unsigned out_bytes) {
    if (!out) return bad_input;
    for (auto &flight : reads_) {
      if (!flight.used || flight.tag != tag) continue;
      if (cycle < flight.ready_cycle) return waiting;
      if (out_bytes < flight.bytes) return bad_input;
      for (unsigned i = 0; i < flight.bytes; ++i) out[i] = flight.data[i];
      flight = ReadFlight();
      return ok;
    }
    return bad_input;
  }

  Result write(uint64_t cycle, Group group, unsigned request,
               const uint8_t *data, const uint8_t *byte_mask,
               unsigned input_bytes) {
    if (!valid(group, request) || !data || !byte_mask ||
        input_bytes < group_bytes(group))
      return bad_input;
    if (!take_port(cycle, group, request)) return port_busy;
    const unsigned offset = group_offset(group);
    for (unsigned i = 0; i < group_bytes(group); ++i)
      if (byte_mask[i]) rows_[request][offset + i] = data[i];
    return ok;
  }

  const PrivateImage *peek(unsigned request) const {
    return request < rows_.size() ? &rows_[request] : nullptr;
  }
  unsigned pending_reads() const {
    unsigned count = 0;
    for (const auto &flight : reads_) count += flight.used;
    return count;
  }

 private:
  bool valid(Group group, unsigned request) const {
    return group <= frontier && request < rows_.size();
  }
  bool take_port(uint64_t cycle, Group group, unsigned request) {
    const unsigned bank = request % group_banks(group);
    if (bank_cycles_[group][bank] == cycle) return false;
    bank_cycles_[group][bank] = cycle;
    return true;
  }

  std::array<PrivateImage, 256> rows_;
  // Eight is the largest group bank count; unused cells stay inert.
  std::array<std::array<uint64_t, 8>, 4> bank_cycles_;
  // At most 18 group-bank reads can issue per cycle; two stages retain II=1.
  std::array<ReadFlight, 36> reads_;
};

class RegisterIntervalAllocator {
 public:
  enum Result { ok, bad_input, full, bad_owner };
  struct Allocation {
    uint32_t base = 0, length = 0, owner = 0;
    bool used = false;
  };

  explicit RegisterIntervalAllocator(uint32_t registers32)
      : capacity_(registers32), allocations_{} {}

  Result allocate(uint32_t owner, uint32_t registers_per_lane,
                  Allocation *out) {
    if (!out || !owner || !registers_per_lane) return bad_input;
    const uint64_t raw = uint64_t(registers_per_lane) * 32;
    const uint64_t rounded = (raw + 127) & ~uint64_t(127);
    if (rounded > capacity_) return full;
    for (const auto &a : allocations_)
      if (a.used && a.owner == owner) return bad_owner;
    int free_record = -1;
    for (unsigned i = 0; i < allocations_.size(); ++i)
      if (!allocations_[i].used) { free_record = int(i); break; }
    if (free_record < 0) return full;
    uint32_t cursor = 0;
    while (cursor + rounded <= capacity_) {
      uint32_t next = capacity_;
      bool overlap = false;
      for (const auto &a : allocations_) {
        if (!a.used) continue;
        if (cursor < a.base + a.length && cursor + rounded > a.base) {
          overlap = true;
          next = a.base + a.length;
          break;
        }
      }
      if (!overlap) {
        Allocation a;
        a.base = cursor;
        a.length = uint32_t(rounded);
        a.owner = owner;
        a.used = true;
        allocations_[free_record] = a;
        *out = a;
        return ok;
      }
      cursor = next;
    }
    return full;
  }

  Result release(uint32_t owner) {
    for (auto &a : allocations_)
      if (a.used && a.owner == owner) {
        a = Allocation();
        return ok;
      }
    return bad_owner;
  }

  uint32_t total_free() const {
    uint32_t used = 0;
    for (const auto &a : allocations_) if (a.used) used += a.length;
    return capacity_ - used;
  }

  uint32_t largest_free_interval() const {
    uint32_t largest = 0;
    for (uint32_t cursor = 0; cursor < capacity_;) {
      uint32_t next_used = capacity_, containing_end = cursor;
      for (const auto &a : allocations_) if (a.used) {
        if (a.base <= cursor && cursor < a.base + a.length)
          containing_end = containing_end < a.base + a.length
                               ? a.base + a.length : containing_end;
        else if (a.base > cursor && a.base < next_used) next_used = a.base;
      }
      if (containing_end > cursor) cursor = containing_end;
      else {
        if (next_used - cursor > largest) largest = next_used - cursor;
        cursor = next_used;
      }
    }
    return largest;
  }

 private:
  uint32_t capacity_;
  std::array<Allocation, 64> allocations_;
};

class RecoveryProtection {
 public:
  struct Demand {
    uint16_t registers_per_lane = 0, simt_entries = 0;
    uint32_t shared_bytes = 0;
  };
  enum Result { ok, bad_slot, bad_input, no_scan, port_busy };

  RecoveryProtection()
      : demands_{}, present_{}, protected_(), scan_max_(), scan_index_(0),
        scanning_(false), dirty_(false), scan_used_(false),
        has_cycle_(false), cycle_(0) {}

  static bool valid(const Demand &d) {
    return d.registers_per_lane && d.simt_entries && d.simt_entries <= 32;
  }

  Result add_or_update(unsigned slot, const Demand &d) {
    if (slot >= demands_.size()) return bad_slot;
    if (!valid(d)) return bad_input;
    demands_[slot] = d;
    present_[slot] = true;
    // Increases take effect before a new root may consume resources.  A
    // concurrent downward scan is marked stale and repeated.
    component_max(&protected_, d);
    if (scanning_) dirty_ = true;
    return ok;
  }

  Result remove(unsigned slot) {
    if (slot >= demands_.size()) return bad_slot;
    if (!present_[slot]) return bad_input;
    present_[slot] = false;
    begin_scan();
    return ok;
  }

  bool begin_cycle(uint64_t cycle) {
    if (has_cycle_ && cycle < cycle_) return false;
    if (!has_cycle_ || cycle > cycle_) scan_used_ = false;
    has_cycle_ = true;
    cycle_ = cycle;
    return true;
  }

  // One dispatch row contribution is inspected per granted cycle.
  Result service_scan() {
    if (!has_cycle_ || !scanning_) return no_scan;
    if (scan_used_) return port_busy;
    scan_used_ = true;
    if (present_[scan_index_]) component_max(&scan_max_, demands_[scan_index_]);
    ++scan_index_;
    if (scan_index_ != demands_.size()) return ok;
    if (dirty_) {
      scan_index_ = 0;
      scan_max_ = Demand();
      dirty_ = false;
    } else {
      protected_ = scan_max_;
      scanning_ = false;
    }
    return ok;
  }

  const Demand &protected_demand() const { return protected_; }
  bool scanning() const { return scanning_; }
  unsigned scan_index() const { return scan_index_; }

 private:
  static void component_max(Demand *to, const Demand &from) {
    if (to->registers_per_lane < from.registers_per_lane)
      to->registers_per_lane = from.registers_per_lane;
    if (to->simt_entries < from.simt_entries)
      to->simt_entries = from.simt_entries;
    if (to->shared_bytes < from.shared_bytes)
      to->shared_bytes = from.shared_bytes;
  }
  void begin_scan() {
    if (scanning_) {
      dirty_ = true;
      return;
    }
    scanning_ = true;
    dirty_ = false;
    scan_index_ = 0;
    scan_max_ = Demand();
  }

  std::array<Demand, 64> demands_;
  std::array<bool, 64> present_;
  Demand protected_, scan_max_;
  unsigned scan_index_;
  bool scanning_, dirty_, scan_used_, has_cycle_;
  uint64_t cycle_;
};

static_assert(sizeof(DispatchTable::Row) == 48, "dispatch row mismatch");
static_assert(sizeof(PrivateImage) == 139, "private state mismatch");
static_assert(sizeof(RecoveryProtection::Demand) == 8,
              "recovery demand must match the dispatch resource core");

}  // namespace continuation
}  // namespace rtcore

#endif
