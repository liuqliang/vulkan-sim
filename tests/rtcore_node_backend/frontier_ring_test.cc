#include "rtcore_backend_v1_frontier_ring.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <vector>
namespace b = rtcore::backend_v1;
namespace ss = rtcore::v05::short_stack;
namespace tn = rtcore::v05::typed_node;

static ss::entry_v0 entry(unsigned id, unsigned domain, bool anchor) {
  ss::entry_v0 e = {};
  e.payload_offset = 0x1000 + id * 128;
  e.near_t_bits = 0x3f800000 + id;
  e.payload_kind = anchor ? tn::kInternalPayloadKind :
      (domain ? tn::kQuadPayloadKind : tn::kInstancePayloadKind);
  e.payload_byte_count = e.payload_kind == tn::kInstancePayloadKind ? 128 : 64;
  e.control = ss::make_control(anchor ? static_cast<ss::entry_kind>(id % 3) :
      ss::kEntryDirectTarget, static_cast<ss::domain_kind>(domain), id % 6, true, false);
  assert(ss::validate_entry(e));
  return e;
}
static bool same(const ss::entry_v0 &a, const ss::entry_v0 &c) {
  return a.payload_offset == c.payload_offset && a.near_t_bits == c.near_t_bits &&
      a.payload_kind == c.payload_kind && a.control == c.control &&
      a.payload_byte_count == c.payload_byte_count;
}
static bool anchor(const ss::entry_v0 &e) {
  return e.payload_kind == tn::kInternalPayloadKind &&
      ss::control_kind(e.control) != ss::kEntryCrossAsReturn;
}
int main() {
  for (unsigned top = 0; top < 6; ++top)
  for (unsigned count = 0; count <= 6; ++count)
  for (unsigned cross = 0; cross < 2; ++cross) {
    const unsigned mask = b::node_post_payload_mask(top, count, cross);
    assert(__builtin_popcount(mask) <= 2);
    assert((count == 0) == (mask == 0));
    if (count) {
      assert(mask & (1u << top));
      if (cross) assert(mask & (1u << ((top + count - 1) % 6)));
      else assert(mask == (1u << top));
    }
  }

  unsigned cases = 0, moved = 0, stationary = 0, invalid = 0;
  for (unsigned domain = 0; domain < 2; ++domain)
  for (unsigned top = 0; top < 6; ++top)
  for (unsigned n = 0; n <= 6 - domain; ++n)
  for (unsigned k = 1; k <= 6; ++k)
  for (unsigned pattern = 0; pattern < (1u << (n + k)); ++pattern)
  for (unsigned lost = 0; lost < 2; ++lost) {
    b::frontier_ring_input in = {};
    in.top = top; in.count = n + domain; in.cross_as = domain;
    in.lost = lost; in.prefix_count = k;
    ss::entry_v0 old[6] = {}, prefix[6] = {};
    std::vector<ss::entry_v0> logical;
    for (unsigned i = 0; i < k; ++i) {
      prefix[i] = entry(10+i, domain, pattern & (1u << (n+i)));
      in.prefix[i] = b::attributes(prefix[i]);
      logical.push_back(prefix[i]);
    }
    for (unsigned i = 0; i < n; ++i) {
      old[(top+i)%6] = entry(30+i, domain, pattern & (1u << i));
      in.old_attributes[(top+i)%6] = b::attributes(old[(top+i)%6]);
      logical.push_back(old[(top+i)%6]);
    }
    if (domain) {
      ss::entry_v0 ret = entry(50, 0, false);
      ret.near_t_bits = 0;
      ret.control = ss::make_control(ss::kEntryCrossAsReturn, ss::kDomainTlas, 0, false, false);
      assert(ss::validate_entry(ret));
      old[(top+n)%6] = ret;
      in.old_attributes[(top+n)%6] = b::attributes(ret);
    }
    // Independent logical-vector oracle: compact/truncate, then trim unsafe
    // leaf tail under sticky lost, as in legacy prepare_node_multi.
    const bool overflow = logical.size() > 6-domain;
    if (overflow) logical.resize(6-domain);
    if (lost || overflow)
      while (!logical.empty() && !anchor(logical.back())) logical.pop_back();
    b::frontier_ring_plan p;
    const bool ok = b::plan_frontier_ring(in, &p);
    ++cases;
    if (logical.empty()) { assert(!ok); ++invalid; continue; }
    assert(ok && p.overflowed == overflow && p.lost == (lost || overflow));
    if (domain) logical.push_back(old[(top+n)%6]);
    assert(p.count == logical.size());
    ss::state_v0 actual = {};
    std::memcpy(actual.entries, old, sizeof(old));
    // Return must be sampled before any write, since a new prefix may reuse
    // its former physical position in this same atomic update.
    const ss::entry_v0 ret = domain ? old[p.return_source] : ss::entry_v0();
    for (unsigned i = 0; i < p.kept_prefix; ++i)
      actual.entries[(p.top+i)%6] = prefix[i];
    if (p.return_move) { actual.entries[p.return_destination] = ret; ++moved; }
    else if (domain) ++stationary;
    actual.stack_top_ptr = p.top; actual.stack_count = p.count;
    actual.cross_as = domain; actual.active_domain = domain; actual.lost = p.lost;
    assert(ss::validate_state(actual));
    unsigned valid = 0;
    for (unsigned i = 0; i < p.count; ++i) {
      const unsigned pos = (p.top+i)%6;
      valid |= 1u << pos;
      assert(same(actual.entries[pos], logical[i]));
      assert(p.next_attributes[pos].payload_kind == actual.entries[pos].payload_kind);
      assert(p.next_attributes[pos].control == actual.entries[pos].control);
    }
    assert(p.valid_mask == valid);
    for (unsigned i = 0; i < p.kept_old; ++i) {
      const unsigned pos = (top+i)%6;
      assert(!(p.prefix_write_mask & (1u << pos)));
      assert(!p.return_move || p.return_destination != pos);
      assert(same(actual.entries[pos], old[pos]));
    }
    assert((p.prefix_write_mask & ~p.valid_mask) == 0);
  }
  b::frontier_ring_input bad = {};
  b::frontier_ring_plan p;
  assert(!b::plan_frontier_ring(bad, &p));
  assert(!b::plan_frontier_ring(bad, NULL));
  bad.prefix_count = 1; bad.top = 6;
  assert(!b::plan_frontier_ring(bad, &p));
  bad.top = 0; bad.count = 7;
  assert(!b::plan_frontier_ring(bad, &p));
  bad.count = 0; bad.cross_as = 1;
  assert(!b::plan_frontier_ring(bad, &p));
  assert(moved && stationary && invalid);
  std::cout << "frontier_ring cases=" << cases << " return_moves=" << moved
            << " stationary_returns=" << stationary << " rejected=" << invalid << '\n';
}
