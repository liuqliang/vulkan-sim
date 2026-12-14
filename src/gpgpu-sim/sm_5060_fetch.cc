#include "sm_5060_fetch.h"

#include <algorithm>
#include <cassert>

namespace sm_5060_fetch {
namespace {
// gpu-asym Isochrone, cards/gb206/SOURCES.md, fetch. The lower instruction
// cache is assumed warm. None of these cycles come from an ichase trace.
constexpr unsigned line_bytes = 128, chunk_bytes = 32, window = 3;
constexpr unsigned hit_issue = 10, start_issue = 14, forward_issue = 9;
constexpr unsigned reply = 14, line_cycles = 4, request_gap = 2;
constexpr unsigned valid_after = 5, member_lead = 6, line_done = 7;
constexpr uint64_t pending = UINT64_MAX;
}  // namespace

void frontend::configure(unsigned warps, unsigned subcores, unsigned lines,
                         bool phase_retry) {
  assert(warps && subcores && lines);
  capacity = lines;
  retry = phase_retry;
  banks.assign(subcores, bank());
  slots.assign(warps, slot());
}

void frontend::cancel(unsigned warp) {
  auto &queue = banks[domain(warp)].deferred;
  queue.erase(std::remove(queue.begin(), queue.end(), warp), queue.end());
}

void frontend::release(unsigned warp) {
  cancel(warp);
  slots.at(warp) = slot();
}

bool frontend::held(unsigned sub, uint64_t tag) const {
  for (unsigned w = sub; w < slots.size(); w += banks.size()) {
    const slot &s = slots[w];
    if (s.active && tag >= s.base && tag - s.base < s.held) return true;
  }
  return false;
}

void frontend::allocate(unsigned sub, const line &l) {
  auto &fifo = banks[sub].fifo;
  if (fifo.size() == capacity) {
    for (unsigned i = 0; i < capacity && held(sub, fifo.front().tag); ++i) {
      fifo.push_back(fifo.front());
      fifo.pop_front();
    }
    fifo.pop_front();
  }
  fifo.push_back(l);
}

const frontend::line *frontend::find(const bank &b, uint64_t tag) const {
  for (const auto &l : b.fifo)
    if (l.tag == tag) return &l;
  for (const auto &r : b.fills)
    if (r.data.tag == tag) return &r.data;
  return nullptr;
}

bool frontend::resident(unsigned warp, uint64_t pc, uint64_t now) {
  advance(domain(warp), now);
  const line *l = find(banks[domain(warp)], pc / line_bytes);
  return l && l->valid <= now;
}

void frontend::fill(bank &b, uint64_t tag, uint64_t when, unsigned member) {
  // The window sentinel is a standalone lookahead, without an early tag.
  const bool standalone = !member || member == window;
  b.fills.push_back({{tag, pending, pending},
                     standalone ? when : pending,
                     standalone ? pending : when + reply,
                     !member ? when + window : pending,
                     member});
}

// A future lookahead cannot reserve the request port ahead of a demand
// that will be sent earlier.
void frontend::send(bank &b, uint64_t now) {
  auto oldest = std::min_element(
      b.fills.begin(), b.fills.end(),
      [](const transfer &a, const transfer &b) { return a.send < b.send; });
  assert(oldest != b.fills.end() && oldest->send <= now);
  oldest->send = pending;
  oldest->arrival = now + reply;
  b.request_free = now + request_gap;
}

// Commit one line at a time. A second warp can get its demand ahead of an
// older packet's trailing lines. Reservations precede the data by member_lead.
void frontend::arbitrate(unsigned sub, uint64_t head) {
  bank &b = banks[sub];
  transfer *best = nullptr;
  for (auto &r : b.fills)
    if (r.data.head == pending && (!best || r.arrival < best->arrival))
      best = &r;
  assert(best && best->arrival <= head);
  transfer &r = *best;
  b.bus_free = head + line_cycles;
  r.data.head = head;
  r.data.valid = head + (r.position == 1 ? 0 : valid_after);
  if (r.position)
    r.allocation = r.position == window ? head : head - member_lead;
  else
    for (auto &l : b.fifo)
      if (l.tag == r.data.tag) l = r.data;

  for (unsigned w = sub; w < slots.size(); w += banks.size()) {
    slot &s = slots[w];
    ticket &t = s.entry;
    if (!s.active || t.ready != pending || t.pc / line_bytes != r.data.tag)
      continue;
    const unsigned chunk = (t.pc % line_bytes) / chunk_bytes;
    if (t.source == path::forwarded) t.ready = head + chunk + forward_issue;
    if (t.source == path::merged)
      t.ready = std::max(r.data.valid + 1, t.lookup + window) + hit_issue;
    if (t.source == path::sequential) t.ready = head + line_cycles;
  }
}

void frontend::advance(unsigned sub, uint64_t now) {
  assert(now != pending);
  bank &b = banks[sub];
  for (;;) {
    uint64_t bus = pending, alloc = pending, request = pending;
    for (const auto &r : b.fills) {
      request = std::min(request, std::max(b.request_free, r.send));
      if (r.data.head == pending && r.arrival != pending)
        bus = std::min(bus, std::max(r.arrival, b.bus_free) - member_lead);
      alloc = std::min(alloc, r.allocation);
    }
    const uint64_t check =
        b.probes.empty() ? pending
                         : b.probes.front().when + b.probes.front().member;
    // Do not reserve the lookup port until control processing completes.
    // Intervening requests by a sibling warp must be serviced first.
    const uint64_t redirect = b.deferred.empty() ? pending :
        slots[b.deferred.front()].entry.requested;
    const uint64_t at =
        std::min(redirect, std::min(std::min(check, request), std::min(bus, alloc)));
    if (at > now) return;
    if (redirect == at) {
      enqueue(b.deferred.front(), at);
      b.deferred.erase(b.deferred.begin());
    }
    if (request == at) send(b, at);
    if (bus == at) arbitrate(sub, at + member_lead);
    // Allocation precedes the lookup in this cycle. Demand tags may be
    // resident before they can serve another warp.
    for (auto it = b.fills.begin(); it != b.fills.end();) {
      if (it->allocation == at) {
        allocate(sub, it->data);
        it->allocation = pending;
      }
      if (it->allocation == pending && it->data.head != pending)
        it = b.fills.erase(it);
      else
        ++it;
    }
    if (check == at) {
      lookup &op = b.probes.front();
      probe(sub, op);
      if (++op.member == window) b.probes.pop_front();
    }
  }
}

void frontend::retry_hit(unsigned warp) {
  // GB206 fetch2: empirical extra lookup on overlapping L0 hit redirects.
  // Apply at most one retry per ticket. No prediction of a future issue.
  ticket &t = slots[warp].entry;
  if (t.start || !retry) return;
  for (unsigned w = domain(warp); w < slots.size(); w += banks.size()) {
    ticket &p = slots[w].entry;
    if (!slots[w].active || w == warp || p.start || p.source != path::hit ||
        p.lookup >= t.lookup || p.ready <= t.lookup)
      continue;
    const uint64_t gap = t.lookup - p.lookup;
    if (gap <= 5) t.ready = t.lookup + hit_issue + window;
    if (gap == 7 || gap == 8) p.ready = p.lookup + hit_issue + window;
  }
}

void frontend::probe(unsigned sub, lookup &op) {
  bank &b = banks[sub];
  slot &s = slots[op.warp];
  ticket &t = s.entry;
  const uint64_t q = op.when;
  if (!s.active || t.lookup != q) return;
  const unsigned i = op.member;
  s.held = i + 1;
  const uint64_t x = s.base;
  const line *l = find(b, x + i);
  if (!i) {
    if (!l) {
      t.source = path::forwarded;
      op.packet = true;
      fill(b, x, q, 0);
    } else if (l->valid > q) {
      t.source = path::merged;
      if (l->valid != pending)
        t.ready = std::max(l->valid + 1, q + window) + hit_issue;
    } else {
      t.source = path::hit;
      t.ready = q + (t.start ? start_issue : hit_issue);
      retry_hit(op.warp);
    }
  } else if (l) {
    // A present x+1 closes the demand packet early. Its tag can evict
    // x+2 before the final lookup. Re-fetch such a hole separately.
    if (i == 1 && op.packet)
      for (auto &r : b.fills)
        if (r.data.tag == x) r.allocation = q + 2;
    op.packet = false;
  } else if (op.packet) {
    fill(b, x + i, q + i * line_cycles, i);
  } else {
    const uint64_t send =
        q + (t.source == path::forwarded ? reply + line_done : i * request_gap);
    fill(b, x + i, send, window);
  }
}

void frontend::enqueue(unsigned warp, uint64_t now) {
  bank &b = banks[domain(warp)];
  const uint64_t q = std::max(now, b.lookup_free);
  b.lookup_free = q + window;
  slots[warp].entry.lookup = q;
  b.probes.push_back({q, warp, 0, false});
}

void frontend::restart(unsigned warp, uint64_t pc, uint64_t now, bool start) {
  slot &s = slots[warp];
  cancel(warp);
  s.base = pc / line_bytes;
  s.active = true;
  s.held = 0;
  s.entry = {pc, now, pending, pending, path::queued, start};
  enqueue(warp, now);
  advance(domain(warp), now);
}

const ticket &frontend::request(unsigned warp, uint64_t pc, uint64_t now) {
  slot &s = slots.at(warp);
  advance(domain(warp), now);
  if (!s.active || pc != s.entry.pc) restart(warp, pc, now, !s.active);
  return s.entry;
}

void frontend::issued(unsigned warp, unsigned bytes, uint64_t successor,
                      uint64_t now, sm_5060_simt::action control) {
  slot &s = slots.at(warp);
  advance(domain(warp), now);
  // A PTX operation fused with its successor can have zero code bytes.
  assert(s.active && s.entry.ready <= now && s.issue_after <= now);
  s.issue_after = now + control.hold;
  const uint64_t fallthrough = s.entry.pc + bytes;
  bank &b = banks[domain(warp)];
  if (control.prepare) {
    // Even an adjacent PC after BSYNC needs a fresh fetch window.
    s.held = 0;
    s.base = successor / line_bytes;
    const uint64_t when = now + control.prepare;
    s.entry = {successor, when, pending, pending, path::queued, false};
    auto pos = b.deferred.begin();
    while (pos != b.deferred.end() && slots[*pos].entry.requested <= when) ++pos;
    b.deferred.insert(pos, warp);
    return;
  }
  const bool crossing = fallthrough / line_bytes != s.base;
  if (successor != fallthrough) {
    const uint64_t beyond = s.base + window;
    restart(warp, successor, now, false);
    // Without predecode, a redirect at the end of the line may already
    // have advanced the sequential pointer past the original window.
    if (crossing && !find(b, beyond)) fill(b, beyond, now + 1, window);
    return;
  }
  s.entry = {successor, now, now, now, path::sequential, false};
  if (!crossing) return;
  const uint64_t x = successor / line_bytes;
  const line *l = find(b, x);
  if (!l) {
    restart(warp, successor, now, false);
    return;
  }
  s.base = x;
  s.held = window;
  s.entry.ready =
      l->head == pending ? pending : std::max(now, l->head + line_cycles);
  if (!find(b, x + window - 1)) fill(b, x + window - 1, now + 1, window);
}
}  // namespace sm_5060_fetch
