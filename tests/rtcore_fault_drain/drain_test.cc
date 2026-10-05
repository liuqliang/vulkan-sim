#include "close_fixture.h"
#include "rtcore_backend_v1_payload.h"
#include "rtcore_backend_v1_reads.h"
#include "rtcore_memory_write_buffer.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <vector>

using namespace rtcore::backend_v1;
using rtcore_test::close_fixture;
using rtcore_test::close_inventory;
using bytes = std::array<unsigned char, 32>;
struct packet {
  unsigned owner = 0, id = 0, fragment = 0;
  bytes value{};
  bool operator==(const packet &r) const {
    return owner == r.owner && id == r.id && fragment == r.fragment && value == r.value;
  }
};
static packet make_packet(unsigned owner, unsigned id, unsigned fragment) {
  packet p; p.owner = owner; p.id = id; p.fragment = fragment;
  for (unsigned i = 0; i < p.value.size(); ++i)
    p.value[i] = static_cast<unsigned char>(owner * 83 + id * 17 + fragment * 7 + i);
  return p;
}
static unsigned key(const packet &p) { return p.id * 4 + p.fragment; }
using reads = read_frontend<packet>;
struct return_event { unsigned tag; packet p; uint64_t due; };
struct ack_event { packet p; uint64_t due; bool priv; };
struct landing { unsigned tag; packet p; bool delivered = false, fault = false; };
struct stats {
  uint64_t histories = 0, read_accepts = 0, read_returns = 0, memory_captures = 0;
  uint64_t memory_accepts = 0, memory_retries = 0, private_accepts = 0, acks = 0;
  uint64_t read_retries = 0, fault_landings = 0, reports_before_drain = 0;
  uint64_t tail_ack_without_data = 0, write_full = 0, stopped_work = 0;
  unsigned read_peak = 0, memory_peak = 0;
} total;

static void close_rules() {
  close_fixture c;
  close_inventory empty;
  assert(c.permit_normal() && !c.permit_normal(true));
  assert(!c.offer_report() && !c.report_accept());
  assert(!c.drained(empty) && !c.reclaimable(empty));
  c.discover_fault(7); c.discover_fault(9);
  assert(c.fault_cycle() == 7 && !c.permit_normal());
  assert(c.offer_report() && c.drained(empty) && !c.reclaimable(empty));
  assert(c.report_accept() && !c.report_accept() && c.reclaimable(empty));
  for (unsigned i = 0; i < 5; ++i) {
    close_inventory pending;
    if (i == 0) pending.reads = 1;
    if (i == 1) pending.landings = 1;
    if (i == 2) pending.write_payloads = 1;
    if (i == 3) pending.write_acks = 1;
    if (i == 4) pending.local_work = 1;
    assert(!c.drained(pending) && !c.reclaimable(pending));
  }
}

static void history(unsigned seed, unsigned read_capacity, unsigned write_capacity,
                    bool blocked_report) {
  std::mt19937 rng(seed);
  reads frontend(read_capacity);
  rtcore::memory_write_buffer<packet> memory(write_capacity);
  payload_register<std::array<unsigned char, 139>, unsigned> private_delta;
  std::array<close_fixture, 2> closer;
  // Failed dispatch keeps normal RC incomplete for canceled, never-issued
  // work. Real ACKs are applied only to captured actions; failure does not fake
  // normal completion. The failed software record is discarded AFTER drain.
  std::array<commit_progress, 2> rc;
  for (unsigned d = 0; d < 2; ++d) {
    assert(rc[d].begin({{1, static_cast<uint16_t>(d ? 0 : 1), 0}}, false, 0) == protocol_status::ok);
    assert(rc[d].save_control(0) == protocol_status::ok);
  }
  std::array<unsigned, 2> accepted_reads{}, returned_reads{}, captured_blocks{};
  std::array<unsigned, 2> private_capture{}, private_done{}, memory_sector_count{};
  std::array<std::map<unsigned, commit_progress>, 2> block_rc;
  std::array<unsigned, 2> pending_private_ack{};
  std::array<bool, 2> binding{{true, true}};
  std::array<unsigned, 2> success_count{};
  std::array<bool, 2> rc_discarded{};
  std::array<uint64_t, 2> first_report{}, reclaimed_at{};
  std::array<std::set<unsigned>, 2> accepted_external, completed_external;
  std::array<std::set<unsigned>, 2> owned_memory;
  std::array<std::set<unsigned>, 2> completed_read_keys;
  std::map<unsigned, landing> destinations;
  std::map<unsigned, packet> live_tags;
  std::vector<return_event> returns;
  std::vector<ack_event> acks;
  std::vector<reads::offer> all;
  const unsigned read_count = read_capacity == 128 ? 96 : 8;
  for (unsigned d = 0; d < 2; ++d) for (unsigned i = 0; i < read_count; ++i) {
    reads::offer o;
    o.descriptor = make_packet(d, i, 0);
    o.destination = {d ? ReadProcedural : ReadTriangle, d, i};
    o.eligible = true;
    all.push_back(o);
  }
  std::shuffle(all.begin(), all.end(), rng);
  // Until cycle 70 refuse all Memory exports. This fills the 16x128B pool,
  // while read records reach 128. The fault at 75 sees partial write transfers
  // and late read/ACK responsibility. Smaller capacities hit their own bounds.
  const uint64_t fault_cycle = 75;
  unsigned canceled_unissued = 0;
  uint64_t final_cycle = 0;
  for (uint64_t cycle = 1; cycle < 4000; ++cycle) {
    assert(frontend.begin_cycle(cycle) == protocol_status::ok);
    const bool fault_now = cycle == fault_cycle;

    // Discovery is independent of C++ service ordering. Exercise both an
    // early latched fault and a late latch preceded by an external transfer.
    if (fault_now && seed % 2 == 0) closer[0].discover_fault(cycle);
    for (auto &o : all) {
      const unsigned d = o.descriptor.owner, k = key(o.descriptor);
      o.eligible = closer[d].permit_normal(d == 0 && fault_now) &&
          !completed_read_keys[d].count(k);
    }
    for (unsigned grant = 0; grant < 4; ++grant) {
      unsigned tag = 999;
      const auto s = frontend.accept_next(all.data(), unsigned(all.size()),
          [&](unsigned t, const packet &p, read_destination dest) {
            assert(!live_tags.count(t) && dest.holder == p.owner);
            assert(binding[p.owner] && closer[p.owner].permit_normal(p.owner == 0 && fault_now));
            // Reserve response landing before acceptance. No compute/post
            // vacancy is required later, including after fault discovery.
            assert(!destinations.count(p.owner * 512 + key(p)));
            destinations[p.owner * 512 + key(p)] = {t, p, false, false};
            live_tags[t] = p;
            return true;
          }, &tag);
      if (s != protocol_status::ok) {
        assert(s == protocol_status::not_ready || s == protocol_status::backpressure);
        break;
      }
      const packet p = live_tags.at(tag);
      ++accepted_reads[p.owner]; ++total.read_accepts;
      assert(!frontend.peek_export(tag, cycle));
    }
    total.read_peak = std::max(total.read_peak, frontend.active());
    assert(frontend.granted() <= 4 && frontend.active() == live_tags.size());

    for (unsigned tag = 0; tag < read_capacity; ++tag) {
      const auto *r = frontend.peek_export(tag, cycle);
      if (!r) continue;
      const packet p = r->descriptor;
      assert(p == live_tags.at(tag));
      assert(frontend.mark_exported(tag, cycle) == protocol_status::ok);
      if (cycle % 7 == (tag + seed) % 7 && cycle < 150) {
        assert(frontend.retry_export(tag) == protocol_status::ok);
        assert(frontend.lookup(tag)->descriptor == p);
        ++total.read_retries;
      } else returns.push_back({tag, p, cycle + 160 + rng() % 41});
    }

    // Capture whole blocks through the actual bounded Memory holder. These
    // become downstream responsibilities before fault, not cancellable local
    // outputs. Four descriptors share one 128B allocation.
    const unsigned selected = cycle % 2;
    if (cycle < 65 && closer[selected].permit_normal(selected == 0 && fault_now)) {
      const unsigned id = captured_blocks[selected];
      packet block[4];
      for (unsigned i = 0; i < 4; ++i) block[i] = make_packet(selected, id, i);
      if (memory.capture(block, 4, cycle)) {
        for (const auto &p : block) assert(owned_memory[selected].insert(key(p)).second);
        ++captured_blocks[selected]; ++total.memory_captures;
        auto &progress = block_rc[selected][id];
        assert(progress.begin({{0, 15, 0}}, false, cycle) == protocol_status::ok);
        assert(progress.save_control(cycle) == protocol_status::ok);
        // The whole data block is copied on capture; individual downstream
        // sector ACKs remain four distinct completion bits.
        assert(progress.captured(commit_progress::Context, 15, cycle) == protocol_status::ok);
        for (auto &p : block) p.value.fill(0xff); // source reuse cannot alter downstream bytes
      } else ++total.write_full;
    }
    total.memory_peak = std::max(total.memory_peak, memory.live());
    for (unsigned g = 0; g < 4; ++g) {
      packet p;
      if (!memory.export_sector(cycle, &p)) break;
      assert(p == make_packet(p.owner, p.id, p.fragment));
      if (cycle < 70 || (rng() % 5 == 0 && cycle < 150)) {
        assert(memory.retry_sector(p, [](const packet &a, const packet &b) { return a == b; }));
        ++total.memory_retries;
        break;
      }
      assert(memory.accept_sector(p, cycle, [](const packet &a, const packet &b) { return a == b; }));
      assert(owned_memory[p.owner].erase(key(p)) == 1);
      assert(accepted_external[p.owner].insert(key(p)).second);
      ++memory_sector_count[p.owner]; ++total.memory_accepts;
      acks.push_back({p, cycle + 180 + rng() % 61, false});
      // Partial already accepted writes cannot be reexported or canceled.
      assert(!memory.retry_sector(p, [](const packet &a, const packet &b) { return a == b; }));
      assert(!memory.accept_sector(p, cycle, [](const packet &a, const packet &b) { return a == b; }));
    }

    // Capture each full Private139 delta through the real one-entry holder.
    // The first failed dispatch delta is not serviced until after discovery.
    const unsigned private_owner = private_capture[0] ? 1 : 0;
    if (!private_capture[private_owner] &&
        closer[private_owner].permit_normal(private_owner == 0 && fault_now)) {
      std::array<unsigned char, 139> input{};
      for (unsigned i = 0; i < input.size(); ++i) input[i] = (private_owner * 79 + i) % 256;
      if (private_delta.capture(input, private_owner, cycle) == protocol_status::ok) {
        assert(rc[private_owner].captured(commit_progress::Private, 1, cycle) == protocol_status::ok);
        ++private_capture[private_owner]; ++total.private_accepts;
        input.fill(0xff);
      }
    }
    if (cycle > 90 && private_delta.data(cycle) && (rng() % 3 != 0 || cycle > 120)) {
      const unsigned d = *private_delta.route();
      const auto *data = private_delta.data(cycle);
      for (unsigned i = 0; i < data->size(); ++i) assert(data->at(i) == (d * 79 + i) % 256);
      assert(private_delta.release(cycle) == protocol_status::ok);
      assert(!private_delta.can_capture(cycle) && private_delta.can_capture(cycle + 1));
      ++private_done[d]; ++pending_private_ack[d];
      acks.push_back({make_packet(d, 0, 0), cycle + 170 + rng() % 51, true});
    }

    if (fault_now) {
      closer[0].discover_fault(cycle);
      canceled_unissued = 1; // Context action was never transferred
      total.stopped_work += 1 + read_count - accepted_reads[0];
    }

    std::shuffle(returns.begin(), returns.end(), rng);
    for (auto it = returns.begin(); it != returns.end();) {
      if (it->due > cycle) { ++it; continue; }
      const auto event = *it;
      const auto land = [&](read_destination d, const packet &p) {
        assert(d.holder == p.owner && binding[p.owner]);
        auto &slot = destinations.at(p.owner * 512 + key(p));
        assert(slot.tag == event.tag && !slot.delivered && slot.p == p);
        slot.delivered = true; slot.fault = closer[p.owner].failed();
        if (slot.fault) ++total.fault_landings;
        return true;
      };
      assert(frontend.complete(event.tag, cycle, land) == protocol_status::ok);
      assert(live_tags.erase(event.tag) == 1);
      assert(frontend.complete(event.tag, cycle, land) == protocol_status::invalid);
      assert(completed_read_keys[event.p.owner].insert(key(event.p)).second);
      ++returned_reads[event.p.owner]; ++total.read_returns;
      it = returns.erase(it);
    }
    // Consume each landed response even after close. No dropped tag or fake
    // pipeline vacancy can substitute for its reserved landing.
    for (auto it = destinations.begin(); it != destinations.end();) {
      if (it->second.delivered) it = destinations.erase(it);
      else ++it;
    }

    std::shuffle(acks.begin(), acks.end(), rng);
    for (auto it = acks.begin(); it != acks.end();) {
      if (it->due > cycle) { ++it; continue; }
      const unsigned d = it->p.owner;
      assert(binding[d] && !rc_discarded[d]);
      if (it->priv) {
        assert(pending_private_ack[d] == 1);
        --pending_private_ack[d];
        assert(rc[d].ack(commit_progress::Private, 1, cycle) == protocol_status::ok);
      } else {
        assert(accepted_external[d].count(key(it->p)));
        assert(completed_external[d].insert(key(it->p)).second);
        assert(block_rc[d].at(it->p.id).ack(commit_progress::Context,
            uint16_t(1u << it->p.fragment), cycle) == protocol_status::ok);
      }
      ++total.acks; it = acks.erase(it);
    }


    if (closer[0].offer_report() && (!blocked_report || cycle > 600)) {
      assert(closer[0].report_accept());
      first_report[0] = cycle;
      bool failed_pending = !owned_memory[0].empty() || pending_private_ack[0] ||
          (private_delta.live() && *private_delta.route() == 0);
      for (const auto &r : live_tags) failed_pending |= r.second.owner == 0;
      failed_pending |= accepted_external[0] != completed_external[0];
      if (failed_pending) ++total.reports_before_drain;
    }
    for (unsigned d = 0; d < 2; ++d) {
      close_inventory inv;
      for (const auto &r : live_tags) inv.reads += r.second.owner == d;
      for (const auto &l : destinations) inv.landings += l.second.p.owner == d;
      inv.write_payloads = unsigned(owned_memory[d].size()) +
          unsigned(private_delta.live() && *private_delta.route() == d);
      inv.write_acks = unsigned(accepted_external[d].size() - completed_external[d].size()) + pending_private_ack[d];
      inv.local_work = unsigned(cycle <= 65 || !private_capture[d]);
      if (d == 0 && closer[0].failed()) inv.local_work = 0; // unreferenced unissued work only
      assert(accepted_reads[d] - returned_reads[d] == inv.reads);
      assert(inv.landings == inv.reads);
      assert(memory_sector_count[d] == accepted_external[d].size());
      if (closer[d].failed()) {
        assert(canceled_unissued && !closer[d].permit_normal());
        assert(!rc[d].publishable(cycle)); // no synthesized ACK for canceled action
        if (inv.write_payloads == 0 && inv.write_acks) ++total.tail_ack_without_data;
        if (closer[d].reclaimable(inv) && binding[d]) {
          assert(first_report[d] && completed_external[d] == accepted_external[d]);
          assert(private_capture[d] == private_done[d] && accepted_reads[d] == returned_reads[d]);
          for (const auto &block : block_rc[d])
            assert(block.second.completed()[commit_progress::Context] == 15);
          // Fault teardown is not a normal end_operation. Keep the incomplete
          // never-issued action visible until this test driver discards it.
          rc_discarded[d] = true; binding[d] = false; reclaimed_at[d] = cycle;
        }
        assert(success_count[d] == 0);
      } else if (!success_count[d] && accepted_reads[d] == read_count && inv.empty() &&
                 rc[d].publishable(cycle)) {
        bool blocks_ready = true;
        for (const auto &block : block_rc[d]) blocks_ready &= block.second.publishable(cycle);
        if (blocks_ready) {
          for (auto &block : block_rc[d])
            assert(block.second.end_operation(cycle) == protocol_status::ok);
          assert(rc[d].end_operation(cycle) == protocol_status::ok);
          ++success_count[d]; binding[d] = false; reclaimed_at[d] = cycle;
        }
      }
    }
    assert(frontend.active() == live_tags.size());
    assert(memory.live() <= write_capacity);
    if (!binding[0] && !binding[1]) { final_cycle = cycle; break; }
  }
  assert(final_cycle && final_cycle < 4000);
  assert(rc_discarded[0] && success_count[0] == 0 && success_count[1] == 1);
  assert(first_report[0] && reclaimed_at[0] >= first_report[0]);
  assert(frontend.active() == 0 && memory.live() == 0 && !private_delta.live());
  assert(returns.empty() && acks.empty() && destinations.empty() && live_tags.empty());
  assert(memory.captures == memory.releases && memory.exports == memory.accepts + memory.retries);
  assert(private_delta.captures() == private_delta.releases());
  if (read_capacity == 128) assert(accepted_reads[0] + accepted_reads[1] >= 128);
  ++total.histories;
}

int main() {
  close_rules();
  for (unsigned seed = 0; seed < 100; ++seed) {
    history(seed, 128, 16, false);
    history(seed + 1000, 1, 1, false);
    history(seed + 2000, 3, 2, true);
  }
  assert(total.read_peak == 128 && total.memory_peak == 16);
  assert(total.read_accepts == total.read_returns);
  assert(total.memory_accepts + total.private_accepts == total.acks);
  assert(total.reports_before_drain == 200 && total.fault_landings);
  assert(total.tail_ack_without_data && total.write_full && total.stopped_work);
  std::printf("fault drain fixture PASS histories=%llu reads=%llu returns=%llu memory_blocks=%llu memory_accepts=%llu memory_retries=%llu private=%llu acks=%llu read_retries=%llu fault_landings=%llu early_reports=%llu ack_without_data=%llu full_refusals=%llu stopped_work=%llu read_peak=%u memory_peak=%u\n",
      static_cast<unsigned long long>(total.histories), static_cast<unsigned long long>(total.read_accepts),
      static_cast<unsigned long long>(total.read_returns), static_cast<unsigned long long>(total.memory_captures),
      static_cast<unsigned long long>(total.memory_accepts), static_cast<unsigned long long>(total.memory_retries),
      static_cast<unsigned long long>(total.private_accepts), static_cast<unsigned long long>(total.acks),
      static_cast<unsigned long long>(total.read_retries), static_cast<unsigned long long>(total.fault_landings),
      static_cast<unsigned long long>(total.reports_before_drain), static_cast<unsigned long long>(total.tail_ack_without_data),
      static_cast<unsigned long long>(total.write_full), static_cast<unsigned long long>(total.stopped_work),
      total.read_peak, total.memory_peak);
}
