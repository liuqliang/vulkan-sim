#include "rtcore_backend_v1_reads.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
using namespace rtcore::backend_v1;
using frontend = read_frontend<uint64_t>;
static frontend::offer make(unsigned source, unsigned holder, unsigned ordinal) {
  frontend::offer o;
  o.destination = {source, holder, ordinal};
  o.descriptor = (source * 128u + holder) * 128u + ordinal;
  o.eligible = true; return o;
}
int main() {
  for (unsigned warp=0;warp<128;++warp) {
    for (unsigned lane=0;lane<32;++lane) for (unsigned chunk=0;chunk<4;++chunk) {
      read_destination d;
      assert(control_read_route(true,false,false,warp,lane,chunk,&d));
      assert(d.source==ReadShaderContinuation && d.holder==2*warp && d.ordinal==4*lane+chunk);
      assert(control_read_route(false,true,false,warp,lane,chunk,&d));
      assert(d.source==ReadInitialize && d.holder==warp && d.ordinal==4*lane+chunk);
    }
    read_destination d;
    assert(control_read_route(false,false,true,warp,0,0,&d));
    assert(d.source==ReadShaderContinuation && d.holder==2*warp+1 && d.ordinal==0);
  }
  read_destination invalid_route;
  assert(!control_read_route(true,true,false,0,0,0,&invalid_route));
  assert(!control_read_route(true,false,false,128,0,0,&invalid_route));
  assert(!control_read_route(true,false,false,0,32,0,&invalid_route));
  assert(!control_read_route(true,false,false,0,0,4,&invalid_route));
  const auto accept = [](unsigned, uint64_t, read_destination) { return true; };
  frontend f;
  std::vector<frontend::offer> offers;
  for (unsigned i = 0; i < 2; ++i) offers.push_back(make(ReadTriangle, 0, i));
  for (unsigned i = 0; i < 11; ++i) offers.push_back(make(ReadComplex, 0, i));
  assert(f.begin_cycle(0) == protocol_status::ok);
  const unsigned expected[] = {ReadTriangle, ReadComplex, ReadTriangle, ReadComplex};
  for (unsigned i = 0; i < 4; ++i) {
    unsigned tag = 999;
    assert(f.accept_next(offers.data(), offers.size(), accept, &tag) == protocol_status::ok);
    assert(!f.peek_export(tag, 0));
    assert(f.peek_export(tag, 1)->destination.source == expected[i]);
  }
  unsigned tag;
  assert(f.accept_next(offers.data(), offers.size(), accept, &tag) == protocol_status::backpressure);
  assert(f.begin_cycle(1) == protocol_status::ok);
  for (unsigned i = 0; i < 4; ++i)
    assert(f.accept_next(offers.data(), offers.size(), accept, &tag) == protocol_status::ok);
  assert(f.active() == 8); // One source can use the whole width.

  // Refusal leaves cursors intact; a blocked holder cannot block other sources.
  frontend blocked;
  assert(blocked.begin_cycle(2) == protocol_status::ok);
  const unsigned cursor = blocked.source_cursor();
  assert(blocked.accept_next(offers.data(), offers.size(),
      [](unsigned, uint64_t, read_destination) { return false; }, &tag) == protocol_status::not_ready);
  assert(blocked.active() == 0 && blocked.source_cursor() == cursor);
  assert(blocked.accept_next(offers.data(), offers.size(),
      [](unsigned, uint64_t, read_destination d) { return d.source == ReadComplex; }, &tag) == protocol_status::ok);
  assert(blocked.peek_export(tag, 3)->destination.source == ReadComplex);

  // All 128 live records, 4/cycle; return permutations must land at the same
  // pre-reserved holder, independent of source/host container traversal order.
  for (unsigned seed = 0; seed < 20; ++seed) {
    frontend full;
    std::vector<frontend::offer> all;
    for (unsigned i = 0; i < 128; ++i) all.push_back(make(i % ReadSourceCount, i / ReadSourceCount, 0));
    std::mt19937 rng(seed); std::shuffle(all.begin(), all.end(), rng);
    bool scheduled[ReadSourceCount][128] = {};
    unsigned source_cursor = 0, holder_cursor[ReadSourceCount] = {};
    for (unsigned cycle = 0; cycle < 32; ++cycle) {
      assert(full.begin_cycle(cycle) == protocol_status::ok);
      for (unsigned i = 0; i < 4; ++i) {
        read_destination expected_destination{}; bool found = false;
        // Independent nested-selector oracle, deliberately unlike the
        // implementation's lexicographic distance selection.
        for (unsigned ds = 0; ds < ReadSourceCount && !found; ++ds) {
          const unsigned s = (source_cursor + ds) % ReadSourceCount;
          for (unsigned dh = 0; dh < 128 && !found; ++dh) {
            const unsigned h = (holder_cursor[s] + dh) % 128;
            if (h * ReadSourceCount + s < 128 && !scheduled[s][h]) {
              expected_destination = {s,h,0}; found = true;
            }
          }
        }
        assert(found);
        assert(full.accept_next(all.data(), all.size(), accept, &tag) == protocol_status::ok);
        assert(full.peek_export(tag, cycle+1)->destination == expected_destination);
        scheduled[expected_destination.source][expected_destination.holder] = true;
        source_cursor = (expected_destination.source + 1) % ReadSourceCount;
        holder_cursor[expected_destination.source] = (expected_destination.holder + 1) % 128;
      }
    }
    assert(full.active() == 128);
    assert(full.begin_cycle(32) == protocol_status::ok);
    auto extra = make(ReadNode, 100, 0);
    assert(full.accept_next(&extra, 1, accept, &tag) == protocol_status::backpressure);
    std::vector<unsigned> order;
    for (unsigned i = 0; i < 128; ++i) {
      order.push_back(i);
      assert(full.mark_exported(i, 32) == protocol_status::ok);
    }
    std::shuffle(order.begin(), order.end(), rng);
    std::array<bool, 128> landed{};
    const auto land = [&](read_destination d, uint64_t descriptor) {
      assert(descriptor == (d.source * 128u + d.holder) * 128u + d.ordinal);
      const unsigned id = d.holder * unsigned(ReadSourceCount) + d.source;
      assert(!landed[id]); landed[id] = true; return true;
    };
    for (auto id : order) assert(full.complete(id, 33, land) == protocol_status::ok);
    assert(full.active() == 0);
    assert(full.complete(order[0], 34, land) == protocol_status::invalid);
    assert(full.begin_cycle(33) == protocol_status::ok);
    assert(full.accept_next(&extra, 1, accept, &tag) == protocol_status::backpressure);
    assert(full.begin_cycle(34) == protocol_status::ok);
    assert(full.accept_next(&extra, 1, accept, &tag) == protocol_status::ok);
  }

  // Capacity tails, holder fairness, zero/duplicate offers and future visibility.
  frontend tails(3);
  frontend::offer small[] = {make(ReadNode, 0, 0), make(ReadNode, 0, 1),
                            make(ReadNode, 1, 0), make(ReadNode, 1, 1)};
  assert(tails.begin_cycle(0) == protocol_status::ok);
  const unsigned holders[] = {0, 1, 0};
  for (unsigned i = 0; i < 3; ++i) {
    assert(tails.accept_next(small, 4, accept, &tag) == protocol_status::ok);
    assert(tails.peek_export(tag, 1)->destination.holder == holders[i]);
  }
  assert(tails.accept_next(small, 4, accept, &tag) == protocol_status::backpressure);
  frontend bad;
  assert(bad.begin_cycle(0) == protocol_status::ok);
  auto future = make(ReadNode, 0, 0); future.ready_cycle = 1;
  assert(bad.accept_next(&future, 1, accept, &tag) == protocol_status::not_ready);
  frontend::offer duplicate[] = {small[0], small[0]};
  assert(bad.accept_next(duplicate, 2, accept, &tag) == protocol_status::duplicate);
  assert(bad.active() == 0);
  // Real LSU rejection retries the owned tag. Cache-hit/Shared completion
  // may land on the export cycle, but reuse still waits until the next cycle.
  frontend retry(1);
  auto item = make(ReadBoundary, 3, 7);
  assert(retry.begin_cycle(10) == protocol_status::ok);
  assert(retry.accept_next(&item, 1, accept, &tag) == protocol_status::ok);
  assert(retry.retry_export(tag) == protocol_status::invalid);
  assert(retry.mark_exported(tag, 10) == protocol_status::not_ready);
  for (unsigned cycle = 11; cycle < 20; ++cycle) {
    assert(retry.mark_exported(tag, cycle) == protocol_status::ok);
    assert(retry.retry_export(tag) == protocol_status::ok);
    assert(retry.lookup(tag)->descriptor == item.descriptor);
    assert(retry.active() == 1);
  }
  assert(retry.mark_exported(tag, 20) == protocol_status::ok);
  assert(retry.complete(tag, 19, [](read_destination, uint64_t) { return true; }) == protocol_status::invalid);
  assert(retry.complete(tag, 20, [](read_destination, uint64_t) { return false; }) == protocol_status::not_ready);
  assert(retry.active() == 1);
  assert(retry.complete(tag, 20, [](read_destination, uint64_t) { return true; }) == protocol_status::ok);
  assert(retry.begin_cycle(20) == protocol_status::ok);
  assert(retry.accept_next(&item, 1, accept, &tag) == protocol_status::backpressure);
  assert(retry.begin_cycle(21) == protocol_status::ok);
  assert(retry.accept_next(&item, 1, accept, &tag) == protocol_status::ok);
  // Compare indexed export selection with independent cyclic record traversal,
  // including word boundaries, non-power-of-two tails, refusal and reuse.
  for(unsigned limit: {1u,3u,63u,64u,65u,128u}) {
    frontend events(limit); std::mt19937 rng(17+limit);
    for(unsigned c=0;c<600;++c) {
      assert(events.begin_cycle(c)==protocol_status::ok);
      auto offer=make(rng()%ReadSourceCount,rng()%128,rng()%128);
      unsigned allocated;
      (void)events.accept_next(&offer,1,accept,&allocated);
      for(unsigned cursor=0;cursor<limit;++cursor) {
        int ref=-1;
        for(unsigned n=0;n<limit;++n) if(events.peek_export((cursor+n)%limit,c)) {ref=(cursor+n)%limit;break;}
        assert(events.next_export(cursor,c)==ref);
      }
      unsigned t=rng()%limit; const auto *record=events.lookup(t);
      if(record) {
        assert(events.outstanding(record->destination));
        if(events.peek_export(t,c)) assert(events.mark_exported(t,c)==protocol_status::ok);
        else if(record->exported) {
          if(rng()%3==0) assert(events.retry_export(t)==protocol_status::ok);
          else {auto d=record->destination; assert(events.complete(t,c,[](read_destination,uint64_t){return true;})==protocol_status::ok);assert(!events.outstanding(d));}
        }
      }
    }
  }
  puts("backend v1 reads PASS: source/holder RR, width4, 128 records, refusal, reserved landing, shuffled responses, next-cycle reuse");
}
