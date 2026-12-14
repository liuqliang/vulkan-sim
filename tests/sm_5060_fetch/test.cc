#include <cassert>
#include <cstdio>

#include "sm_5060_fetch.h"

using sm_5060_fetch::frontend;
using sm_5060_fetch::path;

static void jump_and_walk() {
  for (unsigned offset = 0; offset < 128; offset += 16) {
    frontend f;
    assert(!f.enabled());
    f.configure(5);
    f.request(0, 0, 0);
    const auto &start = f.request(0, 0, 22);
    assert(start.start && start.ready == 23 && start.requested == 0);
    f.issued(0, 16, 512 + offset, 23);
    const auto &cold = f.request(0, 512 + offset, 45);
    assert(cold.source == path::forwarded && cold.ready == 46 + offset / 32);
    const uint64_t at = cold.ready;
    f.issued(0, 16, 0, at);
    const auto &hot = f.request(0, 0, at + 4);
    assert(hot.source == path::hit && hot.ready == at + 10);
    f.issued(0, 16, 16, at + 10);
    assert(f.request(0, 16, at + 10).ready == at + 10);
    assert(f.resident(0, 512 + 384, at + 40) == (offset == 112));
  }
  frontend f;
  f.configure(1);
  f.request(0, 0, 0);
  for (unsigned i = 0; i < 48; ++i) {
    uint64_t now = 23 + i * 4;
    const auto &t = f.request(0, i * 16, now);
    assert(t.ready <= now && (i == 0 || t.source == path::sequential));
    f.issued(0, 16, i * 16 + 16, now);
  }
}

static void sharing_and_reuse() {
  frontend f;
  f.configure(9);
  f.request(0, 0, 0);
  f.request(1, 0, 0);
  f.request(4, 0, 1);
  f.request(8, 4096, 2);
  f.release(8);  // a queued lookup is stale on slot reuse
  f.request(8, 0, 2);
  assert(f.request(0, 0, 18).ready == 23);
  assert(f.request(1, 0, 18).ready == 23);
  assert(!f.resident(0, 0, 18));
  assert(f.resident(4, 0, 19));
  assert(!f.resident(2, 0, 19));
  const auto &second = f.request(4, 0, 19);
  assert(second.lookup == 3 && second.source == path::merged &&
         second.ready == 30);
  assert(f.request(8, 0, 19).lookup == 9);
  assert(!f.resident(8, 4096, 100));
  f.release(4);
  const auto &reuse = f.request(4, 0, 100);
  assert(reuse.source == path::hit && reuse.start && reuse.ready == 114);
}

static void capacity(bool pin) {
  frontend f;
  f.configure(5);
  f.request(0, 0, 0);
  if (pin) f.request(4, 0, 1);
  for (unsigned i = 0; i < 12; ++i) {
    const uint64_t now = 50 * (i + 1);
    assert(f.resident(0, 0, now));
    assert(f.resident(0, 256, now));
    f.issued(0, 16, (i + 1) * 512, now);
  }
  assert(f.resident(0, 0, 650) == pin);
  assert(f.resident(0, 512, 650) != pin);
  assert(f.resident(0, 12 * 512, 650));
  unsigned count = 0;
  for (unsigned i = 0; i < 13 * 4; ++i) count += f.resident(0, i * 128, 650);
  assert(count == 36);
}

static void partial_packet() {
  frontend f;
  f.configure(1, 4, 3);
  f.request(0, 128, 0);
  assert(f.resident(0, 256, 40));
  f.issued(0, 16, 0, 40);
  // x+1 is already present. Reserving x before probing x+2 skips
  // the checked line, evicts x+2, and requires a separate later fill.
  assert(f.resident(0, 128, 42));
  assert(!f.resident(0, 256, 42));
  assert(f.request(0, 0, 63).ready == 63);
  assert(!f.resident(0, 256, 79));
  assert(f.resident(0, 256, 80));
}

static void many_warps() {
  frontend f;
  f.configure(48);
  unsigned pc[48] = {}, issued[48] = {};
  for (unsigned w = 0; w < 48; ++w) f.request(w, 0, 0);
  for (unsigned now = 1; now < 10000; ++now) {
    unsigned busy = 0;
    for (unsigned i = 0; i < 48; ++i) {
      const unsigned w = (i + now) % 48, port = 1u << (w % 4);
      if ((busy & port) || f.request(w, pc[w], now).ready > now) continue;
      busy |= port;
      ++issued[w];
      pc[w] = issued[w] % 7 ? pc[w] + 16 : 512 * ((w + issued[w]) % 31);
      f.issued(w, 16, pc[w], now);
    }
  }
  for (unsigned count : issued) assert(count > 100);
}

static void retry(unsigned gap) {
  frontend f;
  f.configure(5);
  f.request(0, 0, 0);
  f.request(4, 0, 30);
  f.issued(0, 16, 128, 60);
  f.issued(4, 16, 256, 60 + gap);
  const auto &first = f.request(0, 128, 69);
  const auto &second = f.request(4, 256, 69);
  assert(first.ready == 70 + ((gap == 7 || gap == 8) ? 3 : 0));
  assert(second.ready == 70 + gap + (gap <= 5 ? 3 : 0));
}

static void control_timing() {
  using namespace sm_5060_simt;
  for (unsigned w = 1; w <= 11; ++w) {
    frontend f;
    f.configure(1);
    f.request(0, 0, 0);
    const control branch(marker::branch, w), sync(marker::fallthrough_sync, w);
    assert(!resolve(event::none, sync, false).prepare);
    assert(!resolve(event::none, {}, true).prepare);
    f.issued(0, 16, 16, 50, resolve(event::split, branch, true));
    unsigned first = 50 + (w < 5 ? 10 : std::max(7u, w));
    assert(!f.can_issue(0, 16, first - 1));
    assert(f.can_issue(0, 16, first));
    assert(f.request(0, 16, first).source == path::sequential);
    f.issued(0, 16, 128, first, resolve(event::park, {}, false));
    assert(!f.can_issue(0, 128, first + 15));
    assert(f.can_issue(0, 128, first + 16));
    auto when = first + 16;
    // Contiguous successors must still re-fetch on both kinds of release.
    for (unsigned i = 0; i < 2; ++i) {
      const auto a = resolve(i ? event::none : event::resume, sync, true);
      assert(a.kind == (i ? event::uniform : event::resume));
      const unsigned pc = 144 + i * 16;
      f.issued(0, 16, pc, when, a);
      when += (w < 5 ? 16 : 13);
      assert(!f.can_issue(0, pc, when - 1));
      assert(f.can_issue(0, pc, when));
      const auto &t = f.request(0, pc, when);
      assert(t.source == path::hit && t.lookup == when - 10);
    }
  }
}

static void deferred_redirects() {
  using namespace sm_5060_simt;
  frontend f;
  f.configure(9, 4, 36, false);
  for (unsigned w : {0u, 4u, 8u}) f.request(w, 0, w * 6);
  f.issued(0, 16, 128, 80, resolve(event::park, {}, false));    // due at 86
  f.issued(4, 16, 16, 81, resolve(event::resume, {}, true));    // due at 84
  f.issued(8, 16, 256, 82);
  assert(f.request(8, 256, 82).lookup == 82);
  assert(f.request(4, 16, 90).lookup == 85);
  assert(f.request(0, 128, 90).lookup == 88);
  f.issued(0, 16, 144, 101, resolve(event::resume, {}, true));
  f.release(0);
  f.request(0, 32, 102);
  const auto &t = f.request(0, 32, 130);
  assert(t.start && t.requested == 102 && t.lookup == 102 && t.ready == 116);
}

int main() {
  control_timing();
  deferred_redirects();
  jump_and_walk();
  sharing_and_reuse();
  capacity(false);
  capacity(true);
  partial_packet();
  many_warps();
  for (unsigned gap = 3; gap <= 9; ++gap) retry(gap);
  puts(
      "PASS L0: offset, sequential, line end, merge, slot reuse, FIFO, pins, "
      "partial packets, 48-warp progress and retry");
}
