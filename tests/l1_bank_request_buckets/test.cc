#include "l1_bank_request_buckets.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>

struct request {
  unsigned origin;
  unsigned sector;
  unsigned bank;
  uint32_t mask;
};

int main() {
  l1_bank_request_buckets<request> buckets;
  // Preserve the original back-to-front issue order within each bank.
  std::list<request> pending = {
      {7, 3, 2, 8}, {7, 2, 1, 4}, {7, 1, 0, 2}, {7, 0, 0, 1}};
  const auto bank_for = [](const request &r) { return r.bank; };
  buckets.bind(pending, 7, 4, bank_for);
  std::vector<unsigned> sent;
  assert(buckets.issue([&](unsigned bank, const request &r) {
    assert(r.origin == 7 && r.mask == (1u << r.sector));
    assert(bank == r.bank);
    sent.push_back(r.sector);
    return true;
  }) == 3);
  assert((sent == std::vector<unsigned>{0, 2, 3}));
  assert(pending.size() == 1 && pending.back().sector == 1);
  buckets.bind(pending, 7, 4, bank_for);
  assert(buckets.issue([](unsigned, const request &) { return false; }) == 0);
  assert(pending.size() == 1);
  assert(buckets.issue([](unsigned, const request &r) {
    assert(r.origin == 7 && r.sector == 1 && r.mask == 2);
    return true;
  }) == 1);
  assert(pending.empty());

  // Backpressure + out-of-order completions across many original requests.
  // Independently construct the expected per-bank arrival order and verify
  // no loss, duplicates, altered masks, or early parent completion.
  std::mt19937 rng(928);
  for (unsigned trial = 0; trial < 100; ++trial) {
    std::vector<std::deque<request> > expected(4);
    unsigned outstanding[32] = {};
    std::vector<request> flight;
    std::set<unsigned> accepted;
    std::set<unsigned> completed;
    for (unsigned i = 0; i < 128; ++i) {
      request r = {i / 4, i, static_cast<unsigned>(rng() % 4u),
                   uint32_t(1u << (i % 32))};
      pending.push_front(r);
      expected[r.bank].push_back(r);
      ++outstanding[r.origin];
    }
    for (unsigned cycle = 0; !pending.empty(); ++cycle) {
      assert(cycle < 1000);
      buckets.bind(pending, 100 + trial, 4, bank_for);
      unsigned bank_mask = 0;
      buckets.issue([&](unsigned bank, const request &r) {
        assert((bank_mask & (1u << bank)) == 0);
        bank_mask |= 1u << bank;
        const request &want = expected[bank].front();
        assert(r.sector == want.sector && r.origin == want.origin);
        assert(r.mask == want.mask);
        if (rng() % 3 == 0) return false;
        assert(accepted.insert(r.sector).second);
        expected[bank].pop_front();
        flight.push_back(r);
        return true;
      });
      if (!flight.empty() && rng() % 2) {
        const unsigned pick = rng() % flight.size();
        const request r = flight[pick];
        assert(completed.insert(r.sector).second);
        assert(outstanding[r.origin] != 0);
        --outstanding[r.origin];
        flight.erase(flight.begin() + pick);
      }
    }
    std::shuffle(flight.begin(), flight.end(), rng);
    for (const request &r : flight) {
      assert(completed.insert(r.sector).second);
      assert(outstanding[r.origin] != 0);
      --outstanding[r.origin];
    }
    for (unsigned n : outstanding) assert(n == 0);
    for (const auto &queue : expected) assert(queue.empty());
    assert(accepted.size() == 128 && completed.size() == 128);
  }
  std::puts("PASS: bank HOL bypass, rejection/retry, origin/mask preservation, "
            "100 randomized drain/response schedules");
}
