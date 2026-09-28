#include <array>
#include <cctype>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <unordered_map>

#include "../../libcuda/gpgpu_context.h"
#include "gpu-cache.h"
#include "gpu-sim.h"
#include "option_parser.h"
#include "rtcore_memory_functional_write.h"
#include "shared_l1_bank_frontend.h"

using bytes = std::array<unsigned char, 32>;
struct backing {
  std::map<uint64_t, bytes> data;
  unsigned writes = 0;
  void read_simulator_backing(uint64_t a, size_t n, void *p) {
    assert(n == 32 && !(a & 31));
    std::memcpy(p, data[a].data(), n);
  }
  void write_simulator_backing(uint64_t a, size_t n, const void *p) {
    assert(n == 32 && !(a & 31));
    std::memcpy(data[a].data(), p, n);
    ++writes;
  }
};
struct request {
  uint64_t arrival = 0, address = 0, delay = 1;
  bool write = false, accepted = false, completed = false;
  uint32_t mask = 0xffffffffu;
  bytes payload = {}, expected = {}, bound = {};
};
// WT + no-write-allocate does not generate internal write allocation/dirty
// eviction requests. Fail explicitly if that assumption changes.
struct allocator : mem_fetch_allocator {
  mem_fetch *alloc(new_addr_type, mem_access_type, unsigned, bool,
                   unsigned long long) const override {
    throw std::runtime_error("unexpected internal allocation");
  }
  mem_fetch *alloc(const warp_inst_t &, const mem_access_t &,
                   unsigned long long) const override {
    throw std::runtime_error("unexpected instruction allocation");
  }
};
struct test_case : mem_fetch_interface {
  gpgpu_context &ctx;
  memory_config &mem;
  l1d_cache_config cfg;
  allocator alloc;
  backing functional;
  std::vector<request> requests;
  std::vector<std::unique_ptr<mem_fetch>> owned;
  std::unique_ptr<l1_cache> cache;
  shared_l1_bank_frontend pool;
  std::unordered_map<mem_fetch *, unsigned> ids;
  struct reply {
    mem_fetch *mf;
    uint64_t due;
  };
  std::vector<reply> replies;
  std::vector<unsigned> write_acks;
  uint64_t now = 0, blocked_until = 0;
  unsigned lower_reads = 0, lower_writes = 0;
  unsigned completed = 0, hits = 0, misses = 0, retries = 0,
           reads_before_ack = 0;
  bool trace = false;
  test_case(gpgpu_context &c, memory_config &m, std::vector<request> input,
            uint64_t blocked = 0, bool verbose = false)
      : ctx(c),
        mem(m),
        requests(std::move(input)),
        blocked_until(blocked),
        trace(verbose) {
    cfg.l1_banks = 4;
    cfg.l1_banks_byte_interleaving = 32;
    cfg.l1_banks_hashing_function = LINEAR_SET_FUNCTION;
    cfg.l1_latency = 1;
    char layout[] = "S:1:128:4,L:T:m:N:L,A:2:4,4:0,32";
    cfg.init(layout, FuncCachePreferNone);
    cache.reset(new l1_cache("injected_L1", cfg, 0, 0, this, &alloc,
                             IN_L1D_MISS_QUEUE, nullptr));
    pool.configure(4, 1);
    for (unsigned i = 0; i < requests.size(); ++i) {
      auto &r = requests[i];
      assert(!(r.address & 31) && r.mask && r.delay);
      pool.enqueue(cfg.set_bank(r.address), r.arrival, r.write,
                   [this, i](uint64_t) { return issue(i); });
    }
  }
  bool full(unsigned, bool) const override { return now < blocked_until; }
  void push(mem_fetch *mf) override {
    if (mf->get_is_write())
      ++lower_writes;
    else
      ++lower_reads;
    replies.push_back({mf, now + requests.at(ids.at(mf)).delay});
  }
  virtual void finish(mem_fetch *mf) {
    auto &r = requests.at(ids.at(mf));
    assert(r.accepted && !r.completed);
    if (r.write) {
      auto before = functional.data;
      auto n = functional.writes;
      assert(rtcore::memory_functional::write_phase(
          &functional, r.address, r.mask, r.payload.data(), true, false, true));
      assert(before == functional.data && n == functional.writes);
      write_acks.push_back(ids.at(mf));
    } else {
      for (unsigned i = 0; i < 32; ++i)
        if (r.mask & (uint32_t{1} << i)) {
          if (r.bound[i] != r.expected[i]) {
            std::cerr << "read mismatch id=" << ids.at(mf) << " byte=" << i
                      << " expected=" << unsigned(r.expected[i])
                      << " actual=" << unsigned(r.bound[i]) << "\n";
            throw std::runtime_error("read value mismatch");
          }
        }
    }
    r.completed = true;
    ++completed;
    if (trace)
      std::cout << "complete " << now << " id=" << ids.at(mf) << " "
                << (r.write ? 'W' : 'R') << "\n";
  }
  bool issue(unsigned id) {
    auto &r = requests[id];
    assert(!r.accepted);
    if (!cache->data_port_free()) return false;
    active_mask_t lanes;
    lanes.set(0);
    mem_access_byte_mask_t mask;
    for (unsigned b = 0; b < 32; ++b)
      if (r.mask & (uint32_t{1} << b)) mask.set((r.address & 127) + b);
    mem_access_sector_mask_t sector;
    sector.set((r.address >> 5) & 3);
    mem_access_t access(r.write ? GLOBAL_ACC_W : GLOBAL_ACC_R, r.address, 32,
                        r.write, lanes, mask, sector, &ctx);
    std::unique_ptr<mem_fetch> mf(
        new mem_fetch(access, nullptr, 8, 0, 0, 0, &mem, now));
    std::list<cache_event> events;
    auto before = functional.data;
    const auto status = cache->access(r.address, mf.get(), now, events);
    if (status == RESERVATION_FAIL || status == HIT_RESERVED) {
      ++retries;
      assert(before == functional.data);
      if (trace)
        std::cout << "reject " << now << " id=" << id
                  << " status=" << cache_request_status_str(status) << "\n";
      return false;
    }
    assert(status == HIT || status == MISS || status == SECTOR_MISS);
    r.accepted = true;
    ids[mf.get()] = id;
    if (r.write)
      assert(rtcore::memory_functional::write_phase(
          &functional, r.address, r.mask, r.payload.data(), true, true, false));
    else {
      functional.read_simulator_backing(r.address, 32, r.bound.data());
      for (unsigned i = 0; i < id; ++i)
        if (requests[i].write && requests[i].accepted &&
            !requests[i].completed && requests[i].address == r.address) {
          ++reads_before_ack;
          break;
        }
    }
    if (trace)
      std::cout << "accept " << now << " id=" << id << " "
                << (r.write ? 'W' : 'R')
                << " status=" << cache_request_status_str(status) << "\n";
    if (status == HIT)
      ++hits;
    else
      ++misses;
    if (status == HIT && !was_read_sent(events) && !was_write_sent(events))
      finish(mf.get());
    owned.push_back(std::move(mf));
    return true;
  }
  virtual bool lower_busy() const { return !replies.empty(); }
  virtual void lower_cycle() {
    cache->cycle();  // real miss-queue backpressure and port replenishment
    // Downstream replies may overtake each other. Fill bandwidth remains
    // real.
    for (size_t i = 0; i < replies.size();) {
      const auto response = replies[i];
      auto &r = requests.at(ids.at(response.mf));
      if (response.due > now || (!r.write && !cache->fill_port_free())) {
        ++i;
        continue;
      }
      replies.erase(replies.begin() + i);
      if (r.write)
        finish(response.mf);
      else
        cache->fill(response.mf, now);
    }
  }
  void run(const char *name) {
    for (now = 0; completed < requests.size() || lower_busy(); ++now) {
      if (now > 100000) throw std::runtime_error("drain timeout");
      lower_cycle();
      while (cache->access_ready()) finish(cache->next_access());
      pool.cycle(now);
    }
    assert(pool.pending() == 0 && cache->num_mshr_entries() == 0 &&
           owned.size() == requests.size());
    unsigned writes = 0;
    for (const auto &r : requests) {
      assert(r.completed);
      writes += r.write;
    }
    assert(writes == functional.writes);
    std::cout << "PASS " << name << " requests=" << requests.size()
              << " hits=" << hits << " misses=" << misses
              << " retries=" << retries
              << " read_before_write_ack=" << reads_before_ack
              << " lower_reads=" << lower_reads
              << " lower_writes=" << lower_writes << " cycles=" << now
              << " pending=0\n";
  }
};
static request op(bool write, uint64_t address, unsigned value, uint64_t delay,
                  uint64_t arrival = 0, uint32_t mask = 0xffffffffu) {
  request r;
  r.write = write;
  r.address = address;
  r.payload.fill(value);
  r.expected.fill(value);
  r.delay = delay;
  r.arrival = arrival;
  r.mask = mask;
  return r;
}
static uint64_t number(const std::string &text) {
  size_t used = 0;
  if (text.empty() || text[0] == '-')
    throw std::runtime_error("invalid unsigned integer");
  const auto value = std::stoull(text, &used, 0);
  if (used != text.size()) throw std::runtime_error("invalid integer suffix");
  return value;
}
static std::vector<request> load(const char *path) {
  std::ifstream file(path);
  if (!file) throw std::runtime_error("cannot open trace");
  std::vector<request> out;
  std::string line;
  while (std::getline(file, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream in(line);
    std::string arrival, kind, address, mask, data, delay, extra;
    if (!(in >> arrival >> kind >> address >> mask >> data >> delay) ||
        (in >> extra))
      throw std::runtime_error("expected: arrival R/W address mask data delay");
    if (kind != "W" && kind != "R") throw std::runtime_error("bad direction");
    if (number(mask) > 0xffffffffull)
      throw std::runtime_error("mask exceeds 32 bits");
    request r = op(kind == "W", number(address), 0, number(delay),
                   number(arrival), number(mask));
    if (r.write) {
      auto v = number(data);
      if (v > 255) throw std::runtime_error("write byte >255");
      r.payload.fill(v);
    } else {
      if (data.size() != 64)
        throw std::runtime_error("read expected bytes must be 64 hex digits");
      for (unsigned char c : data)
        if (!std::isxdigit(c))
          throw std::runtime_error("invalid expected hex byte");
      for (unsigned i = 0; i < 32; ++i)
        r.expected[i] = std::stoul(data.substr(i * 2, 2), nullptr, 16);
    }
    if ((r.address & 31) || !r.mask || !r.delay ||
        (!out.empty() && r.arrival < out.back().arrival))
      throw std::runtime_error("invalid alignment/mask/delay/arrival order");
    out.push_back(r);
  }
  if (out.empty()) throw std::runtime_error("empty trace");
  return out;
}
#ifndef CACHE_INJECTION_NO_MAIN
int main(int argc, char **argv) {
  try {
    setenv("VULKAN_SIM_SHARED_L1_BANK_INGRESS", "1", 1);
    gpgpu_context ctx;
    memory_config mem(&ctx);
    auto options = option_parser_create();
    mem.reg_options(options);
    option_parser_delimited_string(
        options, "-gpgpu_cache:dl2 S:64:128:16,L:B:m:L:P,A:192:4,32:0,32", " ");
    mem.init();
    if (argc == 2) {
      test_case t(ctx, mem, load(argv[1]), 0, true);
      t.run("external");
      return 0;
    }
    if (argc != 1) throw std::runtime_error("usage: run.sh [trace]");
    {
      std::vector<request> r = {
          op(false, 0x1000, 0, 80),  op(true, 0x1000, 11, 150),
          op(false, 0x1000, 11, 10), op(true, 0x1000, 22, 3),
          op(false, 0x1000, 22, 10), op(false, 0x1000, 22, 1, 200)};
      test_case t(ctx, mem, r);
      t.run("old-fill-and-reversed-acks");
      assert(t.reads_before_ack >= 2 && t.hits && t.lower_reads == 1 &&
             t.lower_writes == 2 &&
             t.write_acks == std::vector<unsigned>({3, 1}));
    }
    {
      std::vector<request> r;
      for (unsigned i = 0; i < 12; ++i)
        r.push_back(op(false, 0x2000 + i * 128, 0, 50));
      test_case t(ctx, mem, r, 30);
      t.run("mshr-pressure-and-replacement");
      assert(t.retries &&
             t.cache->get_stats()(GLOBAL_ACC_R, MSHR_ENTRY_FAIL, true));
    }
    {
      std::vector<request> r;
      for (unsigned i = 0; i < 20; ++i)
        r.push_back(op(true, 0x3000 + i * 32, i + 1, 80 - i));
      for (unsigned i = 0; i < 20; ++i)
        r.push_back(op(false, 0x3000 + i * 32, i + 1, 5, 100));
      test_case t(ctx, mem, r, 30);
      t.run("write-miss-queue-pressure");
      assert(t.retries &&
             t.cache->get_stats()(GLOBAL_ACC_W, MISS_QUEUE_FULL, true));
    }
    for (unsigned seed = 0; seed < 20; ++seed) {
      std::mt19937 rng(seed);
      std::vector<request> r;
      bytes expected = {};
      for (unsigned i = 0; i < 100; ++i) {
        bool w = rng() % 2;
        uint32_t mask = rng() | 1u;
        auto q = op(w, 0x4000, rng() % 256, 1 + rng() % 60, i, mask);
        if (w) {
          for (unsigned b = 0; b < 32; ++b)
            if (mask & (uint32_t{1} << b)) expected[b] = q.payload[b];
        } else
          q.expected = expected;
        r.push_back(q);
      }
      test_case t(ctx, mem, r, 15);
      const auto name = std::string("random-masked-") + std::to_string(seed);
      t.run(name.c_str());
    }
    option_parser_destroy(options);
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}

#endif
