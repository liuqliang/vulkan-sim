#include "rtcore_custom_compute.h"
#include "rtcore_custom_reciprocal_check.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace rtcore::custom_compute;
struct sample {
  unsigned mode, prepare_only, status, hit;
  std::array<uint32_t, 6> expected;
  data_words data{}, preparation{};
  response prepared;
};
struct timing { unsigned tag, launch, complete; };
using timings = std::array<std::array<std::vector<timing>, 3>, 3>;

static uint32_t hex(const std::string& s) { return std::stoul(s, nullptr, 16); }
static bool equal(const response& a, const response& b) {
  return a.data == b.data && a.inverse == b.inverse && a.tag == b.tag &&
         a.ray_tag == b.ray_tag && a.status == b.status && a.hit == b.hit;
}
static response single(engine& e, const request& r, unsigned* latency = nullptr) {
  bool sent = false;
  unsigned start = 0;
  for (unsigned c = 0; c < 2000; ++c) {
    const auto edge = e.step(sent ? nullptr : &r, true);
    if (edge.accepted) { assert(!sent); sent = true; start = c; }
    if (edge.consumed) {
      assert(sent);
      if (latency) *latency = c - start;
      return edge.result;
    }
  }
  throw std::runtime_error("compute timed out");
}

static request make_request(const sample& s, unsigned unit, unsigned id) {
  request r;
  r.data = unit == 0 ? s.preparation : s.data;
  r.prepare_only = s.prepare_only;
  r.tag = id;
  r.ray_tag = 0x5000 + id;
  r.ray = unit == 1 ? for_aabb(s.prepared.data) : for_triangle(s.prepared.data);
  return r;
}
static void check(const response& r, const sample& s, unsigned unit, unsigned id) {
  assert(r.tag == id && r.ray_tag == 0x5000 + id);
  if (unit == 0) {
    assert(r.status == s.prepared.status && r.hit == s.prepared.hit);
    assert(r.data == s.prepared.data && r.inverse == s.prepared.inverse);
    if (!r.status && r.data[12]) for(unsigned axis=0;axis<3;++axis)
      if (r.inverse[axis] != reciprocal_check_bits(r.data[3+axis])) {
        std::cerr << "reciprocal mismatch sample=" << id << " axis=" << axis << std::hex
          << " direction=" << r.data[3+axis] << " actual=" << r.inverse[axis]
          << " expected=" << reciprocal_check_bits(r.data[3+axis]) << std::dec << '\n';
        std::abort();
      }
  } else {
    if (r.status != s.status || r.hit != bool(s.hit) ||
        (r.hit && !std::equal(s.expected.begin(), s.expected.end(), r.data.begin()))) {
      std::cerr << "frozen numeric mismatch unit=" << unit << " sample=" << id << '\n';
      std::abort();
    }
  }
}

static void stream(const std::vector<sample>& samples, unsigned unit,
                   const std::vector<unsigned>& plan, bool stalls,
                   const std::vector<timing>* expected = nullptr) {
  engine e(static_cast<kind>(unit));
  std::vector<int> launched(plan.size(), -1);
  unsigned sent = 0, completed = 0, peak = 0, first = 0, held_cycles = 0;
  bool blocked = false;
  response held;
  for (unsigned cycle = 0; cycle < 300000 && completed != plan.size(); ++cycle) {
    const bool ready = !stalls || (cycle % 113 >= 77 && cycle % 7 != 0);
    request r = make_request(samples[plan[sent < plan.size() ? sent : 0]], unit, sent);
    const auto edge = e.step(sent < plan.size() ? &r : nullptr, ready);
    if (blocked) { assert(edge.response_valid && equal(edge.result, held)); ++held_cycles; }
    blocked = edge.response_valid && !ready;
    held = edge.result;
    if (edge.accepted) {
      if (sent == 0) first = cycle;
      launched[sent++] = cycle;
      peak = std::max(peak, sent - completed);
      assert(sent - completed <= 2);
    }
    if (edge.consumed) {
      const unsigned id = edge.result.tag;
      assert(id < sent && launched[id] >= 0);
      check(edge.result, samples[plan[id]], unit, id);
      if (expected) {
        const auto& ref = expected->at(completed);
        const unsigned base = expected->front().launch;
        if (ref.tag != id || ref.launch - base != unsigned(launched[id]) - first ||
            ref.complete - base != cycle - first)
          throw std::runtime_error("frozen cycle mismatch unit=" + std::to_string(unit));
      }
      launched[id] = -1;
      ++completed;
    }
  }
  assert(completed == plan.size());
  if (plan.size() > 2) assert(peak == 2);
  if (stalls) assert(held_cycles > 0);
  for (int owner : launched) assert(owner == -1);
  for (unsigned c = 0; c < 200; ++c) assert(!e.step(nullptr, true).response_valid);
  // Cancel two accepted unfinished operations and verify no late response.
  unsigned injected = 0;
  for (unsigned c = 0; c < 5 && injected < 2; ++c) {
    auto r = make_request(samples[plan[0]], unit, injected);
    if (e.step(&r, false).accepted) ++injected;
  }
  assert(injected == 2);
  e.reset();
  for (unsigned c = 0; c < 250; ++c) assert(!e.step(nullptr, true).response_valid);
  auto r = make_request(samples[plan[0]], unit, 0);
  check(single(e, r), samples[plan[0]], unit, 0);
}

int main(int argc, char** argv) {
  assert(argc == 3);
  std::ifstream in(argv[1]);
  unsigned count;
  std::array<unsigned, 3> seeds;
  in >> count >> seeds[0] >> seeds[1] >> seeds[2];
  assert(in && count < 0x4000);
  std::vector<sample> samples(count);
  for (auto& s : samples) {
    std::string expected, word;
    in >> s.mode >> s.prepare_only >> s.status >> s.hit >> expected;
    assert(expected.size() == 48);
    for (unsigned i = 0; i < 6; ++i) s.expected[i] = hex(expected.substr(40 - i * 8, 8));
    for (unsigned i = 0; i < 32; ++i) { in >> word; if (i < 18) s.data[i] = hex(word); }
    for (auto& w : s.preparation) { in >> word; w = hex(word); }
  }
  assert(in);
  timings trace;
  std::ifstream recorded(argv[2]);
  std::string line;
  while (std::getline(recorded, line)) {
    std::istringstream row(line);
    char type; unsigned phase, unit, tag, cid, launch, complete;
    row >> type;
    if (type != 'R') continue;
    row >> phase >> unit >> tag >> cid >> launch >> complete;
    if (phase == 1 || phase == 2) trace[phase][unit].push_back({tag, launch, complete});
  }
  assert(recorded.eof());

  // Check actual RAW field extraction and distinguish forward translation from
  // the inverse-translation column (deliberately poisoned, never a consumer).
  auto put32 = [](uint8_t* p, uint32_t w) {
    for (unsigned i = 0; i < 4; ++i) p[i] = w >> (i * 8);
  };
  std::array<uint8_t, 128> raw{};
  for (unsigned i : {0u, 4u, 8u}) put32(raw.data() + 16 + i * 4, 0x3f800000);
  put32(raw.data() + 52, 0x3e000000); // b.x=1/8
  for (unsigned i = 116; i < 128; ++i) raw[i] = 0xff;
  ray_bits world{{0x3e800000, 0x3e800000, 0xbf800000, 0, 0, 0x3f800000}};
  request enter;
  enter.data = instance_operands(raw, world);
  engine transformed(kind::instance);
  auto object = single(transformed, enter);
  assert(object.hit && object.data[0] == 0x3e000000 && object.data[1] == world[1]);
  std::array<uint8_t, 64> leaf{};
  for (unsigned i = 0; i < 9; ++i) put32(leaf.data() + 16 + i * 4, i + 1);
  auto triangle = triangle_operands(leaf, 0, 0x41200000);
  std::fill(leaf.begin() + 52, leaf.end(), 0xff); // Parent/control, no vertex4.
  assert(triangle == triangle_operands(leaf, 0, 0x41200000));
  for (unsigned i = 0; i < 9; ++i) assert(triangle[i] == i + 1);
  std::array<uint32_t, 6> bounds{{1, 2, 3, 4, 5, 6}};
  auto box = aabb_operands(bounds, 7, 8);
  for (unsigned i = 0; i < 18; ++i) assert(box[i] == (i < 8 ? i + 1 : 0));

  // Fixture preparation only. The runtime must separately schedule, charge and
  // commit this work; this test does not claim that runtime integration exists.
  engine prepare(kind::instance);
  unsigned prepared_ok = 0;
  for (unsigned i = 0; i < count; ++i) {
    auto& s = samples[i];
    request r;
    r.data = s.preparation;
    r.prepare_only = s.prepare_only;
    s.prepared = single(prepare, r);
    if (s.mode == 0) {
      assert(s.prepared.status == s.status && s.prepared.hit == bool(s.hit));
      if (s.hit) assert(std::equal(s.expected.begin(), s.expected.end(), s.prepared.data.begin()));
    }
    if (s.prepared.hit) {
      ray_bits ray;
      std::copy_n(s.prepared.data.begin(), 6, ray.begin());
      auto restored = expand(ray, s.prepared.inverse, pack(s.prepared.data));
      // Exact valid consumer projections, including signed zero/disabled axes.
      assert(for_aabb(restored) == for_aabb(s.prepared.data));
      assert(for_triangle(restored) == for_triangle(s.prepared.data));
      ++prepared_ok;
    }
  }
  unsigned streams = 0;
  for (unsigned unit = 0; unit < 3; ++unit) {
    std::vector<unsigned> plan;
    for (unsigned i = 0; i < count; ++i) if (unit == 0 || samples[i].mode == unit) plan.push_back(i);
    stream(samples, unit, plan, false);
    stream(samples, unit, plan, true);
    for (unsigned phase = 1; phase <= 2; ++phase) {
      std::vector<unsigned> repeat(phase == 1 ? 1 : 256, seeds[unit]);
      assert(trace[phase][unit].size() == repeat.size());
      stream(samples, unit, repeat, false, &trace[phase][unit]);
    }
    streams += 4;
  }
  // Independent host workers own independent model contexts, even same tags.
  std::vector<std::thread> workers;
  for (unsigned w = 0; w < 4; ++w) workers.emplace_back([&, w] {
    unsigned unit = w % 3;
    stream(samples, unit, std::vector<unsigned>(64, seeds[unit]), true);
  });
  for (auto& w : workers) w.join();
  std::cout << "CUSTOM_CPP_PASS samples=" << count << " prepared=" << prepared_ok
            << " streams=" << streams << " workers=4 frozen_cycle_responses=771\n";
}
