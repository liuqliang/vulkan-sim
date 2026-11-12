#include <cassert>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include "rtcore_simplified_numeric_policy.h"
#include "rtcore_simplified_pipeline.h"
using namespace rtcore::custom_compute;
static uint32_t bits(float v) {
  uint32_t b;
  std::memcpy(&b, &v, 4);
  return b;
}
static request input(kind k, unsigned id) {
  request r;
  r.tag = id % 2;
  r.ray_tag = id % 3;
  r.ray[0] = r.ray[1] = bits(.25f);
  r.ray[2] = bits(-1.f - id % 32);
  r.ray[5] = r.ray[8] = bits(1);
  if (k == kind::aabb) {
    for (int i = 3; i < 6; ++i) r.data[i] = bits(1);
    r.data[7] = bits(100);
  } else {
    r.data[3] = r.data[7] = bits(1);
    r.data[10] = bits(100);
  }
  // Include normal miss and invalid data; neither gets a timing shortcut.
  if (id % 5 == 1) r.ray[0] = bits(2);
  if (id % 13 == 2) r.data[0] = bits(std::numeric_limits<float>::quiet_NaN());
  return r;
}
static bool same(const response& a, const response& b) {
  return a.tag == b.tag && a.ray_tag == b.ray_tag && a.hit == b.hit &&
         a.status == b.status && a.data == b.data && a.inverse == b.inverse;
}
template <class P>
static void exercise(P& p, kind k, unsigned latency) {
  // No backpressure: consecutive accepts and exact latency, including misses.
  const unsigned n = 2 * latency + 11;
  for (unsigned c = 0; c < n + latency; ++c) {
    auto r = input(k, c);
    auto e = p.step(c < n ? &r : nullptr, true);
    assert(e.request_ready && e.accepted == (c < n));
    assert(e.response_valid == (c >= latency));
    if (c >= latency)
      assert(e.consumed &&
             same(e.result, evaluate_simplified(k, input(k, c - latency))));
  }
  assert(!p.step(nullptr, true).response_valid);
  // Independent reference uses advancement timestamps, not stage rotation.
  struct item {
    unsigned due;
    response r;
  };
  std::deque<item> q;
  unsigned ticks = 0, sent = 0, completed = 0, held = 0;
  bool holding = false;
  response prior{};
  p.reset();
  for (unsigned c = 0; c < 600 + latency; ++c) {
    bool ready = c >= 600 || (c % 97 >= 61 && c % 7 != 0);
    bool offer = c < 600 && c % 5 != 0;
    auto r = input(k, sent);
    const bool expected_valid = !q.empty() && q.front().due <= ticks;
    const bool advance = k == kind::triangle
                             ? (q.size() < latency || (expected_valid && ready))
                             : (!expected_valid || ready);
    auto e = p.step(offer ? &r : nullptr, ready);
    assert(e.response_valid == expected_valid && e.request_ready == advance);
    assert(e.accepted == (offer && advance) &&
           e.consumed == (expected_valid && ready));
    if (expected_valid) assert(same(e.result, q.front().r));
    if (holding) {
      assert(e.response_valid && same(prior, e.result));
      ++held;
    }
    holding = e.response_valid && !ready;
    prior = e.result;
    if (e.consumed) {
      q.pop_front();
      ++completed;
    }
    if (e.accepted) {
      q.push_back({ticks + latency, evaluate_simplified(k, r)});
      ++sent;
    }
    if (advance || k == kind::triangle) ++ticks;
    assert(q.size() <= latency);
  }
  assert(q.empty() && sent == completed && held);
  // Reset a completely full pipeline with its output blocked; no stale
  // response.
  p.reset();
  for (unsigned i = 0; i < latency; ++i) {
    auto r = input(k, i);
    assert(p.step(&r, false).accepted);
  }
  auto r = input(k, 99);
  for (int i = 0; i < 7; ++i) {
    auto e = p.step(&r, false);
    assert(e.response_valid && !e.accepted && !e.request_ready && !e.consumed);
  }
  p.reset();
  for (unsigned i = 0; i < latency + 2; ++i)
    assert(!p.step(nullptr, true).response_valid);
  assert(p.step(&r, true).accepted);
  for (unsigned i = 1; i <= latency; ++i) {
    auto e = p.step(nullptr, true);
    assert(e.response_valid == (i == latency));
    if (e.consumed) assert(same(e.result, evaluate_simplified(k, r)));
  }
  std::printf(
      "PIPELINE_PASS kind=%d latency=%u ii=1 stream=%u stalled=%u "
      "reset_full=1\n",
      int(k), latency, sent, held);
}
int main() {
  for (auto k : {kind::aabb, kind::triangle})
    for (unsigned l : {1u, 2u, 7u, 23u, 38u}) {
      simplified_pipeline p(k, l);
      exercise(p, k, l);
#ifdef TEST_ENGINE
      setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "simplified", 1);
      setenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING", "pipeline", 1);
      const auto text = std::to_string(l);
      setenv("VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY", text.c_str(), 1);
      setenv("VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY", text.c_str(), 1);
      engine e(k);
      exercise(e, k, l);
#endif
    }
  for (unsigned l : {0u, 4096u, std::numeric_limits<unsigned>::max()}) {
    bool rejected = false;
    try {
      simplified_pipeline p(kind::aabb, l);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
  }
  bool rejected = false;
  try {
    simplified_pipeline p(kind::instance, 3);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "simplified", 1);
  setenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING", "pipeline", 1);
  setenv("VULKAN_SIM_RTCORE_TRIANGLE_PIPELINE_LATENCY", "7", 1);
  for (const char* bad :
       {"", "0", "-1", "+1", " 2", "2x", "4096", "999999999999999999999999"}) {
    setenv("VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY", bad, 1);
    assert(!compute_timing_configuration_valid());
#ifdef TEST_ENGINE
    bool rejected = false;
    try {
      engine e(kind::aabb);
    } catch (const std::invalid_argument&) {
      rejected = true;
    }
    assert(rejected);
#endif
  }
  setenv("VULKAN_SIM_RTCORE_AABB_PIPELINE_LATENCY", "4095", 1);
  assert(compute_timing_configuration_valid());
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "rtl", 1);
  assert(!compute_timing_configuration_valid());
  setenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING", "typo", 1);
  assert(!compute_timing_configuration_valid());
  unsetenv("VULKAN_SIM_RTCORE_COMPUTE_TIMING");
  assert(compute_timing_configuration_valid());
  std::puts("PIPELINE_SUITE_PASS");
}
