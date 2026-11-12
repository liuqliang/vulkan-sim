#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
#include "rtcore_simplified_numeric.h"
#include "rtcore_simplified_numeric_policy.h"
#include "rtcore_v05_canonical_ray.h"
using namespace rtcore::custom_compute;
static uint32_t bits(float x) {
  uint32_t b;
  std::memcpy(&b, &x, 4);
  return b;
}
static float val(uint32_t b) {
  float x;
  std::memcpy(&x, &b, 4);
  return x;
}
static inline bool same(const response& a, const response& b) {
  return a.data == b.data && a.inverse == b.inverse && a.tag == b.tag &&
         a.ray_tag == b.ray_tag && a.status == b.status && a.hit == b.hit;
}
static request prep(float d = 1) {
  request r;
  r.prepare_only = true;
  r.data[12] = r.data[13] = bits(.25f);
  r.data[14] = bits(-1);
  r.data[17] = bits(d);
  return r;
}
static request box() {
  request r;
  r.ray = for_aabb(evaluate_simplified(kind::instance, prep()).data);
  for (int i = 0; i < 3; ++i) r.data[3 + i] = bits(1);
  r.data[7] = bits(16);
  return r;
}
static request tri() {
  auto r = box();
  r.data = {};
  r.data[3] = bits(1);
  r.data[7] = bits(1);
  r.data[10] = bits(16);
  return r;
}
static request enter() {
  auto r = prep();
  r.prepare_only = false;
  r.data[0] = bits(2);
  r.data[4] = bits(3);
  r.data[8] = bits(4);
  r.data[9] = bits(.125f);
  return r;
}
static void numerical() {
  auto r = prep(3);
  auto x = evaluate_simplified(kind::instance, r);
  assert(x.hit && !x.status && x.inverse[2] == bits(1.f / 3));
  r = enter();
  x = evaluate_simplified(kind::instance, r);
  assert(x.hit && !x.status && val(x.data[0]) == .25f &&
         val(x.data[1]) == .75f && val(x.data[2]) == -4 && val(x.data[5]) == 4);
  r.data[0] = bits(std::numeric_limits<float>::quiet_NaN());
  assert(evaluate_simplified(kind::instance, r).status == 1);
  r = box();
  x = evaluate_simplified(kind::aabb, r);
  assert(x.hit && val(x.data[0]) == 1 && val(x.data[1]) == 2);
  r.ray[0] = bits(2);
  assert(!evaluate_simplified(kind::aabb, r).hit);
  r = box();
  r.ray[3] = bits(-0.f);
  assert(evaluate_simplified(kind::aabb, r).hit);
  r.data[6] = bits(2);
  r.data[7] = bits(1);
  assert(!evaluate_simplified(kind::aabb, r).hit);
  r = box();
  r.data[6] = r.data[7] = bits(1);
  assert(evaluate_simplified(kind::aabb, r).hit);
  // Ordinary slab does not outward-expand native 1/3.
  r = box();
  r.ray[5] = bits(3);
  r.ray[8] = bits(1.f / 3);
  x = evaluate_simplified(kind::aabb, r);
  assert(x.hit && x.data[0] == bits(1.f / 3));
  // Tiny nonzero direction on a slab face: 0*Inf must not become NaN/bypass.
  r = box();
  r.ray[2] = 0;
  r.ray[5] = 1;
  r.ray[8] = bits(std::numeric_limits<float>::infinity());
  x = evaluate_simplified(kind::aabb, r);
  assert(x.hit && x.data[0] == 0 && val(x.data[1]) == 16);
  r.ray[2] = bits(-1);
  assert(!evaluate_simplified(kind::aabb, r).hit);
  r = box();
  r.data[1] = bits(std::numeric_limits<float>::quiet_NaN());
  assert(evaluate_simplified(kind::aabb, r).status == 1);
  r = tri();
  x = evaluate_simplified(kind::triangle, r);
  assert(x.hit && !x.status && val(x.data[0]) == 1 && val(x.data[1]) == .25f &&
         val(x.data[2]) == .25f);
  unsigned front = x.data[3];
  for (int i = 0; i < 3; ++i) std::swap(r.data[3 + i], r.data[6 + i]);
  x = evaluate_simplified(kind::triangle, r);
  assert(x.hit && x.data[3] != front);
  r = tri();
  r.ray[0] = bits(2);
  assert(!evaluate_simplified(kind::triangle, r).hit);
  r = tri();
  r.data[9] = bits(1);
  assert(!evaluate_simplified(kind::triangle, r).hit);
  r = tri();
  r.data[3] = 0;
  r.data[7] = 0;
  assert(!evaluate_simplified(kind::triangle, r).hit);
  r = tri();
  r.ray[0] = bits(.5f);
  r.ray[1] = bits(.5f);
  assert(evaluate_simplified(kind::triangle, r).hit);
  // Analytical interior hits over a deterministic grid, not RTL pixel equality.
  for (int i = 1; i < 32; ++i)
    for (int j = 1; j < 32 - i; ++j) {
      r = tri();
      r.ray[0] = bits(i / 32.f);
      r.ray[1] = bits(j / 32.f);
      x = evaluate_simplified(kind::triangle, r);
      assert(x.hit && val(x.data[0]) == 1 && val(x.data[1]) == i / 32.f &&
             val(x.data[2]) == j / 32.f);
    }
  setenv("VULKAN_SIM_RTCORE_CUSTOM_COMPUTE", "1", 1);
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "simplified", 1);
  assert(rtcore::v05::canonical_ray::inverse_direction_matches(3, 1.f / 3));
  assert(!rtcore::v05::canonical_ray::inverse_direction_matches(3, .5f));
  assert(rtcore::v05::canonical_ray::inverse_direction_matches(
      std::numeric_limits<float>::denorm_min(),
      std::numeric_limits<float>::infinity()));
  assert(numeric_backend_valid());
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "typo", 1);
  assert(!numeric_backend_valid());
  unsetenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND");
  assert(numeric_backend_valid() && !simplified_numeric_enabled());
  std::puts("SIMPLIFIED_NUMERIC_PASS");
}
#ifndef NUMERIC_ONLY
static void timed(kind k) {
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "rtl", 1);
  engine ref(k);
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "simplified", 1);
  engine fast(k);
  std::vector<request> requests;
  for (int i = 0; i < 30; ++i) {
    auto r = k == kind::aabb       ? box()
             : k == kind::triangle ? tri()
                                   : (i % 2 ? prep(3) : enter());
    // Duplicate both external identifiers on each consecutive pair. Distinct
    // payloads stress projection identity without assuming tags are unique.
    r.tag = i / 2;
    r.ray_tag = i / 2;
    if (k != kind::instance) {
      r.ray[2] = bits(-1.f - i);
      r.data[k == kind::aabb ? 7 : 10] = bits(100);
    }
    requests.push_back(r);
  }
  unsigned sent = 0, done = 0, peak = 0, blocked = 0;
  bool holding = false;
  response held{};
  std::vector<bool> retired(requests.size(), false);
  for (unsigned c = 0; c < 20000 && done < requests.size(); ++c) {
    const bool ready = c % 151 >= 100 && c % 7 != 0;
    const request* offer = sent < requests.size() ? &requests[sent] : nullptr;
    const auto a = ref.step(offer, ready), b = fast.step(offer, ready);
    assert(a.request_ready == b.request_ready && a.accepted == b.accepted &&
           a.response_valid == b.response_valid && a.consumed == b.consumed);
    if (holding) {
      assert(b.response_valid && same(held, b.result));
      ++blocked;
    }
    holding = b.response_valid && !ready;
    held = b.result;
    if (b.accepted) ++sent;
    peak = std::max(peak, sent - done);
    assert(peak <= 2);
    if (b.consumed) {
      assert(a.result.tag == b.result.tag &&
             a.result.ray_tag == b.result.ray_tag);
      bool found = false;
      for (unsigned i = 0; i < sent; ++i)
        if (!retired[i] &&
            same(evaluate_simplified(k, requests[i]), b.result)) {
          retired[i] = true;
          found = true;
          break;
        }
      assert(found);
      ++done;
    }
  }
  assert(done == requests.size() && peak == 2 && blocked);
  // Reset while a response is stalled, then immediately reuse all frames.
  request r = requests[0];
  bool accepted = false, seen = false;
  for (int i = 0; i < 2000 && !seen; ++i) {
    auto a = ref.step(accepted ? nullptr : &r, false),
         b = fast.step(accepted ? nullptr : &r, false);
    assert(a.accepted == b.accepted && a.response_valid == b.response_valid);
    accepted |= b.accepted;
    seen = b.response_valid;
  }
  assert(seen);
  ref.reset();
  fast.reset();
  for (int i = 0; i < 5; ++i) {
    assert(!ref.step(nullptr, true).response_valid);
    assert(!fast.step(nullptr, true).response_valid);
  }
  accepted = false;
  seen = false;
  for (int i = 0; i < 2000 && !seen; ++i) {
    auto a = ref.step(accepted ? nullptr : &r, true),
         b = fast.step(accepted ? nullptr : &r, true);
    assert(a.accepted == b.accepted && a.response_valid == b.response_valid);
    accepted |= b.accepted;
    if (b.consumed) {
      assert(same(b.result, evaluate_simplified(k, r)));
      seen = true;
    }
  }
  assert(seen);
  std::printf(
      "SIMPLIFIED_TIMING_PASS kind=%d completed=%u peak=%u blocked=%u "
      "reset_reuse=1\n",
      int(k), done, peak, blocked);
}
#endif
int main() {
  numerical();
#ifndef NUMERIC_ONLY
  for (auto k : {kind::instance, kind::aabb, kind::triangle}) timed(k);
  setenv("VULKAN_SIM_RTCORE_NUMERIC_BACKEND", "typo", 1);
  bool rejected = false;
  try {
    engine bad(kind::aabb);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);
#endif
}
