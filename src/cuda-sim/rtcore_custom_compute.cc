#include "rtcore_custom_compute.h"
#include "rtcore_simplified_numeric.h"
#include "rtcore_simplified_numeric_policy.h"
#include "rtcore_simplified_pipeline.h"

#include <algorithm>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include "verilated.h"
#include "VrtcAabb.h"
#include "VrtcTriangle.h"
#include "VrtcInstance.h"

namespace rtcore {
namespace custom_compute {

struct engine::implementation {
  virtual ~implementation() = default;
  virtual edge_result step(const request*, bool, bool) = 0;

  template <class Model> struct concrete;
  struct simplified;
  struct pipelined;
};

template <class Model>
struct engine::implementation::concrete final : engine::implementation {
  // Context must outlive the model. One thread per engine; no shared globals
  // carrying input, cycle or numerical state between Simulator workers.
  VerilatedContext context;
  Model model;

  // Generated models are cache-line aligned. C++14's ordinary operator new
  // does not guarantee this extended alignment (unlike C++17 aligned new).
  static void* operator new(std::size_t size) {
    void* memory = nullptr;
    if (posix_memalign(&memory, alignof(concrete), size)) throw std::bad_alloc();
    return memory;
  }
  static void operator delete(void* memory) noexcept { std::free(memory); }

  concrete() : context(), model(configure(), "compute") {}
  VerilatedContext* configure() {
    context.threads(1);
    context.randReset(0);
    return &context;
  }
  ~concrete() override { model.final(); }

  template <class M> static void result_data(M& m, response& r) {
    std::copy_n(&m.response_data[0], 22, r.data.begin());
  }
  static void result_data(VrtcInstance& m, response& r) {
    std::copy_n(&m.response_data[0], 9, r.data.begin());
  }
  template <class M> static void inverse(M&, inverse_words&) {}
  static void inverse(VrtcInstance& m, inverse_words& result) {
    std::copy_n(&m.response_inverse_direction[0], 3, result.begin());
  }

  edge_result step(const request* offer, bool ready, bool reset) override {
    static const request bubble{};
    const request& r = offer ? *offer : bubble;
    model.clk = 0;
    model.reset = reset;
    model.request_valid = offer != nullptr;
    model.response_ready = ready;
    model.prepare_only = r.prepare_only;
    model.request_tag = r.tag;
    model.request_context_tag = r.ray_tag;
    std::copy(r.data.begin(), r.data.end(), &model.request_data[0]);
    std::copy(r.ray.begin(), r.ray.end(), &model.request_context[0]);
    model.eval();
    edge_result out;
    if (!reset) {
      out.request_ready = model.request_ready;
      out.response_valid = model.response_valid;
      out.accepted = offer && out.request_ready;
      out.consumed = ready && out.response_valid;
      if (out.response_valid) {
        result_data(model, out.result);
        out.result.tag = model.response_tag;
        out.result.ray_tag = model.response_context_tag;
        out.result.status = model.status;
        out.result.hit = model.hit;
        inverse(model, out.result.inverse);
      }
    }
    model.clk = 1;
    model.eval();
    context.timeInc(1);
    model.clk = 0;
    model.eval();
    return out;
  }
};

// Transition backend: C++ produces all functional results; the unmodified
// RTL model still owns readiness, contention, completion and response holding.
// The two entries below are M-side projections of the existing two frames,
// not a new hardware queue. Internal routing tokens allow duplicate user tags.
struct engine::implementation::simplified final : engine::implementation {
  std::unique_ptr<implementation> timing;
  kind unit;
  std::array<response,2> results{};
  std::array<bool,2> valid{{false,false}};
  simplified(kind k,std::unique_ptr<implementation> t):timing(std::move(t)),unit(k){}
  edge_result step(const request* offer,bool ready,bool reset) override {
    if(reset){valid.fill(false);return timing->step(nullptr,ready,true);}
    int free=-1;
    for(int i=0;i<2;++i)if(!valid[i]){free=i;break;}
    request routed{};
    if(offer && free>=0){routed=*offer;routed.tag=uint16_t(free);}
    auto edge=timing->step(offer && free>=0?&routed:nullptr,ready,false);
    if(free<0 && edge.request_ready)
      throw std::logic_error("simplified/timing frame capacity mismatch");
    if(edge.response_valid){
      const unsigned slot=edge.result.tag;
      if(slot>=2 || !valid[slot])throw std::logic_error("unmatched simplified response");
      edge.result=results[slot];
      if(edge.consumed)valid[slot]=false;
    }
    if(edge.accepted){
      if(!offer || free<0 || valid[free])throw std::logic_error("invalid simplified admission");
      results[free]=evaluate_simplified(unit,*offer);valid[free]=true;
    }
    return edge;
  }
};

struct engine::implementation::pipelined final : engine::implementation {
  simplified_pipeline pipeline;
  explicit pipelined(kind unit):pipeline(unit,pipeline_latency(unit==kind::triangle)){}
  edge_result step(const request* offer,bool ready,bool reset) override {
    if(reset){pipeline.reset();return edge_result{};}
    return pipeline.step(offer,ready);
  }
};

engine::engine(kind unit) {
  if(!numeric_backend_valid())throw std::invalid_argument("invalid VULKAN_SIM_RTCORE_NUMERIC_BACKEND");
  if(!compute_timing_configuration_valid())
    throw std::invalid_argument("invalid RT compute timing selection or missing pipeline latency (1..4095)");
  if(full_pipeline_enabled() && (unit==kind::aabb || unit==kind::triangle)){
    // No Verilated context/model is constructed on this path.
    impl_.reset(new implementation::pipelined(unit));reset();return;
  }
  switch (unit) {
    case kind::instance:
      impl_.reset(new implementation::concrete<VrtcInstance>()); break;
    case kind::aabb:
      impl_.reset(new implementation::concrete<VrtcAabb>()); break;
    case kind::triangle:
      impl_.reset(new implementation::concrete<VrtcTriangle>()); break;
    default: throw std::invalid_argument("invalid Custom compute kind");
  }
  if(simplified_numeric_enabled())
    impl_.reset(new implementation::simplified(unit,std::move(impl_)));
  reset();
}
engine::~engine() = default;
edge_result engine::step(const request* offer, bool ready) {
  return impl_->step(offer, ready, false);
}
void engine::reset() { impl_->step(nullptr, false, true); }

}  // namespace custom_compute
}  // namespace rtcore
