#include "rtcore_backend_v1_pmu.h"
#include "rtcore_backend_v1_pmu_probe.h"
#include "rtcore_backend_v1_failure_observation.h"
#include "rtcore_backend_v1_release_observation.h"
#include <cassert>
#include <cstdio>
#include <memory>
#include <random>
namespace p=rtcore::backend_v1::pmu_v2;
using namespace p;

static uint64_t release_leaves(const input_gate_snapshot::holder &h) {
  uint64_t bits=0;for(unsigned i=0;i<h.reason_count;++i) bits|=uint64_t{1}<<h.reasons[i];return bits;
}
static void release_providers() {
  private_release_view v;
  assert(private_release(v,10).missing==HookMissing);
  v.position_blocked=true;v.live=true;v.visible=true;
  assert(private_release(v,10).missing==HookMissing);
  v.accepted_write=true;v.write_due=11;
  auto h=private_release(v,10);assert(!h.missing&&release_leaves(h)==(uint64_t{1}<<PrivateWriteService));
  assert(private_release(v,11).missing==HookMissing); // Due != actual completion.
  v.port_blocked=true;h=private_release(v,10);
  assert(!h.missing&&h.reason_count==2&&h.reason_keys[0]&&h.reason_keys[1]&&h.reason_keys[0]!=h.reason_keys[1]);
  v.visible=false;h=private_release(v,10);
  assert(!h.missing&&release_leaves(h)==((uint64_t{1}<<ControlService)|(uint64_t{1}<<ResultCapturePort)));
  v.position_blocked=false;assert(release_leaves(private_release(v,10))==(uint64_t{1}<<ResultCapturePort));
  using n=rtcore::backend_v1::node_schedule;
  n schedule;assert(schedule.reserve(0)==0);
  assert(node_execution_release(schedule,0,0).missing==HookMissing);
  assert(schedule.accept_raw(0,1)==rtcore::backend_v1::protocol_status::ok);
  assert(schedule.final_inputs(0,1)==rtcore::backend_v1::protocol_status::ok);
  std::mt19937 random(71);unsigned mixed=0,ii=0;
  for(unsigned cycle=2;cycle<1000;++cycle) {
    n::events event;assert(schedule.tick(cycle,&event)==rtcore::backend_v1::protocol_status::ok);
    // Copy every native byte: observations never tick, select or claim credit.
    std::array<unsigned char,sizeof(n)> frozen{};
    std::memcpy(frozen.data(),&schedule,sizeof(n));
    for(unsigned id=0;id<3;++id) if(schedule.live(id)) {
      h=node_execution_release(schedule,id,cycle);const auto &p=schedule.at(id);
      if(p.state==n::numeric) {
        if(cycle<p.numeric_done) assert(release_leaves(h)&(uint64_t{1}<<NumericService));
        if(!p.prep_done || p.final_started) assert(release_leaves(h)&(uint64_t{1}<<LocalPostService));
        mixed+=h.reason_count>1;
      }
      ii+=bool(release_leaves(h)&(uint64_t{1}<<NumericII));
    }
    assert(std::memcmp(frozen.data(),&schedule,sizeof(n))==0);
    for(unsigned id=0;id<3;++id) if(schedule.result_ready(id,cycle))
      assert(schedule.capture_complete(id,cycle)==rtcore::backend_v1::protocol_status::ok);
    if(random()%3==0) {
      const int id=schedule.reserve(cycle);
      if(id>=0) {
        assert(schedule.accept_raw(id,cycle)==rtcore::backend_v1::protocol_status::ok);
        assert(schedule.final_inputs(id,cycle)==rtcore::backend_v1::protocol_status::ok);
      }
    }
  }
  assert(mixed&&ii);
}

// Reconstruct the full native observation from per-field logs at both edges.
// Compression changes logging only; every original observer sample remains.
static void lossless_stock_deltas() {
  resource_observer resources;service_observer<12> services;
  resource_snapshot native;service_snapshot<12> counts;
  std::array<resource_fact,ObservedResourceCount> decoded{};
  service_snapshot<12> service_decoded;
  std::mt19937 random(191);unsigned omitted=0,emitted=0;
  for(unsigned cycle=0;cycle<1000;++cycle) {
    for(unsigned point=0;point<2;++point) {
      const unsigned changed=random()%ObservedResourceCount;
      auto &f=native.facts[changed];
      f.covered=true;f.capacity=16;
      if(f.live && random()%2) {--f.live;++f.released;}
      else if(f.live<16) {++f.live;++f.acquired;}
      const unsigned service=random()%12;
      counts.covered[service]=true;++counts.counts[service];
      const auto prior=resources.last;const auto prior_service=services.last;
      const bool initial=!cycle&&!point;
      if(resources.observe(native,point)) for(unsigned i=0;i<ObservedResourceCount;++i) {
        if(initial || !(native.facts[i]==prior[i])) {decoded[i]=native.facts[i];++emitted;}
        else ++omitted;
      }
      if(services.observe(counts,point)) for(unsigned i=0;i<12;++i)
        if(initial || prior_service.covered[i]!=counts.covered[i] || prior_service.counts[i]!=counts.counts[i] || prior_service.invalid!=counts.invalid) {
          service_decoded.covered[i]=counts.covered[i];service_decoded.counts[i]=counts.counts[i];service_decoded.invalid=counts.invalid;
        }
      assert(decoded==native.facts && service_decoded==counts);
    }
    resources.sample(cycle%3!=0);services.sample(cycle%3!=0);
  }
  assert(!resources.invalid && !services.invalid && omitted>emitted*10);
}

static void causal_graphs() {
  auto g=std::make_unique<graph>();g->begin_cycle(9);
  auto compute=g->endpoint(1,NumericService,Service);
  auto private_write=g->endpoint(2,PrivateWriteService,Service);
  auto memory=g->endpoint(3,MemoryReturnService,Service);
  auto all=g->holder(4,And);assert(g->depends(all,compute)&&g->depends(all,private_write));
  auto any=g->holder(5,Or);assert(g->depends(any,all)&&g->depends(any,memory));
  // DAG sharing is not a cycle; duplicate edge is not a second holder.
  auto top=g->holder(6,And);assert(g->depends(top,any)&&g->depends(top,all));
  const auto edges=g->edges();assert(g->depends(top,all)&&g->edges()==edges);
  auto orphan=g->holder(7,Or);
  auto unknown=g->unobserved(8,UnknownProvider);
  auto c1=g->holder(9,And),c2=g->holder(10,Or);
  assert(g->depends(c1,c2)&&g->depends(c2,c1));assert(g->trace(c1).missing&DependencyCycle);
  auto a=g->trace(all);assert(a.complete()&&a.relationship==And&&a.families==3);
  auto mixed=g->trace(any);assert(mixed.complete()&&mixed.relationship==Mixed&&mixed.families==7);
  assert(g->trace(top).complete()&&g->trace(top).relationship==Mixed);
  assert(g->trace(orphan).missing==HookMissing);
  assert(g->trace(unknown).missing==UnknownProvider);
  assert(!g->depends(orphan,unknown)); // Frozen means no late cause fabrication.
  assert(g->endpoint(11,NumericII,Port)==graph::none);
  assert(!g->begin_cycle(9)&&g->nodes()==10); // No per-target budget reset.
  assert(g->diagnostic_target(0)==4&&g->diagnostic_target(1)==0);
  // Cycle reset must not retain old key/memo/partial dependencies.
  g->begin_cycle(10);assert(!g->nodes()&&!g->edges());
  auto fresh=g->endpoint(1,MemoryOpaque,Opaque);auto d=g->trace(fresh);
  assert(d.complete()&&d.families==4&&d.terminals==(1<<Opaque));
}

static void budget_and_depth() {
  auto nodes=std::make_unique<graph>(1,4,32);nodes->begin_cycle(1);
  nodes->endpoint(1,NumericService,Service);auto absent=nodes->endpoint(2,PrivateReadService,Service);
  assert(absent==graph::none&&nodes->trace(absent).missing==Budget);
  auto edges=std::make_unique<graph>(4,1,32);edges->begin_cycle(1);
  auto root=edges->holder(1,And),a=edges->endpoint(2,NumericService,Service),b=edges->endpoint(3,PrivateWriteService,Service);
  assert(edges->depends(root,a)&&!edges->depends(root,b));assert(edges->trace(root).missing==Budget);
  auto depth=std::make_unique<graph>(100,100,2);depth->begin_cycle(1);
  auto r=depth->holder(1,And),mid=depth->holder(2,And),low=depth->holder(3,And),tip=depth->endpoint(4,NumericService,Service);
  assert(depth->depends(r,mid)&&depth->depends(mid,low)&&depth->depends(low,tip));
  assert(depth->trace(r).missing==(Depth|Budget));
  // A deep incomplete trace cannot poison the later shallow query, and an
  // earlier shallow memo cannot bypass depth limits for a longer root.
  assert(depth->trace(mid).complete());assert(depth->trace(r).missing==(Depth|Budget));
  auto layered=std::make_unique<graph>();layered->begin_cycle(1);
  graph::id level[35][2];
  for(unsigned i=0;i<35;++i) for(unsigned side=0;side<2;++side)
    level[i][side]=i==34 ? layered->endpoint(i*2+side,NumericService,Service) : layered->holder(i*2+side,And);
  for(unsigned i=0;i<34;++i) for(unsigned side=0;side<2;++side)
    for(unsigned next=0;next<2;++next) assert(layered->depends(level[i][side],level[i+1][next]));
  assert(layered->trace(level[0][0]).missing==(Depth|Budget));
  assert(layered->diagnostic_visits()<200); // Avoid exponential incomplete-DAG rewalk.
  assert(layered->trace(level[4][0]).complete());
  auto missing_dag=std::make_unique<graph>();missing_dag->begin_cycle(1);
  auto unknown=missing_dag->unobserved(1,UnknownProvider);
  auto a1=missing_dag->holder(2,And),a2=missing_dag->holder(3,And),both=missing_dag->holder(4,Or);
  assert(missing_dag->depends(a1,unknown)&&missing_dag->depends(a2,unknown));
  assert(missing_dag->depends(both,a1)&&missing_dag->depends(both,a2));
  assert(missing_dag->trace(both).missing==UnknownProvider);
  const auto visits=missing_dag->diagnostic_visits();
  assert(missing_dag->trace(both).missing==UnknownProvider&&missing_dag->diagnostic_visits()==visits+1);
}

static void windows_and_ledger() {
  auto g=std::make_unique<graph>();g->begin_cycle(1);
  auto root=g->holder(1,And);assert(g->depends(root,g->endpoint(2,NumericService,Service)));
  assert(g->depends(root,g->endpoint(3,PrivateWriteService,Service)));
  auto c=std::make_unique<counters>();
  cycle_facts f;f.rt_work=true;
  f.slots[0][0].accepted=true;
  f.slots[1][0].acceptance=AcceptBlocked;f.slots[1][0].winner=true;
  f.slots[1][0].gate_proof=ActualWinnerGate;f.slots[1][0].cause=g->trace(root);
  f.slots[2][0].acceptance=AcceptPossible;f.slots[2][0].no_supply=true;
  // Without a winner/universal proof, blocked is not a backend proof.
  f.slots[3][0].acceptance=AcceptBlocked;f.slots[3][0].gate_proof=ActualWinnerGate;
  f.slots[4][0].accepted=true;f.slots[4][0].trustworthy=false;
  assert(c->sample(100,f)&&c->conserved());
  for (unsigned w=0;w<2;++w) {
    assert(c->windows[w][0].classes[Filled]==1);
    const auto &t=c->windows[w][1];assert(t.classes[BackendBlocked]==1&&t.joint[3][And]==1&&t.leaf_pairs[0][And]==1);
    assert(c->windows[w][2].classes[SupplyUnfilled]==1);
    assert(c->windows[w][3].classes[Unresolved]==1);
    assert(c->windows[w][4].classes[Fault]==1&&c->windows[w][4].raw_accepted==1);
  }
  // Shader-only interval contributes to full window, not the RT work window.
  cycle_facts empty;for(auto &target:empty.slots) {target[0].acceptance=AcceptPossible;target[0].no_supply=true;}
  assert(c->sample(101,empty)&&c->conserved());assert(c->full_cycles==2&&c->work_cycles==1);
  f.slots[1][0].no_supply=true;f.slots[1][0].cause.missing=HookMissing|UnknownProvider;
  assert(c->sample(102,f)&&c->conserved());
  auto &t=c->windows[Full][1];assert(t.backend_known==1&&t.backend_unknown==1&&t.backend_no_supply==1);
  assert(t.unknown_masks[HookMissing|UnknownProvider]==1&&t.joint[3][And]==1);
  assert(!c->sample(104,empty)&&c->protocol_error&&!c->conserved());
  auto wide=std::make_unique<counters>();empty.width[0]=2;
  empty.slots[0][1]=empty.slots[0][0];assert(wide->sample(0,empty));assert(wide->windows[Full][0].total==2&&wide->conserved());
  empty.width[0]=1;assert(!wide->sample(1,empty)&&wide->protocol_error&&wide->full_cycles==1);
  auto overflow=std::make_unique<counters>();
  overflow->windows[RTWork][1].joint[3][And]=std::numeric_limits<uint64_t>::max();
  f.slots[1][0].cause.missing=0;
  assert(!overflow->sample(0,f)&&overflow->overflow);
  assert(overflow->windows[Full][0].total==0&&overflow->full_cycles==0); // Entire frame atomic.
}

static void randomized_population() {
  // Independent two-level population oracle: sets of leaf families, with an
  // explicit outer OR (compatible holders), inner AND (each holder's consumers).
  // Changing which consumers are required changes only the frozen graph.
  std::mt19937 rng(0x71304);auto g=std::make_unique<graph>();
  auto count=std::make_unique<counters>();
  unsigned totals[128][4]={};
  for (unsigned cycle=0;cycle<1000;++cycle) {
    g->begin_cycle(cycle);auto population=g->holder(1,Or);unsigned expected=0;
    unsigned holders=1+rng()%3;bool any_and=false;uint64_t next=2;
    for (unsigned h=0;h<holders;++h) {
      auto holder=g->holder(next++,And);assert(g->depends(population,holder));
      unsigned consumers=1+rng()%3;any_and|=consumers>1;
      for (unsigned consumer=0;consumer<consumers;++consumer) {
        unsigned chosen=rng()%3;expected|=1u<<chosen;
        leaf actual=chosen==0 ? NumericService : chosen==1 ? PrivateWriteService : MemoryReturnService;
        assert(g->depends(holder,g->endpoint(next++,actual,Service)));
      }
    }
    relation rel=holders==1 ? (any_and ? And : Single) : (any_and ? Mixed : Or);
    auto d=g->trace(population);assert(d.complete()&&d.families==expected&&d.relationship==rel);
    ++totals[expected][rel];cycle_facts facts;facts.rt_work=cycle%3!=0;
    for (auto &target:facts.slots) {target[0].acceptance=AcceptBlocked;target[0].gate_proof=UniversalNecessary;target[0].cause=d;}
    assert(count->sample(cycle,facts)&&count->conserved());
  }
  for (unsigned target=0;target<5;++target) for(unsigned mask=0;mask<128;++mask)
    for(unsigned rel=0;rel<4;++rel) assert(count->windows[Full][target].joint[mask][rel]==totals[mask][rel]);
  assert(count->full_cycles==1000&&count->work_cycles==666);
}

static void resource_stocks() {
  resource_observer observations;
  resource_snapshot state;
  auto &node=state.facts[NodeSharedWork];node.covered=true;node.capacity=3;
  node.acquired=3;node.live=3;
  auto &compute=state.facts[InstanceComputePayload];compute.covered=true;compute.capacity=1;compute.prebooked=1;
  assert(observations.observe(state,false));
  node.released=1;node.live=2;
  compute.prebooked=0;compute.live=1;compute.acquired=1;
  assert(observations.observe(state,true));observations.sample(true);
  assert(!observations.invalid);
  assert(observations.windows[0][0][NodeSharedWork].area==3 && observations.windows[1][1][NodeSharedWork].area==2);
  assert(observations.windows[1][0][InstanceComputePayload].prebooked_area==1 && observations.windows[1][1][InstanceComputePayload].area==1);
  assert(observations.windows[0][0][ReadRecords].uncovered_samples==1);
  observations.observe(state,false);node.live=0;node.released=3;compute.live=0;compute.released=1;
  observations.observe(state,true);observations.sample(false);
  assert(!observations.invalid && observations.windows[0][0][NodeSharedWork].covered_samples==2 && observations.windows[1][0][NodeSharedWork].covered_samples==1);
  resource_observer wrong;node.live=1;wrong.observe(state,false);assert(wrong.invalid);
  resource_observer missing;missing.observe(resource_snapshot{},false);missing.sample(true);assert(missing.invalid);
  resource_observer reset;node.live=0;reset.observe(state,false);reset.observe(resource_snapshot{},true);assert(reset.invalid);
  resource_observer overbook;node.live=0;compute.prebooked=1;compute.live=1;compute.released=0;
  overbook.observe(state,false);assert(overbook.invalid);
  auto probe=std::make_unique<reservation_probe>();
  node.live=0;compute.live=0;compute.released=1;compute.prebooked=0;
  probe->clock(0);probe->observe_resources(0,state,false);probe->accept(0,1);probe->observe_resources(0,state,true);probe->finish();
  assert(!probe->invalid && probe->resources.windows[1][0][NodeSharedWork].covered_samples==1);
  puts("resource observer PASS: actual stock/lease balance, prebooking separate, dual window/points, missing/disappearing/overbooked diagnostics, transient C02 work");
}

static void actual_l1_service_windows() {
  l1_service_observer observer; l1_service_snapshot state;
  observer.observe(state,false);state.covered[L1Trials]=state.covered[L1Accept]=true;
  state.counts[L1Trials]=2;state.counts[L1Accept]=1;
  assert(observer.observe(state,true));observer.sample(true);
  observer.observe(state,false);state.counts[L1Trials]=4;state.counts[L1Accept]=3;
  observer.observe(state,true);observer.sample(false);
  assert(!observer.invalid && observer.windows[0][L1Trials].events==4);
  assert(observer.windows[1][L1Trials].events==2 && observer.windows[1][L1Accept].events==1);
  assert(observer.windows[0][L1Accept].covered_cycles==2 && observer.windows[0][RTFIFO].uncovered_cycles==2);
  auto lost=observer;state.covered[L1Trials]=false;state.counts[L1Trials]=0;
  lost.observe(state,false);assert(lost.invalid);
  l1_service_observer rollback;state=l1_service_snapshot{};state.covered[L1Trials]=true;state.counts[L1Trials]=9;
  rollback.observe(state,false);state.counts[L1Trials]=8;rollback.observe(state,true);assert(rollback.invalid);
  l1_service_observer missing;missing.observe(l1_service_snapshot{},false);missing.sample(true);assert(missing.invalid);
  l1_service_observer fictional;state=l1_service_snapshot{};state.counts[RTFIFO]=1;
  fictional.observe(state,false);assert(fictional.invalid);
}
static void frozen_failure_inventory() {
  resource_snapshot stocks;
  failure_inventory cold(stocks);assert(cold.valid && !cold.covered);
  std::mt19937 rng(3481);
  for(unsigned cycle=0;cycle<1000;++cycle) {
    for(auto &r:stocks.facts) {
      r.covered=true;r.capacity=256;r.live=rng()%129;r.prebooked=rng()%128;
      r.released=rng()%5000;r.acquired=r.released+r.live;
    }
    const auto original=stocks;
    failure_inventory frozen(stocks);
    assert(frozen.valid && frozen.covered==ObservedResourceCount && stocks==original && frozen.resources==stocks);
    stocks.facts[ReadRecords].released=stocks.facts[ReadRecords].acquired+1;
    assert(!failure_inventory(stocks).valid);
    assert(frozen.valid && frozen.resources==original);
    stocks=original;stocks.facts[PrivateWriteDelta].prebooked=256;
    stocks.facts[PrivateWriteDelta].live=1;assert(!failure_inventory(stocks).valid);
  }
}
static void actual_backend_service_windows() {
  static_assert(BackendServiceCount==66,"event catalogue changed");
  std::mt19937 rng(8113);backend_service_snapshot snapshot;
  backend_service_observer observer;
  std::array<std::array<uint64_t,BackendServiceCount>,2> events{},coverage{};
  for(unsigned cycle=0;cycle<1000;++cycle) {
    const bool work=cycle%4!=0;
    for(unsigned point=0;point<2;++point) {
      for(unsigned service=0;service<BackendServiceCount;++service) {
        if(cycle==service) snapshot.covered[service]=true;
        if(snapshot.covered[service]) {
          const unsigned n=rng()%5;snapshot.counts[service]+=n;
          events[0][service]+=n;if(work) events[1][service]+=n;
        }
      }
      observer.observe(snapshot,point!=0);
    }
    for(unsigned service=0;service<BackendServiceCount;++service) {
      coverage[0][service]+=snapshot.covered[service];
      coverage[1][service]+=work && snapshot.covered[service];
    }
    observer.sample(work);assert(!observer.invalid);
  }
  for(unsigned window=0;window<2;++window) for(unsigned service=0;service<BackendServiceCount;++service) {
    const auto &r=observer.windows[window][service];
    assert(r.events==events[window][service] && r.covered_cycles==coverage[window][service]);
    assert(r.covered_cycles+r.uncovered_cycles==(window ? 750 : 1000));
  }
  backend_service_snapshot saturated;
  saturated.counts[SharedReadGrant]=UINT64_MAX;
  record_backend_service(saturated,SharedReadGrant);
  assert(saturated.invalid && saturated.covered[SharedReadGrant] && saturated.counts[SharedReadGrant]==UINT64_MAX);
  record_backend_service(saturated,RCControlInstall);
  assert(saturated.counts[RCControlInstall]==1); // Other observations continue.
  // Duplicate clock points, disappearing models and saturation diagnose only.
  backend_service_observer duplicate;duplicate.observe(snapshot,false);duplicate.observe(snapshot,false);
  assert(duplicate.invalid);
  backend_service_observer disappear;disappear.observe(snapshot,false);
  snapshot.covered.fill(false);disappear.observe(snapshot,true);assert(disappear.invalid);
  auto probe=std::make_unique<reservation_probe>();backend_service_snapshot actual;
  actual.covered[RCComplete]=true;probe->clock(0);probe->observe_backend_services(0,actual,false);
  actual.counts[RCComplete]=1;probe->observe_backend_services(0,actual,true);
  probe->accept(0,1);probe->clock(1);probe->observe_backend_services(1,actual,false);probe->observe_backend_services(1,actual,true);
  probe->finish();assert(!probe->invalid && probe->backend_services.windows[RTWork][RCComplete].events==1);
  assert(probe->counts.work_cycles==1 && probe->counts.windows[Full][rtcore::backend_v1::Node].total==2);
}
int main() {
  release_providers();
  lossless_stock_deltas();
  frozen_failure_inventory();
  actual_backend_service_windows();actual_l1_service_windows();
  resource_stocks();
  for(unsigned l=0;l<LeafCount;++l) assert(leaf_name(static_cast<leaf>(l))[0]!='I' || l==InitializationService);
  causal_graphs();budget_and_depth();windows_and_ledger();randomized_population();
  auto probe=std::make_unique<reservation_probe>();
  probe->accept(5,1);probe->clock(5);probe->accept(5,5);probe->clock(6);
  probe->reject(6,4,0x21);probe->accept(6,3);probe->finish();
  assert(!probe->invalid&&probe->counts.conserved()&&probe->clocks==2);
  assert(probe->counts.windows[Full][rtcore::backend_v1::Node].classes[Filled]==1);
  assert(probe->counts.windows[Full][rtcore::backend_v1::Procedural].classes[Filled]==1);
  assert(probe->counts.windows[Full][rtcore::backend_v1::Instance].classes[Filled]==1);
  assert(probe->counts.windows[Full][rtcore::backend_v1::FrontierControl].classes[Unresolved]==2);
  assert(probe->counts.work_cycles==2&&probe->raw_gate_bits[rtcore::backend_v1::FrontierControl]==0x21);
  auto work=std::make_unique<reservation_probe>();
  work_inventory live;live.phases[5]=10;live.nonterminal_entries=10;live.request_bindings=10;live.binding_acquires=10; // Retained shader pause is NOT owned work.
  work->clock(0);assert(work->inventory(0,live,false));assert(!work->inventory(0,live,true));
  work->clock(1);live.live[PendingRC]=1;work->inventory(1,live,false);
  live.live[PendingRC]=0;work->inventory(1,live,true); // Last ACK clears in this cycle.
  work->clock(2);work->inventory(2,live,false);live.live[ReadTags]=2;work->inventory(2,live,true);
  work->finish();assert(work->work_qualified()&&!work->invalid&&work->counts.work_cycles==2);
  assert(work->work_peaks[ReadTags]==2&&work->work_start_area[PendingRC]==1&&work->work_end_area[PendingRC]==0);
  assert(work->counts.windows[RTWork][rtcore::backend_v1::Node].total==2&&work->counts.conserved());
  auto shared_resume=std::make_unique<reservation_probe>();
  work_inventory paused;paused.phases[5]=1;paused.nonterminal_entries=1;
  paused.request_bindings=paused.binding_acquires=1;
  shared_resume->clock(0);shared_resume->inventory(0,paused,false);shared_resume->inventory(0,paused,true);
  paused.live[SharedComplexPositions]=1;shared_resume->clock(1);shared_resume->inventory(1,paused,false);
  paused.live[SharedComplexPositions]=0;shared_resume->inventory(1,paused,true);
  paused.live[BoundaryPending]=1;shared_resume->clock(2);shared_resume->inventory(2,paused,false);
  paused.live[BoundaryPending]=0;shared_resume->inventory(2,paused,true);
  shared_resume->clock(3);shared_resume->inventory(3,paused,false);shared_resume->inventory(3,paused,true);
  shared_resume->finish();assert(!shared_resume->invalid && shared_resume->counts.work_cycles==2);
  assert(shared_resume->work_start_area[SharedComplexPositions]==1 && shared_resume->work_start_area[BoundaryPending]==1);
  auto tail=std::make_unique<reservation_probe>();
  work_inventory terminal;terminal.phases[6]=10;
  terminal.nonterminal_entries=terminal.nonterminal_exits=10;terminal.request_bindings=10;terminal.binding_acquires=10;
  terminal.live[PendingRC]=1;tail->clock(0);
  tail->inventory(0,terminal,false);terminal.live[PendingRC]=0;
  tail->inventory(0,terminal,true);tail->finish();
  assert(!tail->invalid && tail->counts.work_cycles==1); // Terminal membership exit is NOT ACK/binding release.
  auto badflow=std::make_unique<reservation_probe>();
  badflow->clock(0);terminal.nonterminal_exits=11;badflow->inventory(0,terminal,false);
  assert(badflow->invalid);
  auto external=std::make_unique<reservation_probe>();
  supply_gate_snapshot external_view;external_view.covered=true;
  external_view.capacity=4;external_view.available=4;external_view.width=1;external_view.external_ready=1;
  external->clock(0);external->supply(0,4,external_view);
  assert(!external->supply_possible(4));
  external->clock(1);external_view.external_ready=0;external->supply(1,4,external_view);external->finish();
  assert(!external->invalid && external->counts.windows[Full][rtcore::backend_v1::FrontierControl].classes[Unresolved]==1 && external->counts.windows[Full][rtcore::backend_v1::FrontierControl].classes[SupplyUnfilled]==1);
  auto causal=std::make_unique<reservation_probe>();
  input_gate_snapshot snapshot;snapshot.pool_blocked=true;snapshot.port_blocked=true;snapshot.holder_count=2;
  snapshot.holders[0].reasons={{ComplexService,PrivateReadService,NumericService}};snapshot.holders[0].reason_count=2;
  snapshot.holders[1].reasons[0]=MemoryOpaque;snapshot.holders[1].reason_count=1;
  causal->clock(0);assert(causal->input_gate(0,4,snapshot));assert(!causal->input_gate(0,4,snapshot));
  causal->clock(1);snapshot.holders[0].missing=HookMissing;snapshot.no_supply=true;
  assert(causal->input_gate(1,4,snapshot));
  causal->clock(2);assert(causal->input_gate(2,4,snapshot));causal->accept(2,4); // Filled overrides extra gate attempts.
  causal->finish();const auto &causes=causal->counts.windows[Full][rtcore::backend_v1::FrontierControl];
  assert(!causal->invalid&&causal->counts.conserved()&&causal->raw_gate_observations[rtcore::backend_v1::FrontierControl]==4);
  assert(causes.classes[BackendBlocked]==2&&causes.classes[Filled]==1&&causes.backend_known==1&&causes.backend_unknown==1);
  assert(causes.joint[15][Mixed]==1&&causes.unknown_masks[HookMissing]==1&&causes.backend_no_supply==1);
  auto nested=std::make_unique<reservation_probe>();
  input_gate_snapshot nested_snapshot;nested_snapshot.pool_blocked=true;nested_snapshot.holder_count=2;nested_snapshot.output_count=2;
  for(auto &holder:nested_snapshot.holders) holder.output_wait=true;
  nested_snapshot.holders[0].reasons[0]=ExecPort;nested_snapshot.holders[0].reason_count=1;
  nested_snapshot.outputs[0].reasons[0]=PrivateWriteService;nested_snapshot.outputs[0].reason_count=1;
  nested_snapshot.outputs[1].reasons[0]=ResultCapturePort;nested_snapshot.outputs[1].reasons[1]=MemoryOpaque;nested_snapshot.outputs[1].reason_count=2;
  nested->clock(0);assert(nested->input_gate(0,4,nested_snapshot));
  // The same physical output pool is referenced by both ready inputs. It is
  // one frozen shared DAG, not two invented output pools or duplicate holders.
  nested->clock(1);nested_snapshot.outputs[0].missing=HookMissing;assert(nested->input_gate(1,4,nested_snapshot));
  nested->finish();const auto &nested_counts=nested->counts.windows[Full][rtcore::backend_v1::FrontierControl];
  assert(!nested->invalid && nested->counts.conserved());
  assert(nested_counts.backend_known==1 && nested_counts.backend_unknown==1 && nested_counts.joint[15][Mixed]==1);
  assert(nested_counts.leaf_occurrences[PrivateWriteService]==1 && nested_counts.leaf_occurrences[ResultCapturePort]==1);
  // One actual compute opportunity may be held by II after its data carrier
  // is free. Multiple ready inputs reference the same frozen port duty.
  auto interval=std::make_unique<reservation_probe>();
  input_gate_snapshot interval_gate;interval_gate.pool_blocked=true;
  interval_gate.holder_count=2;interval_gate.output_count=1;
  for(unsigned h=0;h<2;++h) interval_gate.holders[h].output_wait=true;
  interval_gate.outputs[0].reason_count=1;
  interval_gate.outputs[0].reasons[0]=NumericII;
  interval->clock(0);assert(interval->input_gate(0,2,interval_gate));
  interval_gate.outputs[0].reason_count=2;
  interval_gate.outputs[0].reasons[1]=ControlService;
  interval->clock(1);assert(interval->input_gate(1,2,interval_gate));
  interval->clock(2);assert(interval->input_gate(2,2,interval_gate));
  interval->accept(2,2);interval->finish();
  const auto &interval_counts=interval->counts.windows[Full][rtcore::backend_v1::Triangle];
  assert(!interval->invalid && interval->counts.conserved());
  assert(interval_counts.classes[BackendBlocked]==2 && interval_counts.classes[Filled]==1);
  assert(interval_counts.backend_known==2 && interval_counts.leaf_occurrences[NumericII]==2);
  assert(interval_counts.leaf_occurrences[ControlService]==1);
  // All actual read records may belong to one input. The local observation
  // carrier must not invent diagnostic exhaustion at the fourth response.
  // The unknown-provider key is distinct from every service endpoint key.
  auto many=std::make_unique<reservation_probe>();
  input_gate_snapshot many_gate;many_gate.pool_blocked=true;many_gate.holder_count=1;
  auto &many_holder=many_gate.holders[0];many_holder.reason_count=129;
  many_holder.reasons[0]=PrivateReadService;
  for(unsigned reason=1;reason<129;++reason) many_holder.reasons[reason]=MemoryOpaque;
  many->clock(0);assert(many->input_gate(0,1,many_gate));
  many_holder.missing=HookMissing;
  many->clock(1);assert(many->input_gate(1,1,many_gate));many->finish();
  const auto &many_counts=many->counts.windows[Full][rtcore::backend_v1::Node];
  assert(!many->invalid && many->counts.conserved());
  assert(many_counts.backend_known==1 && many_counts.backend_unknown==1);
  assert(many_counts.joint[6][And]==1 && many_counts.unknown_masks[HookMissing]==1);
  assert(many_counts.unknown_masks[Budget]==0);
  // Physical endpoint aliases are shared across different target roots.
  auto aliases=std::make_unique<reservation_probe>();
  input_gate_snapshot alias_gate;alias_gate.pool_blocked=true;alias_gate.holder_count=1;
  alias_gate.holders[0].reason_count=1;alias_gate.holders[0].reasons[0]=ResultCapturePort;
  alias_gate.holders[0].reason_keys[0]=uint64_t{1}<<60;
  aliases->clock(0);assert(aliases->input_gate(0,2,alias_gate));
  assert(aliases->input_gate(0,5,alias_gate));aliases->finish();
  assert(!aliases->invalid && aliases->counts.conserved());
  for(auto target:{rtcore::backend_v1::Triangle,rtcore::backend_v1::Procedural})
    assert(aliases->counts.windows[Full][target].leaf_occurrences[ResultCapturePort]==1);
  auto supply=std::make_unique<reservation_probe>();
  supply_gate_snapshot available;available.covered=true;available.capacity=8;
  available.available=3;available.width=1;
  supply->clock(0);assert(supply->supply(0,2,available));
  assert(supply->supply_possible(2));
  supply->clock(1);available.ready=1;assert(supply->supply(1,2,available));
  assert(!supply->supply_possible(2));
  supply->clock(2);available.ready=0;supply->reject(2,2,1);
  assert(supply->supply(2,2,available) && !supply->supply_possible(2));
  supply->clock(3);available.available=0;assert(supply->supply(3,2,available));
  supply->clock(4);available.available=3;assert(supply->supply(4,2,available));
  supply->accept(4,2);supply->finish();
  const auto &supply_counts=supply->counts.windows[Full][rtcore::backend_v1::Triangle];
  assert(!supply->invalid && supply->counts.conserved());
  assert(supply_counts.classes[SupplyUnfilled]==1 && supply_counts.classes[Unresolved]==3);
  assert(supply_counts.classes[Filled]==1 && supply_counts.classes[BackendBlocked]==0);
  auto malformed=std::make_unique<reservation_probe>();malformed->clock(0);nested_snapshot.output_count=0;
  assert(!malformed->input_gate(0,4,nested_snapshot)&&malformed->invalid);
  auto duplicate=std::make_unique<reservation_probe>();duplicate->clock(0);duplicate->accept(0,1);duplicate->accept(0,1);duplicate->finish();
  assert(duplicate->invalid&&duplicate->raw_accepted[0]==2&&duplicate->counts.windows[Full][0].total==1);
  auto unclocked=std::make_unique<reservation_probe>();unclocked->accept(5,1);unclocked->clock(6);unclocked->finish();
  assert(unclocked->invalid&&unclocked->unclocked_frames==1&&unclocked->raw_accepted[0]==1);
  auto gap=std::make_unique<reservation_probe>();gap->clock(1);gap->clock(3);gap->finish();
  assert(gap->invalid&&gap->counts.protocol_error); // No fabricated idle clocks.
  rtcore::backend_v1::config configuration;const char *error=nullptr;
  auto get=[](const char *name)->const char * {
    if (!std::strcmp(name,"VULKAN_SIM_RTCORE_TEST_PMU_V2_FACTS") ||
        !std::strcmp(name,"VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION") ||
        !std::strcmp(name,"VULKAN_SIM_RTCORE_BACKEND_V1_FIVE_TARGET_SCHEDULER") ||
        !std::strcmp(name,"VULKAN_SIM_RTCORE_BACKEND_V1_LEAF_COMPUTE")) return "1";
    return nullptr;
  };
  assert(rtcore::backend_v1::read_config(get,&configuration,&error)&&configuration.test_pmu_facts);
  configuration.enabled=true;assert(!rtcore::backend_v1::integration_error(configuration));
  configuration.enabled=false;configuration.pmu_enabled=true;assert(!rtcore::backend_v1::integration_error(configuration));
  std::puts("PMU_V2_CORE_PASS random_cycles=1000 targets=5 windows=2 joint_bytes=40960 leaf_pair_bytes=960 complete_PMU=not_accepted");
}
