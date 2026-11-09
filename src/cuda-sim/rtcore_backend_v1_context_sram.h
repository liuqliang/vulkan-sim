#ifndef RTCORE_BACKEND_V1_CONTEXT_SRAM_H
#define RTCORE_BACKEND_V1_CONTEXT_SRAM_H
#include <array>
#include <cassert>
#include <cstdint>
#include "rtcore_v05_private139_atomic_sram.h"

namespace rtcore { namespace backend_v1 {
// H: 256x59 SRAM sectors, one startup transfer, one address landing position
// per configured Instance/Complex input (defaults 8/4). The 32-per-source C++
// envelope is M capacity, not 64 physical entries in every configuration.
// M/V: absolute cycles, issue stamps and validity
// mirrors; no hardware generation table or extra SRAM port.
class context_sram {
 public:
  struct query {
    uint64_t stamp=0, queued=0, due=0, address=0;
    unsigned row=0;
    uint8_t state=0; // queued, SRAM response pending, ready in input position
  };
  struct counters {
    uint64_t starts=0, captures=0, installs=0, retires=0;
    uint64_t queries=0, read_grants=0, read_returns=0, consumes=0;
    uint64_t read_conflicts=0, write_conflicts=0, piggybacks=0, prepared_transfers=0;
  } count;
  bool can_start(uint64_t cycle) const { return !startup_live_ && (!used_ || cycle>released_); }
  void start(unsigned row,uint64_t address,uint64_t cycle) {
    assert(row<256 && address && !(address&31) && can_start(cycle));
    assert(!installed_[row]);
    startup_live_=true;used_=true;captured_=false;row_=row;address_=address;queued_=cycle;++count.starts;
  }
  bool install_offer(uint64_t cycle) const { return startup_live_ && !captured_ && cycle>queued_; }
  unsigned startup_row() const { return row_; }
  uint64_t startup_address() const { return address_; }
  void capture() { assert(startup_live_ && !captured_);captured_=true;++count.captures; }
  void install(unsigned row,uint64_t address,uint64_t cycle) {
    assert(startup_live_ && captured_ && row==row_ && address==address_);
    sectors_[row]=address>>5;installed_[row]=true;startup_live_=false;released_=cycle;++count.installs;
  }
  bool installed(unsigned row) const { return row<256 && installed_[row]; }
  uint64_t piggyback(unsigned row) { assert(installed(row));++count.piggybacks;return sectors_[row]<<5; }
  void retire(unsigned row) { assert(installed(row));installed_[row]=false;++count.retires; }
  // Project existing input-Q capacities; never add an independent resource knob.
  void configure_source(unsigned source, unsigned capacity) {
    assert(source<2 && capacity>0 && capacity<=32);
    if (configured_[source]) {assert(capacity_[source]==capacity);return;}
    for (unsigned i=0;i<32;++i) assert(!queries_[source*32+i].state);
    capacity_[source]=capacity;configured_[source]=true;
  }
  bool lookup(unsigned source,unsigned slot,unsigned row,uint64_t stamp,uint64_t cycle,uint64_t *address) {
    assert(source<2 && slot<capacity_[source] && installed(row));
    auto &q=queries_[source*32+slot];
    if(!q.state) {q.row=row;q.stamp=stamp;q.queued=cycle;q.state=1;++count.queries;}
    assert(q.row==row && q.stamp==stamp);
    if(q.state!=3 || cycle<q.due)return false;
    *address=q.address;return true;
  }
  // Transfer the already-returned front preparation data into the real input
  // position. No additional SRAM query, port or latency is charged here.
  void accept_prepared(unsigned source,unsigned slot,unsigned row,uint64_t stamp,uint64_t address,uint64_t cycle) {
    assert(source<2 && slot<capacity_[source] && installed(row));
    auto &q=queries_[source*32+slot];assert(!q.state);
    assert(address==(sectors_[row]<<5)); // V compares the stable SRAM backing.
    q.row=row;q.stamp=stamp;q.address=address;q.queued=q.due=cycle;q.state=3;
    ++count.queries;++count.prepared_transfers;++count.read_returns;
  }
  bool has_query(unsigned source,unsigned slot) const {return queries_[source*32+slot].state!=0;}
  void consume(unsigned source,unsigned slot,unsigned row,uint64_t stamp) {
    assert(source<2 && slot<capacity_[source]);
    auto &q=queries_[source*32+slot];assert(q.state==3 && q.row==row && q.stamp==stamp);
    q=query{};++count.consumes;
  }
  // Exactly one logical address client joins the existing bank arbiter.
  // Called after the existing operand clients. Reads never invent a port.
  bool step_reads(v05::private139_atomic_sram::model_v1 &banks,uint64_t cycle) {
    namespace a=v05::private139_atomic_sram;
    bool progress=false;
    for(auto &q:queries_)if(q.state==2 && q.due<=cycle) {q.state=3;++count.read_returns;progress=true;}
    if (read_used_ && last_read_cycle_ == cycle) return progress;
    for(unsigned n=0;n<2;++n) {
      const unsigned source=(rr_+n)%2,begin=source*32,end=begin+capacity_[source];
      for(unsigned i=begin;i<end;++i) {
        auto &q=queries_[i];if(q.state!=1 || q.queued>=cycle)continue;
        const auto status=a::note_context_access(&banks,q.row,cycle,false);
        if(status==a::kStatusBankConflict) {++count.read_conflicts;return progress;}
        assert(status==a::kStatusOk);
        q.address=sectors_[q.row]<<5;q.state=2;
        // SRAM return plus input address-register boundary, as in RTL.
        q.due=cycle+banks.read_latency+1;rr_=1-source;
        read_used_=true;last_read_cycle_=cycle;++count.read_grants;return true;
      }
    }
    return progress;
  }
  unsigned pending_reads() const {unsigned n=0;for(const auto&q:queries_)n+=q.state!=0;return n;}
  unsigned pending_startup() const {return startup_live_;}
 private:
  std::array<uint64_t,256> sectors_{};
  std::array<bool,256> installed_{};
  std::array<query,64> queries_{};
  unsigned capacity_[2]={8,4};
  bool configured_[2]={false,false};
  unsigned row_=0,rr_=0;
  uint64_t address_=0,queued_=0,released_=0;
  uint64_t last_read_cycle_=0;
  bool read_used_=false;
  bool startup_live_=false,captured_=false,used_=false;
};
}}
#endif
