#ifndef RTCORE_BACKEND_V1_NODE_SCHEDULE_H
#define RTCORE_BACKEND_V1_NODE_SCHEDULE_H

#include <array>
#include <algorithm>
#include "rtcore_backend_v1_events.h"
#include <cstdint>
#include <limits>
#include "rtcore_backend_v1_lifetime.h"

namespace rtcore { namespace backend_v1 {
// Stage control for the agreed three shared Node work/result positions.
// H: valid/stage, ready flags, slot selector (2 bits), bounded service counters.
// M: absolute cycles and age below; these are not 64-bit hardware registers.
// V: rejected duplicate/regressing events. No internal generation/epoch field.
// Payload lives in the caller's SAME indexed work/result carrier; this class
// neither allocates a second result queue nor executes the functional operator.
class node_schedule {
 public:
  static constexpr unsigned capacity = 3;
  // Candidate numerical service uses actual ready/completion events. Existing
  // callers retain their calibrated fixed schedule until the runtime is wired.
  explicit node_schedule(bool handshake_numeric = false)
      : handshake_numeric_(handshake_numeric) {}
  enum stage { free, waiting_raw, raw_held, numeric, result_held };
  enum fragment { idle, prep, final };
  struct position {
    stage state = free;
    bool prep_started = false, prep_done = false, final_started = false;
    bool final_inputs_ready = false, numeric_completed = false;
    uint64_t age = 0, raw_cycle = 0, numeric_start = 0, numeric_done = 0;
    uint64_t prep_end = 0, final_inputs_cycle = 0, result_cycle = 0;
  };
  struct events {
    int numeric_start = -1, backend_start = -1, backend_done = -1;
    fragment started = idle, completed = idle;
  };

  uint64_t event_queries=0,event_skips=0; // O host work, not hardware events.
  uint64_t observed_acquires=0,observed_releases=0; // O lease flows, never availability predicates.
  bool observed_flow_invalid=false;
  // O: Numeric start, Prep start/done, Final start/done, at actual transitions.
  std::array<uint64_t,5> observed_stages{};
  int available(uint64_t cycle) const {
    return valid_event_cycle(cycle) ? pool_.available(cycle) : -1;
  }
  int reserve(uint64_t cycle, int selected = -1) {
    if (!valid_event_cycle(cycle) || next_age_ == limit()) return -1;
    const int id = selected < 0 ? pool_.allocate(cycle) :
        pool_.allocate_at(static_cast<unsigned>(selected), cycle);
    if (id >= 0) {
      observe_flow(observed_acquires);
      positions_[id] = position{};
      positions_[id].state = waiting_raw;
      positions_[id].age = next_age_++;
      event_cycle_ = cycle; next_wake_ = 0;
    }
    return id;
  }
  protocol_status cancel(unsigned id, uint64_t cycle) {
    if (!valid_event_cycle(cycle) || !live(id) || positions_[id].state != waiting_raw)
      return protocol_status::invalid;
    return release(id, cycle);
  }
  protocol_status accept_raw(unsigned id, uint64_t cycle) {
    if (!valid_event_cycle(cycle) || !live(id) || positions_[id].state != waiting_raw ||
        cycle > limit() - 64) return protocol_status::invalid;
    positions_[id].raw_cycle = cycle;
    positions_[id].state = raw_held;
    event_cycle_ = cycle; next_wake_ = 0;
    return protocol_status::ok;
  }
  // Call after the input holder has actually collected the required operands.
  // Unready final work does not reserve or monopolize the integer backend.
  protocol_status final_inputs(unsigned id, uint64_t cycle) {
    if (!valid_event_cycle(cycle) || !live(id) || positions_[id].state == waiting_raw ||
        positions_[id].state == result_held || positions_[id].final_started)
      return protocol_status::invalid;
    if (positions_[id].final_inputs_ready) return protocol_status::duplicate;
    positions_[id].final_inputs_ready = true;
    positions_[id].final_inputs_cycle = cycle;
    event_cycle_ = cycle; next_wake_ = 0;
    return protocol_status::ok;
  }
  protocol_status complete_numeric(unsigned id, uint64_t cycle) {
    if (!handshake_numeric_ || !valid_event_cycle(cycle) || !live(id) ||
        positions_[id].state != numeric || cycle < positions_[id].numeric_start)
      return protocol_status::invalid;
    if (positions_[id].numeric_completed) return protocol_status::duplicate;
    positions_[id].numeric_completed = true;
    positions_[id].numeric_done = cycle;
    event_cycle_ = cycle; next_wake_ = 0;
    return protocol_status::ok;
  }
  protocol_status tick(uint64_t cycle, events *out, bool numeric_ready = true) {
    if (!out || !valid_event_cycle(cycle) || (ticked_ && cycle <= last_cycle_) || cycle > limit() - 64)
      return protocol_status::invalid;
    if (numeric_ready != last_numeric_ready_) next_wake_ = 0;
    last_numeric_ready_ = numeric_ready;
    const bool predicted_idle=cycle<next_wake_;
    *out = events{};
    ticked_ = true;
    last_cycle_ = cycle;
    event_cycle_ = cycle;
    ++event_queries;
    if (rtcore::backend_v1::events::mode()==replay_events::on && predicted_idle) {
      ++event_skips;return protocol_status::ok;
    }
    if (backend_ != idle && cycle >= backend_end_) {
      position &p = positions_[backend_slot_];
      out->backend_done = backend_slot_;
      out->completed = backend_;
      observe_flow(observed_stages[backend_==prep ? 2 : 4]);
      if (backend_ == prep) {
        p.prep_done = true;
        p.prep_end = backend_end_;
      } else {
        p.state = result_held;
        p.result_cycle = backend_end_;
      }
      backend_available_ = backend_end_ + 1;
      backend_ = idle;
    }
    // Legacy: Numeric41/II18. Custom: actual input handshake and explicit
    // completion; no guessed deadline or reuse of the old fixed interval.
    int selected = -1;
    if (numeric_ready && (handshake_numeric_ || cycle >= numeric_available_)) {
      for (unsigned i = 0; i < capacity; ++i) {
        const position &p = positions_[i];
        if (p.state == raw_held && p.raw_cycle < cycle && older(i, selected))
          selected = static_cast<int>(i);
      }
      if (selected >= 0) {
        position &p = positions_[selected];
        p.state = numeric;
        p.numeric_start = cycle;
        p.numeric_completed = !handshake_numeric_;
        p.numeric_done = handshake_numeric_ ? 0 : cycle + 41;
        numeric_available_ = cycle + (handshake_numeric_ ? 1 : 18);
        out->numeric_start = selected;
        observe_flow(observed_stages[0]);
      }
    }
    if (backend_ != idle || cycle < backend_available_) return finish_tick(cycle,*out,predicted_idle);
    // Whole fragments are nonpreemptive. Ready final first; oldest within class.
    selected = -1;
    for (unsigned i = 0; i < capacity; ++i) {
      const position &p = positions_[i];
      if (p.state == numeric && !p.final_started && p.prep_done &&
          p.numeric_completed && p.numeric_done < cycle && p.prep_end < cycle && p.final_inputs_ready &&
          p.final_inputs_cycle < cycle && older(i, selected)) selected = i;
    }
    fragment chosen = final;
    if (selected < 0) {
      chosen = prep;
      for (unsigned i = 0; i < capacity; ++i) {
        const position &p = positions_[i];
        if (p.state == numeric && !p.prep_started && p.numeric_start < cycle &&
            older(i, selected)) selected = i;
      }
    }
    if (selected >= 0) {
      position &p = positions_[selected];
      if (chosen == prep) p.prep_started = true;
      else p.final_started = true;
      backend_ = chosen;
      backend_slot_ = selected;
      backend_end_ = cycle + (chosen == prep ? 9 : 4);
      out->backend_start = selected;
      out->started = chosen;
      observe_flow(observed_stages[chosen==prep ? 1 : 3]);
    }
    return finish_tick(cycle,*out,predicted_idle);
  }
  bool result_ready(unsigned id, uint64_t cycle) const {
    return live(id) && positions_[id].state == result_held &&
        cycle > positions_[id].result_cycle;
  }
  // Caller proves the last field consumer and control owner have captured.
  // RC registration/ACK alone must never call this method.
  protocol_status capture_complete(unsigned id, uint64_t cycle) {
    if (!valid_event_cycle(cycle) || !result_ready(id, cycle))
      return protocol_status::not_ready;
    return release(id, cycle);
  }
  // RC reports an already-observed actual capture edge; this is not a new
  // arbitration. Reuse is legal now iff that edge precedes the current edge.
  protocol_status capture_observed(unsigned id, uint64_t captured, uint64_t now) {
    if (!valid_event_cycle(now) || captured > now || !result_ready(id, captured))
      return protocol_status::not_ready;
    const auto status = pool_.release(id, captured);
    if (status == protocol_status::ok) {
      observe_flow(observed_releases);
      positions_[id] = position{};
      event_cycle_ = now; next_wake_ = 0;
    }
    return status;
  }
  const position &at(unsigned id) const { return positions_.at(id); }
  bool live(unsigned id) const { return pool_.live(id); }
  unsigned occupied() const { return pool_.count(); }
  fragment active_fragment() const { return backend_; }
  // O/M read views of the existing service calendar; no selection or tick.
  uint64_t numeric_available_cycle() const { return numeric_available_; }
  uint64_t backend_available_cycle() const { return backend_available_; }
  uint64_t backend_end_cycle() const { return backend_end_; }
  unsigned backend_position() const { return backend_slot_; }
 private:
  protocol_status finish_tick(uint64_t cycle,const events &out,bool predicted_idle) {
    if(rtcore::backend_v1::events::mode()==replay_events::off)return protocol_status::ok;
    if(predicted_idle && (out.numeric_start>=0 || out.backend_start>=0 || out.backend_done>=0))
      replay_events::fail("node_backend_wake_shadow");
    next_wake_=limit();
    if(backend_!=idle)next_wake_=backend_end_;
    const uint64_t backend_ready=backend_!=idle ? backend_end_+1 : backend_available_;
    for(const auto &p:positions_) {
      if(p.state==raw_held && last_numeric_ready_)next_wake_=std::min(next_wake_,std::max(p.raw_cycle+1,numeric_available_));
      if(p.state!=numeric)continue;
      if(!p.prep_started)next_wake_=std::min(next_wake_,std::max(p.numeric_start+1,backend_ready));
      if(!p.final_started && p.prep_done && p.final_inputs_ready && p.numeric_completed)
        next_wake_=std::min(next_wake_,std::max({p.numeric_done+1,p.prep_end+1,p.final_inputs_cycle+1,backend_ready}));
    }
    // Any still-eligible work must be reconsidered on the next service edge.
    if(next_wake_<=cycle)next_wake_=cycle+1;
    return protocol_status::ok;
  }
  uint64_t next_wake_=0; // M: invalidated by every external schedule mutation.
  void observe_flow(uint64_t &counter) {
    if(counter==std::numeric_limits<uint64_t>::max()) observed_flow_invalid=true;
    else ++counter;
  }
  static uint64_t limit() { return std::numeric_limits<uint64_t>::max(); }
  bool valid_event_cycle(uint64_t cycle) const { return cycle >= event_cycle_; }
  bool older(unsigned id, int other) const {
    return other < 0 || positions_[id].age < positions_[other].age;
  }
  protocol_status release(unsigned id, uint64_t cycle) {
    const auto status = pool_.release(id, cycle);
    if (status == protocol_status::ok) {
      observe_flow(observed_releases);
      positions_[id] = position{};
      event_cycle_ = cycle; next_wake_ = 0;
    }
    return status;
  }
  slot_pool<capacity> pool_;
  std::array<position, capacity> positions_ = {};
  uint64_t next_age_ = 1, numeric_available_ = 0, backend_available_ = 0;
  uint64_t backend_end_ = 0, last_cycle_ = 0, event_cycle_ = 0;
  fragment backend_ = idle;
  unsigned backend_slot_ = 0;
  bool ticked_ = false;
  bool handshake_numeric_ = false, last_numeric_ready_ = true;
};
}}
#endif
