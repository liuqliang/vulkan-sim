#ifndef RTCORE_BACKEND_V1_PORTS_H
#define RTCORE_BACKEND_V1_PORTS_H
#include "rtcore_backend_v1_lifetime.h"
#include <array>
#include <cstdint>
#include <limits>

namespace rtcore { namespace backend_v1 {
// One instance per physical Private/Memory/Complex port. Eligible/partial
// inputs must come from the same cycle-start snapshot for all instances.
// H: finite source/packet selectors and optional offer lock. Absolute cycle
// and packet fingerprint are M/V; the fingerprint is not a hardware tag.
template <unsigned Sources> class capture_port {
 public:
  struct candidate {
    bool valid = false, eligible = false, partial_payload = false;
    unsigned packet = 0;
    uint64_t fingerprint = 0;
    unsigned physical_slot = Sources; // M projection of the original physical result position.
  };
  struct selection {
    unsigned source = 0, packet = 0;
    bool valid = false, locked = false;
  };
  uint64_t observed_fires=0; // O, never a bandwidth or availability predicate.
  bool observed_invalid=false;
  explicit capture_port(unsigned width = 1) : width_(width) {}
  protocol_status begin_cycle(uint64_t cycle) {
    if (!width_ || width_ > 4 || (started_ && cycle <= cycle_))
      return protocol_status::invalid;
    started_ = true; cycle_ = cycle; used_ = 0;
    return protocol_status::ok;
  }
  protocol_status select(const std::array<candidate, Sources> &c,
                         selection *out) const {
    if (!started_ || !out) return protocol_status::invalid;
    *out = selection{};
    if (used_ == width_) return protocol_status::backpressure;
    if (locked_) {
      if (!c[source_].valid || c[source_].packet != packet_ ||
          c[source_].fingerprint != fingerprint_) return protocol_status::invalid;
      // The offered payload must remain visible under backpressure; eligibility
      // may fall after locking. It cannot let another packet steal the port.
      *out = {source_, packet_, true, true};
      return protocol_status::ok;
    }
    for (unsigned priority = 0; priority < 2; ++priority)
      for (unsigned i = 0; i < Sources; ++i) {
        const unsigned s = (rr_ + i) % Sources;
        if (c[s].valid && c[s].eligible && c[s].partial_payload == (priority == 0)) {
          *out = {s, c[s].packet, true, false}; return protocol_status::ok;
        }
      }
    return protocol_status::not_ready;
  }
  // Called only when ready/valid is actually exposed to a receiver, not for an
  // internal peek. Source payload remains in the source holder until capture.
  protocol_status offer(const selection &s, const candidate &c) {
    if (!started_ || used_ >= width_ || !s.valid || s.source >= Sources ||
        !c.valid || c.packet != s.packet || (!locked_ && !c.eligible))
      return protocol_status::invalid;
    if (locked_ && (source_ != s.source || packet_ != s.packet ||
                    fingerprint_ != c.fingerprint)) return protocol_status::invalid;
    locked_ = true; source_ = s.source; packet_ = s.packet;
    fingerprint_ = c.fingerprint;
    return protocol_status::ok;
  }
  protocol_status fire(const selection &s) {
    if (!started_ || !locked_ || used_ >= width_ || !s.valid ||
        s.source != source_ || s.packet != packet_) return protocol_status::invalid;
    locked_ = false; ++used_; rr_ = (source_ + 1) % Sources;
    if(observed_fires==std::numeric_limits<uint64_t>::max()) observed_invalid=true;
    else ++observed_fires;
    return protocol_status::ok;
  }
  bool locked() const { return locked_; }
  unsigned cursor() const { return rr_; }
  unsigned used() const { return used_; }
 private:
  unsigned width_, rr_ = 0, used_ = 0, source_ = 0, packet_ = 0;
  uint64_t cycle_ = 0, fingerprint_ = 0;
  bool started_ = false, locked_ = false;
};

// Model of source-local result RR followed by unit-port RR. Row remains a
// routing/validation key only. Original capture_port owns handshake checks.
class local_capture_port : public capture_port<258> {
 public:
  using base=capture_port<258>;
  explicit local_capture_port(bool physical=false,unsigned width=1):base(width),physical_(physical),width_(width) {}
  protocol_status select(const std::array<candidate,258> &c,selection *out) const {
    if(!physical_ || locked())return base::select(c,out);
    if(!out)return protocol_status::invalid;
    *out=selection{};
    if(used()>=width_)return protocol_status::backpressure;
    int rows[11];for(auto &r:rows)r=-1;
    bool partial=false;
    for(unsigned r=0;r<258;++r)if(c[r].valid && c[r].eligible) {
      const unsigned p=c[r].physical_slot;
      if(p>=11 || rows[p]>=0)return protocol_status::invalid;
      rows[p]=int(r);partial|=c[r].partial_payload;
    }
    for(unsigned n=0;n<7;++n) {
      const unsigned g=(group_+n)%7;
      for(unsigned k=0;k<count(g);++k) {
        const unsigned p=start(g)+(local_[g]+k)%count(g);
        if(rows[p]<0)continue;
        const unsigned r=unsigned(rows[p]);
        if(partial && !c[r].partial_payload)continue;
        *out={r,c[r].packet,true,false};return protocol_status::ok;
      }
    }
    return protocol_status::not_ready;
  }
  protocol_status offer(const selection &s,const candidate &c) {
    if(physical_ && (c.physical_slot>=11 || (locked() && held_!=c.physical_slot)))return protocol_status::invalid;
    const auto status=base::offer(s,c);
    if(status==protocol_status::ok)held_=c.physical_slot;
    return status;
  }
  protocol_status fire(const selection &s) {
    const auto status=base::fire(s);
    if(status==protocol_status::ok && physical_)for(unsigned g=0;g<7;++g)
      if(held_>=start(g) && held_<start(g)+count(g)) {
        local_[g]=(held_-start(g)+1)%count(g);group_=(g+1)%7;break;
      }
    return status;
  }
  unsigned cursor() const {return physical_?group_:base::cursor();}
 private:
  static unsigned start(unsigned g){const unsigned b[]={0,3,4,5,6,8,10};return b[g];}
  static unsigned count(unsigned g){const unsigned n[]={3,1,1,1,2,2,1};return n[g];}
  bool physical_;unsigned width_,group_=0,held_=0;
  std::array<unsigned,7> local_{};
};

// Complex sees eight bank nominees plus one Control-owned Resume source.
class complex_local_capture_port : public capture_port<256> {
 public:
  using base=capture_port<256>;
  explicit complex_local_capture_port(unsigned width=1,bool physical=false):base(width),physical_(physical),width_(width) {}
  protocol_status select(const std::array<candidate,256> &c,selection *out) const {
    if(!physical_ || locked())return base::select(c,out);
    if(!out)return protocol_status::invalid;
    *out=selection{};if(used()>=width_)return protocol_status::backpressure;
    int rows[9];for(auto &r:rows)r=-1;
    bool partial=false;
    for(unsigned r=0;r<256;++r)if(c[r].valid && c[r].eligible)partial|=c[r].partial_payload;
    for(unsigned n=0;n<256;++n) {
      const unsigned r=(resume_cursor_+n)%256;
      if(!c[r].valid || !c[r].eligible || (partial && !c[r].partial_payload))continue;
      const unsigned p=c[r].physical_slot;if(p>=9)return protocol_status::invalid;
      if(p!=8 && rows[p]>=0)return protocol_status::invalid;
      if(rows[p]<0)rows[p]=int(r);
    }
    for(unsigned n=0;n<9;++n) {
      const unsigned p=(port_+n)%9;if(rows[p]<0)continue;
      const unsigned r=unsigned(rows[p]);*out={r,c[r].packet,true,false};return protocol_status::ok;
    }
    return protocol_status::not_ready;
  }
  protocol_status offer(const selection &s,const candidate &c) {
    if(physical_ && (c.physical_slot>=9 || (locked() && held_!=c.physical_slot)))return protocol_status::invalid;
    const auto status=base::offer(s,c);if(status==protocol_status::ok)held_=c.physical_slot;return status;
  }
  protocol_status fire(const selection &s) {
    const auto status=base::fire(s);
    if(status==protocol_status::ok && physical_) {port_=(held_+1)%9;if(held_==8)resume_cursor_=(s.source+1)%256;}
    return status;
  }
  unsigned cursor() const {return physical_?port_:base::cursor();}
  unsigned resume_cursor() const {return physical_?resume_cursor_:base::cursor();}
 private:
  bool physical_;unsigned width_,port_=0,resume_cursor_=0,held_=0;
};

// Immutable branch mapping is M (generated from codecs). Required/captured/
// completed coverage is H-equivalent progress, not C++ layout cost. One logical
// ordinal may require several physical fragments. The plan can be shared by
// all results of a branch; no payload is stored in this object.
class ordinal_coverage {
 public:
  using plan = std::array<fragments, 28>;
  protocol_status begin(const plan &p) {
    if (active_) return protocol_status::backpressure;
    plan_ = p; required_ = captured_ = completed_ = fragments{};
    for (const auto &f : p) required_.merge(f);
    active_ = true;
    return protocol_status::ok;
  }
  protocol_status capture(fragments f) {
    if (!active_ || f.empty() || !required_.contains(f)) return protocol_status::invalid;
    if (captured_.overlaps(f)) return protocol_status::duplicate;
    captured_.merge(f); return protocol_status::ok;
  }
  protocol_status complete(fragments f) {
    if (!active_ || f.empty() || !captured_.contains(f)) return protocol_status::invalid;
    if (completed_.overlaps(f)) return protocol_status::duplicate;
    completed_.merge(f); return protocol_status::ok;
  }
  uint32_t required_mask() const {
    uint32_t bits = 0;
    for (unsigned i = 0; i < 28; ++i) if (!plan_[i].empty()) bits |= uint32_t(1) << i;
    return bits;
  }
  uint32_t captured_mask() const { return covered(captured_); }
  uint32_t completed_mask() const { return covered(completed_); }
  protocol_status end() {
    if (!active_ || completed_mask() != required_mask()) return protocol_status::not_ready;
    active_ = false; return protocol_status::ok;
  }
 private:
  uint32_t covered(fragments f) const {
    uint32_t bits = 0;
    for (unsigned i = 0; i < 28; ++i)
      if (!plan_[i].empty() && f.contains(plan_[i])) bits |= uint32_t(1) << i;
    return bits;
  }
  plan plan_{};
  fragments required_{}, captured_{}, completed_{};
  bool active_ = false;
};
}} // namespace rtcore::backend_v1
#endif
