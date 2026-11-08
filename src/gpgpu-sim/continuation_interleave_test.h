#ifndef CONTINUATION_INTERLEAVE_TEST_H
#define CONTINUATION_INTERLEAVE_TEST_H
// Default-off V/O hooks, not hardware fields or a production timing model.
// Test scope: one launch on one serially serviced SM, no host-parallel service.
#include <map>
#include <set>
#include <cstdio>
#include <cstdlib>
#include "../cuda-sim/rtcore_v05_pre_submit_publication_bridge.h"
namespace continuation_interleave_test {
namespace ar = rtcore::v05::address_range_registry;
namespace pb = rtcore::v05::pre_submit_publication;
inline unsigned delay() {
  static unsigned n = []() { const char *s=std::getenv("VULKAN_SIM_TEST_CONTINUATION_ACK_DELAY");
    if (!s || !*s) return 0u;
    char *end=NULL; unsigned long v=std::strtoul(s,&end,10);
    if (*end || v>100000) std::abort(); return static_cast<unsigned>(v); }();
  return n;
}
inline bool replay() {
  static bool b = []() {const char *s=std::getenv("VULKAN_SIM_TEST_CONTINUATION_STALE_RESPONSE");
    if (!s || !*s || !std::strcmp(s,"0")) return false;
    if (std::strcmp(s,"1")) std::abort(); return true;}(); return b;
}
inline bool enabled() {return delay() || replay();}
inline void require(bool p) {if(!p) {std::fprintf(stderr,"CONTINUATION_INTERLEAVE_TEST assertion failed\n");std::abort();}}
struct ticket { ar::transaction_token_v0 token; uint64_t address; unsigned warp; };
struct held_ack {unsigned uid,warp,kind; uint64_t ready; bool fence_seen;};
static std::map<unsigned,ticket> tickets;
static std::map<uint64_t,ticket> completed;
static std::map<unsigned,ticket> archived;
static std::set<unsigned> initial_waiting;
static std::set<unsigned> delayed_kinds;
static std::map<unsigned,held_ack> held;
static std::set<std::pair<uint64_t,uint64_t> > replayed_records;
inline bool same_snapshot(const pb::bridge_snapshot_v0 &a,const pb::bridge_snapshot_v0 &b) {
 return a.registered_group_count==b.registered_group_count &&
 a.authority.active_record_count==b.authority.active_record_count &&
 a.authority.generation_history_count==b.authority.generation_history_count &&
 a.authority.allocated_count==b.authority.allocated_count &&
 a.authority.release_pending_count==b.authority.release_pending_count &&
 a.registry.record_count==b.registry.record_count &&
 a.registry.transaction_count==b.registry.transaction_count &&
 a.registry.provisional_count==b.registry.provisional_count &&
 a.registry.pending_bind_count==b.registry.pending_bind_count &&
 a.registry.live_count==b.registry.live_count &&
 a.registry.cancel_pending_count==b.registry.cancel_pending_count &&
 a.registry.release_pending_count==b.registry.release_pending_count;
}
inline void replay_ticket(const ticket &current,const ticket &old,const char *site) {
 const auto &t=current.token; auto &bridge=pb::shared_bridge();
 const auto before=bridge.snapshot();
 const auto status=bridge.complete_publication_store(old.token);
 require(status==ar::kStatusTransactionNotFound && same_snapshot(before,bridge.snapshot()));
 // Existing live transaction ID with an old record identity must also fail.
 auto corrupt=t;corrupt.record_id=old.token.record_id;
 const auto mismatch=bridge.complete_publication_store(corrupt);
 require(mismatch==ar::kStatusStaleTransaction && same_snapshot(before,bridge.snapshot()));
 std::printf("CONTINUATION_TEST_OLD_TICKET site=%s address=0x%llx old_transaction=%llu new_transaction=%llu old_record=%llu new_record=%llu old_status=%s mismatch_status=%s snapshot_unchanged=1 new_pending=1\n",
 site,(unsigned long long)current.address,(unsigned long long)old.token.transaction_id,
 (unsigned long long)t.transaction_id,(unsigned long long)old.token.record_id,
 (unsigned long long)t.record_id,ar::status_name(status),ar::status_name(mismatch));
}
inline void attach(const mem_fetch *mf,const ar::transaction_token_v0 &t) {
 if(!enabled()) return; require(mf->get_sid()==0);
 ticket current={t,mf->get_addr(),mf->get_wid()};
 require(tickets.emplace(mf->get_request_uid(),current).second);
 auto old=completed.find(current.address);
 if(!replay() || old==completed.end() || old->second.token.record_id==t.record_id) return;
 archived.emplace(mf->get_request_uid(),old->second);
 if(replayed_records.insert({old->second.token.record_id,t.record_id}).second)
   replay_ticket(current,old->second,"new_accept");
}
inline void complete(const mem_fetch *mf,const ar::transaction_token_v0 &t,uint64_t cycle) {
 if(!enabled()) return; auto it=tickets.find(mf->get_request_uid()); require(it!=tickets.end());
 require(it->second.token.transaction_id==t.transaction_id);
 completed[it->second.address]=it->second;tickets.erase(it);archived.erase(mf->get_request_uid());
 std::printf("CONTINUATION_TEST_TICKET_COMPLETE transaction=%llu cycle=%llu\n",(unsigned long long)t.transaction_id,(unsigned long long)cycle);
}
inline bool hold_ack(const mem_fetch *mf,uint64_t cycle) {
 const bool initial_fence=initial_waiting.count(mf->get_wid())!=0;
 if(!delay() || mf->get_type()!=WRITE_ACK) return false;
 auto active=held.find(mf->get_request_uid());
 if(active!=held.end()) {
  if(cycle<active->second.ready) return true;
  std::printf("CONTINUATION_TEST_ACK_RELEASE uid=%u kind=%u cycle=%llu fence_seen=%u\n",mf->get_request_uid(),active->second.kind,(unsigned long long)cycle,active->second.fence_seen);
  held.erase(active);return false;
 }
 auto it=tickets.find(mf->get_request_uid());
 if(it==tickets.end() && !mf->israytrace() && !initial_fence) return false;
 unsigned kind=it==tickets.end()?(mf->israytrace()?9:10):static_cast<unsigned>(it->second.token.access) +
     (it->second.token.completion_transaction_generation ? 100 : 0);
 auto old=archived.find(mf->get_request_uid());
 if(old!=archived.end())kind+=200;
 if(!delayed_kinds.insert(kind).second) return false;
 require(mf->get_sid()==0);
 held_ack h={mf->get_request_uid(),mf->get_wid(),kind,cycle+delay(),false};held.emplace(h.uid,h);
 std::printf("CONTINUATION_TEST_ACK_HOLD uid=%u warp=%u kind=%u transaction=%llu cycle=%llu ready=%llu\n",h.uid,h.warp,kind,
 (unsigned long long)(it==tickets.end()?0:it->second.token.transaction_id),(unsigned long long)cycle,(unsigned long long)h.ready);
 if(old!=archived.end())replay_ticket(it->second,old->second,"held_ack");
 return true;
}
inline void terminal_release(unsigned sid, unsigned warp, unsigned generation,
                             unsigned completion, unsigned mask) {
 if(!enabled())return;require(sid==0);
 for(const auto &item:tickets) {const auto &t=item.second.token;
  if(item.second.warp==warp && t.owner_generation==generation &&
     t.completion_transaction_generation==completion && (mask&(1u<<t.lane_id)))
    require(false);
 }
 std::printf("CONTINUATION_TEST_TERMINAL_RELEASE warp=%u generation=%u completion=%u mask=0x%x pending_tickets=0\n",warp,generation,completion,mask);
}
inline void fence_wait(unsigned sid,unsigned warp,bool live,uint64_t outstanding,uint64_t cycle,bool stores_pending=false) {
 if(!delay() || (!outstanding && !stores_pending)) return; require(sid==0);
 for(auto &item:held) {auto &h=item.second;
  if(h.warp!=warp || h.fence_seen) continue;
  const auto t=tickets.find(h.uid);if(t==tickets.end() && h.kind!=10)continue;
  bool is_live=t!=tickets.end() && t->second.token.completion_transaction_generation!=0;
  if(live!=is_live)continue;
  h.fence_seen=true;
  std::printf("CONTINUATION_TEST_FENCE_WAIT uid=%u warp=%u live=%u outstanding=%llu cycle=%llu stores_pending=%u\n",h.uid,warp,live,(unsigned long long)outstanding,(unsigned long long)cycle,stores_pending);
 }
}
inline void initial_fence(unsigned sid,unsigned warp,bool pending,uint64_t cycle) {
 if(!delay())return;require(sid==0);
 if(pending)initial_waiting.insert(warp);else initial_waiting.erase(warp);
 fence_wait(sid,warp,false,0,cycle,pending);
}

}
#endif
