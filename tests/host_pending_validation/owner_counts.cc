#include "rtcore_host_pending_candidates.h"
#include <cassert>
struct Key {
 unsigned owner_hw_sid, slot;
 bool operator<(const Key &b) const {
  return owner_hw_sid < b.owner_hw_sid ||
    (owner_hw_sid == b.owner_hw_sid && slot < b.slot);
 }
};
int main() {
 rtcore_host_candidates::owner_counted_map<Key, unsigned> m;
 for (unsigned round=0;round<20;++round) {
  for(unsigned sid=0;sid<8;++sid) for(unsigned slot=0;slot<32;++slot) {
   assert(m.insert({{sid,slot},round}).second);
   assert(!m.insert({{sid,slot},round}).second);
   m[{sid,slot}]=round+1;
  }
  for(unsigned sid=0;sid<8;++sid) assert(m.owner_count(sid)==32);
  for(auto i=m.begin();i!=m.end();) {
   if(i->first.slot%2==0)i=m.erase(i);else ++i;
  }
  for(unsigned sid=0;sid<8;++sid) {
   assert(m.owner_count(sid)==16);
   for(unsigned slot=1;slot<32;slot+=2) {
    assert(m.erase(Key{sid,slot})==1);
    assert(m.erase(Key{sid,slot})==0);
   }
   assert(m.owner_count(sid)==0);
  }
  assert(m.empty());
 }
 m[{7,4}]=9;m.clear();assert(m.owner_count(7)==0);
}
