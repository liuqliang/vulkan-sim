#include "rtcore_replay_events.h"
#include <cassert>
#include <map>
#include <thread>
#include <vector>
using rtcore::replay_events::mailbox;
void check_owner() {
  std::map<unsigned, unsigned> objects;
  typedef decltype(objects)::iterator handle;
  mailbox<handle, 4> events;
  std::vector<handle> batch;
  for (unsigned i=0; i<4; ++i) events.insert(i, objects.emplace(i, i+10).first);
  events.wake(2); // duplicate notifications coalesce, even when full
  assert(events.pending()==4 && events.size()==4);
  events.remove(1); objects.erase(1); // cancel queued handle before reuse
  events.insert(1, objects.emplace(1, 101).first);
  events.drain(&batch);
  assert(batch.size()==4 && events.pending()==0 && events.size()==4);
  unsigned sum=0;for (auto i:batch)sum+=i->second;
  assert(sum==10+101+12+13);
  events.drain(&batch);assert(batch.empty()); // resident waiters aren't polling events
  handle found;assert(events.lookup(1,&found) && found->second==101);
  events.wake(1); events.wake(1);events.drain(&batch);
  assert(batch.size()==1 && batch[0]==found);
  events.remove(1);objects.erase(1);assert(!events.lookup(1,&found));
  for(unsigned i: {0u,2u,3u})events.remove(i);
  assert(events.size()==0 && events.pending()==0);
}
int main(int argc,char **argv) {
  if(argc>1) {
    mailbox<int,2> x;
    if(!std::strcmp(argv[1],"duplicate")){x.insert(0,1);x.insert(0,2);}
    else if(!std::strcmp(argv[1],"missing"))x.wake(0);
    else if(!std::strcmp(argv[1],"range"))x.insert(2,1);
    else if(!std::strcmp(argv[1],"remove"))x.remove(0);
    else rtcore::replay_events::mode();
    return 0;
  }
  std::thread a(check_owner),b(check_owner);a.join();b.join();
}
