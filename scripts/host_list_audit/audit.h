// Benchmark-only instrumentation. Injected into an isolated, clean source copy.
// Does not change candidate contents, comparator, ordering or simulated state.
#ifndef HOST_LIST_AUDIT_H
#define HOST_LIST_AUDIT_H
#include <stdint.h>
#include <array>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <map>
#include <string>
#include <vector>
#include <time.h>
namespace host_list_audit {
using Record = std::array<uint64_t, 12>;
using Identity = std::array<uint64_t, 4>;
inline uint64_t now() { timespec t; clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t); return uint64_t(t.tv_sec)*1000000000+t.tv_nsec; }
struct Timer { uint64_t calls=0, ns=0; };
struct Stats {
 uint64_t calls=0, nonempty=0, entries=0, grants=0, grant_cycles=0;
 uint64_t pairs=0, same_members=0, same_inputs=0, same_order=0, same_member_new_keys=0, same_inputs_no_grant=0;
 uint64_t stable_run=0, stable_max=0, allocs=0, frees=0, bytes=0;
 uint64_t last_cycle=0; bool initialized=false;
 std::vector<Record> previous, input;
 std::vector<Identity> order;
 std::map<uint64_t,uint64_t> sizes, runs;
 std::map<std::string,Timer> timers;
};
struct Registry {
 int mode=0; unsigned offset=0; std::map<std::pair<unsigned,std::string>,Stats> stats;
 Registry() { const char *m=getenv("VULKAN_SIM_HOST_LIST_AUDIT"); if(m)mode=std::string(m)=="counts"?1:std::string(m)=="timing"?2:0; const char *o=getenv("VULKAN_SIM_HOST_LIST_AUDIT_OFFSET");if(o)offset=std::strtoul(o,nullptr,10); }
 ~Registry() { report(); }
 void report() {
  const char *p=getenv("VULKAN_SIM_HOST_LIST_AUDIT_OUTPUT");if(!mode||!p)return;
  FILE *f=fopen(p,"w");if(!f)return;
  uint64_t overhead=UINT64_MAX;for(unsigned i=0;i<10000;i++){auto a=now();auto b=now();overhead=std::min(overhead,b-a);}
  fprintf(f,"{\"mode\":%d,\"period\":67,\"offset\":%u,\"timer_pair_min_ns\":%llu,\"lists\":[",mode,offset,(unsigned long long)overhead);
  bool first=true;for(auto &x:stats){auto &s=x.second;auto runs=s.runs;if(s.stable_run)runs[s.stable_run]++;
   if(!first)fprintf(f,",");first=false;
   fprintf(f,"{\"sm\":%u,\"name\":\"%s\"",x.first.first,x.first.second.c_str());
#define FIELD(n) fprintf(f,",\"" #n "\":%llu",(unsigned long long)s.n)
   FIELD(calls);FIELD(nonempty);FIELD(entries);FIELD(grants);FIELD(grant_cycles);FIELD(pairs);FIELD(same_members);FIELD(same_inputs);FIELD(same_order);FIELD(same_member_new_keys);FIELD(same_inputs_no_grant);FIELD(stable_max);FIELD(allocs);FIELD(frees);FIELD(bytes);
#undef FIELD
   fprintf(f,",\"sizes\":{");bool sep=false;for(auto &h:s.sizes){fprintf(f,"%s\"%llu\":%llu",sep?",":"",(unsigned long long)h.first,(unsigned long long)h.second);sep=true;}
   fprintf(f,"},\"stable_runs\":{");sep=false;for(auto &h:runs){fprintf(f,"%s\"%llu\":%llu",sep?",":"",(unsigned long long)h.first,(unsigned long long)h.second);sep=true;}
   fprintf(f,"},\"timers\":{");sep=false;for(auto &t:s.timers){fprintf(f,"%s\"%s\":{\"samples\":%llu,\"ns\":%llu}",sep?",":"",t.first.c_str(),(unsigned long long)t.second.calls,(unsigned long long)t.second.ns);sep=true;}fprintf(f,"}}");
  }fprintf(f,"]}\n");fclose(f);
 }
};
inline Registry &registry(){static Registry r;return r;}
struct Probe {
 Stats *s; uint64_t cycle,start=0,issued=0; int mode,selection; const char *stage=nullptr; bool same_now=false;
 Probe(unsigned sm,const char *name,uint64_t c):s(nullptr),cycle(c),mode(registry().mode),selection((c+registry().offset)%67) {if(mode)s=&registry().stats[{sm,name}]; phase("collect");}
 bool timed(const char *n)const {if(mode!=2)return false;return selection==(std::string(n)=="collect"?0:std::string(n)=="priority"?1:std::string(n)=="sort"?2:std::string(n)=="allocate"?3:4);}
 void stop(){if(start){uint64_t dt=now()-start;auto &t=s->timers[stage];t.calls++;t.ns+=dt;start=0;}}
 void phase(const char *n){stop();stage=n;if(n&&timed(n))start=now();}
 void allocation(uint64_t elapsed,size_t bytes){if(!s)return;s->allocs++;s->bytes+=bytes;if(timed("allocate")){auto &t=s->timers["allocate"];t.calls++;t.ns+=elapsed;}}
 void release(uint64_t elapsed){if(!s)return;s->frees++;if(timed("release")){auto &t=s->timers["release"];t.calls++;t.ns+=elapsed;}}
 void grant(){if(mode==1)issued++;}
 template<class V,class F> void observe(const V &v,F key){
  if(mode!=1)return;
  std::vector<Record> input;for(auto i:v)input.push_back(key(i));auto sorted=input;std::sort(sorted.begin(),sorted.end());
  s->calls++;s->sizes[v.size()]++;s->entries+=v.size();if(!v.empty())s->nonempty++;
  bool same=false;
  if(s->initialized&&cycle==s->last_cycle+1&&!v.empty()) {
   s->pairs++;
   bool members=sorted.size()==s->previous.size();if(members)for(size_t i=0;i<sorted.size();i++)for(unsigned j=0;j<4;j++)if(sorted[i][j]!=s->previous[i][j])members=false;
   if(members)s->same_members++;
   if(members&&sorted!=s->previous)s->same_member_new_keys++;
   same=(sorted==s->previous && input==s->input);same_now=same;if(same)s->same_inputs++;
  }
  if(!same){if(s->stable_run)s->runs[s->stable_run]++;s->stable_run=v.empty()?0:1;}else s->stable_run++;
  s->stable_max=std::max(s->stable_max,s->stable_run);
  s->previous=std::move(sorted);s->input=std::move(input);
 }
 template<class V> void ordered(const V &v){
  if(mode!=1)return;
  std::vector<Identity> order;for(auto it:v){const auto &k=it->first;order.push_back({k.owner_hw_sid,k.request_identity,k.request_generation,k.producer_operation_seq});}
  if(s->initialized&&cycle==s->last_cycle+1&&!v.empty()&&order==s->order)s->same_order++;
  s->order=std::move(order);s->last_cycle=cycle;s->initialized=true;
 }
 ~Probe(){stop();if(mode==1){s->grants+=issued;s->grant_cycles+=issued!=0;s->same_inputs_no_grant+=same_now&&issued==0;}}
};
template<class T> struct Vector:std::vector<T> {
 using Base=std::vector<T>;Probe *p;explicit Vector(Probe *q):p(q){}
 void reserve(size_t n){bool grow=n>this->capacity();auto a=grow&&p->timed("allocate")?now():0;Base::reserve(n);if(grow)p->allocation(a?now()-a:0,this->capacity()*sizeof(T));}
 void push_back(const T &v){bool grow=this->size()==this->capacity();auto a=grow&&p->timed("allocate")?now():0;Base::push_back(v);if(grow)p->allocation(a?now()-a:0,this->capacity()*sizeof(T));}
 ~Vector(){if(this->capacity()){auto a=p->timed("release")?now():0;{Base release;release.swap(*this);}p->release(a?now()-a:0);}}
};
}
#endif
