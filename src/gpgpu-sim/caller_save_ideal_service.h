#ifndef CALLER_SAVE_IDEAL_SERVICE_H
#define CALLER_SAVE_IDEAL_SERVICE_H
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
namespace caller_save_ideal {
// M/V-only counterfactual state. No production hardware queue or ABI fields.
inline unsigned joint_mode() {
  static const unsigned value=[](){
    const char *s=std::getenv("ISPASS_ABI_LOCAL_JOINT_IDEAL");
    unsigned m=0;
    if(s && *s && std::strcmp(s,"off")) {
      if(!std::strcmp(s,"on"))m=1;
      else if(!std::strcmp(s,"nomatch"))m=2;
      else std::abort();
    }
    if(m)for(const char *name:{"ISPASS_CALLER_SAVE_LOCAL_IDEAL",
          "ISPASS_CONT_STACK_LOCAL_IDEAL","ISPASS_LOCAL_PARAMS_IDEAL"}) {
      const char *v=std::getenv(name);
      if(v && *v && std::strcmp(v,"off"))std::abort();
    }
    return m;
  }();return value;
}
inline unsigned mode() {
  static const unsigned value=[](){
    const char *s=std::getenv("ISPASS_CALLER_SAVE_LOCAL_IDEAL");
    if(!s || !*s || !std::strcmp(s,"off"))return 0u;
    if(!std::strcmp(s,"on"))return 1u;
    if(!std::strcmp(s,"nomatch"))return 2u;
    std::abort();return 0u;
  }();return value;
}
inline unsigned stack_mode() {
  static const unsigned value=[](){
    const char *s=std::getenv("ISPASS_CONT_STACK_LOCAL_IDEAL");
    unsigned m=0;
    if(s && *s && std::strcmp(s,"off")) {
      if(!std::strcmp(s,"on"))m=1;
      else if(!std::strcmp(s,"nomatch"))m=2;
      else std::abort();
    }
    if(m==1 && mode()==1)std::abort(); // single-item experiments only
    return m;
  }();return value;
}
inline unsigned params_mode() {
  static const unsigned value=[](){
    const char *s=std::getenv("ISPASS_LOCAL_PARAMS_IDEAL");
    unsigned m=0;
    if(s && *s && std::strcmp(s,"off")) {
      if(!std::strcmp(s,"on"))m=1;
      else if(!std::strcmp(s,"nomatch"))m=2;
      else std::abort();
    }
    if(m==1 && (mode()==1 || stack_mode()==1))std::abort();
    return m;
  }();return value;
}
inline bool observe() {
  static const bool value=[](){
    bool enabled=false;
    for(const char *name:{"ISPASS_CALLER_SAVE_LOCAL_OBSERVER","ISPASS_CONT_STACK_LOCAL_OBSERVER","ISPASS_LOCAL_PARAMS_OBSERVER"}) {
      const char *s=std::getenv(name);
      if(!s || !*s || !std::strcmp(s,"0"))continue;
      if(std::strcmp(s,"1"))std::abort();
      enabled=true;
    }
    return enabled;
  }();return value;
}
template<class T> class slot {
 public:
  bool full() const {return live_;}
  bool ready(uint64_t cycle) const {return live_ && cycle>=due_;}
  bool accept(T value,uint64_t cycle) {
    if(live_)return false;
    assert(cycle!=~uint64_t{0});value_=value;due_=cycle+1;live_=true;return true;
  }
  T peek() const {assert(live_);return value_;}
  T pop(uint64_t cycle) {assert(ready(cycle));live_=false;return value_;}
 private:
  T value_{};uint64_t due_=0;bool live_=false;
};
}
#endif
