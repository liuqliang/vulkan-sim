#include "continuation_stack_local_range.h"
#include "caller_save_ideal_service.h"
#include <cassert>
#include <csignal>
#include <cstdio>
#include <sys/wait.h>
#include <sys/resource.h>
#include <unistd.h>
void rejects(uint64_t b,uint64_t n,uint64_t a,uint64_t s) {
  const pid_t child=fork();assert(child>=0);
  if(!child) {struct rlimit r={0,0};setrlimit(RLIMIT_CORE,&r);ispass_stack_range(b,n,a,s);_exit(0);}
  int status=0;assert(waitpid(child,&status,0)==child);
  assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
}
void rejects_config(const char *save,const char *stack,const char *param="off") {
  const pid_t child=fork();assert(child>=0);
  if(!child) {
    struct rlimit r={0,0};setrlimit(RLIMIT_CORE,&r);
    setenv("ISPASS_ABI_LOCAL_JOINT_IDEAL","off",1);
    setenv("ISPASS_CALLER_SAVE_LOCAL_IDEAL",save,1);
    setenv("ISPASS_CONT_STACK_LOCAL_IDEAL",stack,1);
    setenv("ISPASS_LOCAL_PARAMS_IDEAL",param,1);
    caller_save_ideal::stack_mode();caller_save_ideal::params_mode();_exit(0);
  }
  int status=0;assert(waitpid(child,&status,0)==child);
  assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
}
int main() {
  assert(ispass_stack_range(1000,160,1000,160));
  assert(ispass_stack_range(1000,160,1152,8)); // last footer word
  assert(!ispass_stack_range(1000,160,992,8));
  assert(!ispass_stack_range(1000,160,1160,8));
  assert(!ispass_stack_range(1000,0,1000,8));
  assert(ispass_stack_range(0x100000000ull,160,0x100000098ull,8));
  rejects(1000,160,996,8);rejects(1000,160,1156,8);
  rejects(~uint64_t{0}-8,16,0,8);rejects(1000,160,~uint64_t{0}-2,8);
  rejects_config("on","on");rejects_config("off","invalid");
  rejects_config("on","off","on");rejects_config("off","on","on");rejects_config("off","off","invalid");
  puts("PASS stack range: frame boundaries, final footer, disjoint neighbors, 64-bit addresses, partial overlap and overflow rejected");
}
