#include "caller_save_ideal_service.h"
#include <cassert>
#include <csignal>
#include <cstdio>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
void check(const char *joint,const char *save,const char *stack,const char *param,int expected) {
  const pid_t child=fork();assert(child>=0);
  if(!child) {
    struct rlimit limit={0,0};setrlimit(RLIMIT_CORE,&limit);
    setenv("ISPASS_ABI_LOCAL_JOINT_IDEAL",joint,1);
    setenv("ISPASS_CALLER_SAVE_LOCAL_IDEAL",save,1);
    setenv("ISPASS_CONT_STACK_LOCAL_IDEAL",stack,1);
    setenv("ISPASS_LOCAL_PARAMS_IDEAL",param,1);
    unsigned result=caller_save_ideal::joint_mode();
    caller_save_ideal::mode();caller_save_ideal::stack_mode();caller_save_ideal::params_mode();
    _exit(int(result));
  }
  int status=0;assert(waitpid(child,&status,0)==child);
  if(expected<0)assert(WIFSIGNALED(status) && WTERMSIG(status)==SIGABRT);
  else assert(WIFEXITED(status) && WEXITSTATUS(status)==expected);
}
int main() {
  check("off","off","off","off",0);
  check("on","off","off","off",1);
  check("nomatch","off","off","off",2);
  check("off","on","off","off",0);
  check("off","off","on","off",0);
  check("off","off","off","on",0);
  check("on","on","off","off",-1);
  check("on","off","on","off",-1);
  check("on","off","off","on",-1);
  check("nomatch","off","nomatch","off",-1);
  check("invalid","off","off","off",-1);
  puts("PASS joint config: explicit three-class union, valid independent singles, ambiguous/invalid modes rejected");
}
