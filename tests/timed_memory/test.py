#!/usr/bin/env python3
"""Byte snapshot ordering and actual production destination-frame capture."""
import pathlib,subprocess,tempfile
R=pathlib.Path(__file__).resolve().parents[2]
s=(R/'src/cuda-sim/instructions.cc').read_text()
a=s.index('std::function<void(const ptx_reg_t&)> ptx_thread_info::capture_register_writer(')
b=s.index('void ptx_thread_info::print_reg_thread',a)
source='''#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <list>
#include <map>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
struct ptx_reg_t {unsigned long long u64;};
struct symbol {std::string text;const std::string &name()const{return text;}};
using reg_map_t=std::map<const symbol*,ptx_reg_t>;
struct ptx_thread_info {
 std::list<reg_map_t> m_regs;
 std::function<void(const ptx_reg_t&)> capture_register_writer(const symbol*);
};
'''+s[a:b]+'''
int main(){
 symbol dst{"r"},discard{"_"};ptx_thread_info thread;
 thread.m_regs.emplace_back();thread.m_regs.back()[&dst]={7};
 auto write=thread.capture_register_writer(&dst);
 auto ignore=thread.capture_register_writer(&discard);
 thread.m_regs.emplace_back();thread.m_regs.back()[&dst]={99};
 write({42});ignore({12});
 assert(thread.m_regs.front().at(&dst).u64==42);
 assert(thread.m_regs.back().at(&dst).u64==99);
 assert(!thread.m_regs.front().count(&discard));
 auto dead=thread.capture_register_writer(&dst);thread.m_regs.pop_back();
 pid_t pid=fork();assert(pid>=0);
 if(!pid){dead({123});_exit(0);}
 int status=0;waitpid(pid,&status,0);assert(WIFSIGNALED(status)&&WTERMSIG(status)==SIGABRT);
 puts("destination frame capture and retired-frame rejection: PASS");
}
'''
with tempfile.TemporaryDirectory(prefix='timed-memory-test-') as tmp:
 tmp=pathlib.Path(tmp);(tmp/'frame.cc').write_text(source)
 for name,src in [('effects',R/'tests/timed_memory/effects.cc'),('frame',tmp/'frame.cc')]:
  subprocess.run(['g++','-std=c++14','-Wall','-Wextra','-fsanitize=address,undefined','-fno-pie','-no-pie','-I'+str(R/'src'),str(src),'-o',str(tmp/name)],check=True)
  subprocess.run([str(tmp/name)],check=True,cwd=tmp)
