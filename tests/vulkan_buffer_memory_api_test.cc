#include "../src/cuda-sim/memory.h"
#include "../src/gpgpu-sim/gpu-sim.h"
#include <array>
#include <cassert>
#include <iostream>
#include <thread>
#include <vector>

// Link the actual production memory.cc. Only the host-enable decision and an
// unused GPU debug callback are stubbed; every mapped/sparse memory API runs.
bool use_external_launcher=false;
namespace host_multi_sm_workers {
bool full_core_overlap_enabled() { return true; }
}
void gpgpu_sim::hit_watchpoint(unsigned,ptx_thread_info*,const ptx_instruction*) {
  assert(false && "No GPU watchpoint is expected in this host memory fixture");
}

int main() {
  memory_space_impl<32> memory("fixture",4);
  std::array<unsigned char,64> native,other,result;
  for (size_t i=0;i<native.size();++i)native[i]=static_cast<unsigned char>(i);
  other.fill(0x99);
  memory.bind_vulkan_buffer(native.data(),native.size(),reinterpret_cast<void*>(0x1000));
  memory.read(0x1003,40,result.data());
  for (size_t i=0;i<40;++i)assert(result[i]==native[i+3]);
  unsigned char value=0x6a;
  memory.write(0x1005,1,&value,NULL,NULL);assert(native[5]==value);
  assert(memory.read_vulkan_buffer(0x1000,64,result.data()) && result==native);
  assert(!memory.read_vulkan_buffer(0x1040,1,result.data()));
  assert(memory.read_vulkan_buffer(0x1040,0,NULL));
  assert(!memory.read_vulkan_buffer(0x1000,1,NULL));
  memory.bind_vulkan_buffer(other.data(),4,reinterpret_cast<void*>(0x1010));
  result.fill(0xa5);
  assert(!memory.read_vulkan_buffer(0x1008,24,result.data()));
  for (size_t i=0;i<8;++i)assert(result[i]==native[8+i]);
  for (size_t i=8;i<result.size();++i)assert(result[i]==0xa5);
  memory.bind_vulkan_buffer(native.data(),64,reinterpret_cast<void*>(0x1000));
  assert(memory.read_vulkan_buffer(0x1000,64,result.data()) && result==native);
  std::array<unsigned char,64> sparse;sparse.fill(0x37);
  assert(memory.ensure_simulator_backing(0x1000,64));
  memory.write_simulator_backing(0x1000,64,sparse.data());
  memory.read(0x1000,64,result.data());assert(result==sparse);
  memory.write(0x1005,1,&value,NULL,NULL);
  memory.read_simulator_backing(0x1005,1,result.data());assert(result[0]==value);
  assert(memory.read_vulkan_buffer(0x1000,64,result.data()) && result==native);
  // Whole-page release is atomic, rejects partial/duplicate/out-of-range
  // ownership, and leaves adjacent native mappings and sparse pages intact.
  assert(!memory.release_simulator_backing_pages(0x1001,32));
  assert(!memory.release_simulator_backing_pages(0x1000,63));
  assert(!memory.release_simulator_backing_pages(0x1000,96));
  assert(memory.release_simulator_backing_pages(0x1000,32));
  assert(!memory.release_simulator_backing_pages(0x1000,32));
  memory.read(0x1000,32,result.data());
  for (unsigned i=0;i<32;i++) assert(result[i]==native[i]);
  memory.read(0x1020,32,result.data());
  for (unsigned i=0;i<32;i++) assert(result[i]==sparse[i+32]);
  assert(memory.release_simulator_backing_pages(0x1020,32));
  use_external_launcher=true;
  memory.write(0x5000,64,sparse.data(),NULL,NULL);
  memory.read(0x5000,64,result.data());assert(result==sparse);
  use_external_launcher=false;
  std::array<unsigned char,32> fallback;fallback.fill(0x42);
  mem_addr_t direct=reinterpret_cast<mem_addr_t>(fallback.data());
  memory.read(direct,32,result.data());
  for (size_t i=0;i<32;++i)assert(result[i]==0x42);
  memory.write(direct+3,1,&value,NULL,NULL);assert(fallback[3]==value);
  std::vector<std::thread> threads;
  for (unsigned owner=0;owner<8;++owner)threads.emplace_back([&,owner] {
    std::array<unsigned char,64> bytes,copy;bytes.fill(static_cast<unsigned char>(owner));
    const mem_addr_t address=0x10000+owner*0x2000;
    for (unsigned round=0;round<1000;++round) {
      memory.bind_vulkan_buffer(bytes.data(),64,reinterpret_cast<void*>(address));
      unsigned char v=static_cast<unsigned char>(round);
      memory.write(address+5,1,&v,NULL,NULL);
      assert(memory.read_vulkan_buffer(address,64,copy.data()) && copy==bytes);
      memory.read(address,64,copy.data());assert(copy==bytes);
    }
  });
  for (auto &thread:threads)thread.join();
  std::cout<<"PASS production_memory_api native sparse standalone fallback"
              " concurrent_owners=8 transactions=8000\n";
}
