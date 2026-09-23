#include "rtcore_v05_rtl_calibration.h"
#include <cassert>
#include <cstdio>
namespace n=rtcore::v05::node_timing;
namespace c=rtcore::v05::complex_stack_timing;
namespace r=rtcore::v05::rtl_calibration;
int main() {
 unsetenv("VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION");
 auto nc=n::candidate_profile_config();auto old=nc;r::apply(nc);
 assert(!memcmp(&nc,&old,sizeof(nc)));
 auto cc=c::production_config();assert(cc.latency==2&&cc.pipeline_capacity==1&&!cc.rtl_operation_timing);
 setenv("VULKAN_SIM_RTCORE_V05_RTL_COMPUTE_CALIBRATION","1",1);
 r::apply(nc);assert(nc.node_latency==50&&nc.node_initiation_interval==18&&nc.operation_credit_capacity==3&&nc.return_restore_latency==1);
 n::state_v0 ns={};assert(n::initialize(&ns,nc)==n::kStatusOk);
 ns.node_pipeline[0].valid=1;ns.node_pipeline[1].valid=1;ns.result_commits[0].valid=1;
 uint8_t unit=0;assert(n::occupied_operation_credits(ns)==3);
 assert(!n::reserve_private139_input(&ns,99,1,10,&unit));
 ns.node_pipeline[1].valid=0;
 assert(n::reserve_private139_input(&ns,99,1,10,&unit));
 assert(n::occupied_operation_credits(ns)==3); // Input/result reservation counts once.
 auto pc=rtcore::v05::primitive_timing::candidate_profile_config();r::apply(pc);
 rtcore::v05::primitive_timing::state_v0 ps={};
 assert(rtcore::v05::primitive_timing::initialize(&ps,pc)==rtcore::v05::primitive_timing::kStatusOk);
 assert(pc.primitive_first_batch_latency==63&&pc.primitive_initiation_interval==65&&pc.pipeline_capacity==1&&pc.elastic_pipeline==1);
 auto ic=rtcore::v05::instance_timing::candidate_profile_config();r::apply(ic);
 rtcore::v05::instance_timing::state_v0 is={};
 assert(rtcore::v05::instance_timing::initialize(&is,ic)==rtcore::v05::instance_timing::kStatusOk);
 assert(ic.instance_latency==38&&ic.instance_initiation_interval==39&&ic.pipeline_capacity==1);
 r::apply(cc);c::state_v1 cs={};assert(c::initialize(&cs,cc)==c::kStatusOk);
 for(unsigned i=1;i<=6;i++)assert(c::reserve_operation(&cs,i,c::kOperationNodeMultiChild,true,0)==c::kStatusOk);
 c::cycle_result_v1 out={};
 for(unsigned t=0;t<4;t++){
  assert(c::service_cycle(&cs,t,&out)==c::kStatusOk);assert(out.issued_count==1);assert(out.issued[0].result_ready_cycle==t+3);
 }
 assert(c::service_cycle(&cs,4,&out)==c::kStatusOk&&out.issued_count==0);
 assert(c::active_pipeline_count(cs)==4); // Matured blocked results retain credit.
 assert(c::accept_result(&cs,1)==c::kStatusOk);
 assert(c::service_cycle(&cs,5,&out)==c::kStatusOk&&out.issued_count==1);
 assert(c::initialize(&cs,cc)==c::kStatusOk);
 assert(c::reserve_operation(&cs,1,c::kOperationInstanceEnter,true,0)==c::kStatusOk);
 assert(c::reserve_operation(&cs,2,c::kOperationInstanceEnter,true,0)==c::kStatusOk);
 assert(c::service_cycle(&cs,0,&out)==c::kStatusOk&&out.issued_count==1&&out.issued[0].result_ready_cycle==1);
 assert(c::service_cycle(&cs,1,&out)==c::kStatusOk&&out.issued_count==0);
 assert(c::service_cycle(&cs,2,&out)==c::kStatusOk&&out.issued_count==0);
 assert(c::accept_result(&cs,1)==c::kStatusOk);
 assert(c::service_cycle(&cs,3,&out)==c::kStatusOk&&out.issued_count==1);
 puts("RTL compute profile PASS: defaults, Node credits, Primitive/Instance configs, Node-stack3/1 capacity4, non-node1/2 and blocked-result credits");
}
