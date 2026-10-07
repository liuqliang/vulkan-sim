#include "../../src/gpgpu-sim/gpu-sim.h"
#include "../../src/gpgpu-sim/dram_sched.h"
#include <limits.h>
#include <new>
#include <string.h>
#include <string>
#include <type_traits>

// This exercises the actual linked dram_t::cycle, not an imitation of its logic.
struct host_dram_quiet_test {
  typedef std::vector<unsigned long long> snapshot;
  static std::string printed(dram_t &d) {
    FILE *file = tmpfile();
    assert(file);
    d.print(file);  // Public stats read must materialize lazy bank idle counts.
    rewind(file);
    std::string result;
    char buffer[1024];
    size_t count;
    while ((count = fread(buffer, 1, sizeof(buffer), file))) result.append(buffer, count);
    assert(!ferror(file));
    assert(fclose(file) == 0);
    return result;
  }
  static snapshot read(dram_t &d) {
    d.host_quiet_flush_bank_idle();
    snapshot v;
#define SAVE(x) v.push_back(d.x)
    SAVE(RRDc); SAVE(CCDc); SAVE(RTWc); SAVE(WTRc); SAVE(rw); SAVE(prio);
    SAVE(n_cmd); SAVE(n_activity); SAVE(n_nop); SAVE(n_act); SAVE(n_pre);
    SAVE(n_ref); SAVE(n_rd); SAVE(n_rd_L2_A); SAVE(n_wr); SAVE(n_wr_WB); SAVE(n_req);
    SAVE(max_mrqs_temp); SAVE(bwutil); SAVE(max_mrqs); SAVE(ave_mrqs);
    SAVE(wasted_bw_row); SAVE(wasted_bw_col); SAVE(util_bw); SAVE(idle_bw);
    SAVE(RCDc_limit); SAVE(CCDLc_limit); SAVE(CCDLc_limit_alone); SAVE(CCDc_limit);
    SAVE(WTRc_limit); SAVE(WTRc_limit_alone); SAVE(RCDWRc_limit); SAVE(RTWc_limit);
    SAVE(RTWc_limit_alone); SAVE(rwq_limit); SAVE(access_num); SAVE(read_num); SAVE(write_num);
    SAVE(hits_num); SAVE(hits_read_num); SAVE(hits_write_num); SAVE(banks_1time);
    SAVE(banks_acess_total); SAVE(banks_acess_total_after); SAVE(banks_time_rw);
    SAVE(banks_access_rw_total); SAVE(banks_time_ready); SAVE(banks_access_ready_total);
    SAVE(bkgrp_parallsim_rw); SAVE(issued_two); SAVE(issued_total); SAVE(issued_total_row);
    SAVE(issued_total_col); SAVE(last_n_cmd); SAVE(last_n_activity); SAVE(last_bwutil);
    SAVE(n_cmd_partial); SAVE(n_activity_partial); SAVE(n_nop_partial); SAVE(n_act_partial);
    SAVE(n_pre_partial); SAVE(n_req_partial); SAVE(ave_mrqs_partial); SAVE(bwutil_partial);
#undef SAVE
    uint64_t ratio;
    memcpy(&ratio, &d.write_to_read_ratio_blp_rw_average, sizeof(ratio));
    v.push_back(ratio);
    for (unsigned b = 0; b < d.m_config->nbk; ++b) {
      const bank_t &k = *d.bk[b];
      const unsigned values[] = {k.RCDc,k.RCDWRc,k.RASc,k.RPc,k.RCc,k.WTPc,k.RTPc,
        k.rw,k.state,k.curr_row,k.n_access,k.n_writes,k.n_idle,k.bkgrpindex};
      v.insert(v.end(), values, values + sizeof(values)/sizeof(values[0]));
      assert(k.mrq == NULL);
    }
    for (unsigned g = 0; g < d.m_config->nbkgrp; ++g) {
      v.push_back(d.bkgrp[g]->CCDLc); v.push_back(d.bkgrp[g]->RTPLc);
    }
    for (unsigned b = 0; b < 10; ++b) {
      v.push_back(d.dram_util_bins[b]); v.push_back(d.dram_eff_bins[b]);
    }
#define QUEUE(q) v.push_back(d.q->get_length()); v.push_back(d.q->get_n_element()); \
    v.push_back(d.q->get_max_len()); v.push_back(d.q->has_payload());
    QUEUE(rwq); QUEUE(mrqq); QUEUE(returnq);
#undef QUEUE
    if (d.m_frfcfs_scheduler) {
      v.push_back(d.m_frfcfs_scheduler->num_pending());
      v.push_back(d.m_frfcfs_scheduler->num_write_pending());
    }
    unsigned cmd, activity, nop, act, pre, rd, wr, req;
    d.set_dram_power_stats(cmd,activity,nop,act,pre,rd,wr,req);
    const unsigned power[] = {cmd,activity,nop,act,pre,rd,wr,req};
    v.insert(v.end(), power, power+8);
    return v;
  }
  static void timers(dram_t &d, unsigned timer) {
    if (d.m_host_quiet) d.m_host_quiet->ready = false;
    unsigned *global[] = {&d.RRDc,&d.CCDc,&d.RTWc,&d.WTRc};
    if (timer < 4) { *global[timer] = 5; return; }
    unsigned b = (timer*3) % d.m_config->nbk;
    unsigned *bank[] = {&d.bk[b]->RCDc,&d.bk[b]->RCDWRc,&d.bk[b]->RASc,
      &d.bk[b]->RPc,&d.bk[b]->RCc,&d.bk[b]->WTPc,&d.bk[b]->RTPc};
    if (timer < 11) { *bank[timer-4] = 5; return; }
    unsigned g = timer % d.m_config->nbkgrp;
    *(timer == 11 ? &d.bkgrp[g]->CCDLc : &d.bkgrp[g]->RTPLc) = 5;
  }
  static void run(memory_config &config, host_dram_quiet::mode mode) {
    // The baseline constructor leaves some legacy stats uninitialized. Equal
    // zeroed backing here makes their initial state defined for this test only.
    std::aligned_storage<sizeof(dram_t), alignof(dram_t)>::type a = {}, b = {};
    dram_t &base = *new (&a) dram_t(0,&config,NULL,NULL,NULL);
    dram_t &fast = *new (&b) dram_t(0,&config,NULL,NULL,NULL);
    base.n_ref = fast.n_ref = 0;
    base.banks_time_rw = fast.banks_time_rw = 0;
    base.banks_access_rw_total = fast.banks_access_rw_total = 0;
    delete base.m_host_quiet; base.m_host_quiet = NULL;
    fast.m_host_quiet->behavior = mode;
    fast.m_host_quiet->check = true;
    assert(read(base) == read(fast));
    for (unsigned tick = 0; tick < 1000; ++tick) { base.cycle(); fast.cycle(); }
    assert(printed(base) == printed(fast));
    assert(read(base) == read(fast));
    for (unsigned timer = 0; timer < 13; ++timer) {
      timers(base,timer); timers(fast,timer);
      for (unsigned tick = 0; tick < 10; ++tick) {
        base.cycle(); fast.cycle(); assert(read(base) == read(fast));
      }
    }
    for (unsigned bank = 0; bank < config.nbk; ++bank) {
      base.bk[bank]->state = fast.bk[bank]->state = BANK_ACTIVE;
      base.bk[bank]->curr_row = fast.bk[bank]->curr_row = bank + 123;
      base.bk[bank]->n_idle = fast.bk[bank]->n_idle = UINT_MAX - 2;
    }
    base.n_cmd_partial = fast.n_cmd_partial = 0;
    base.n_nop_partial = fast.n_nop_partial = 0;
    const unsigned long long previous_activity = fast.n_activity;
    for (unsigned tick = 0; tick < 100; ++tick) {
      base.cycle(); fast.cycle();
      if (tick == 49) assert(printed(base) == printed(fast));
    }
    assert(read(base) == read(fast));
    assert(fast.n_activity == previous_activity && fast.bk[0]->n_idle == 97);
    fast.host_quiet_report(stdout);
    assert(fast.m_host_quiet->fast == (mode == host_dram_quiet::on ? fast.m_host_quiet->eligible : 0));
  }
  static void negative(memory_config &config, const char *name) {
    std::aligned_storage<sizeof(dram_t), alignof(dram_t)>::type space = {};
    dram_t &d = *new (&space) dram_t(0,&config,NULL,NULL,NULL);
    if (!strcmp(name,"bad-timer")) d.bk[config.nbk-1]->RTPc = 1;
    else if (!strcmp(name,"bad-payload")) d.rwq->push(reinterpret_cast<dram_req_t*>(0x1230));
    else if (!strcmp(name,"bad-return")) d.returnq->push(reinterpret_cast<mem_fetch*>(0x1230));
    else abort();
    d.cycle();
    abort();  // successful return is a failed negative control
  }
};

int main(int argc, char **argv) {
  // Only fields read by the empty/timer-only production paths are needed.
  std::aligned_storage<sizeof(memory_config), alignof(memory_config)>::type storage = {};
  memory_config &config = *new (&storage) memory_config(NULL);
  config.nbk = 16; config.nbkgrp = 4; config.bk_tag_length = 2;
  config.CL = 7; config.WL = 3; config.scheduler_type = DRAM_FRFCFS;
  config.simple_dram_model = false;
  config.seperate_write_queue_enabled = false;
  config.gpgpu_memlatency_stat = false;
  config.gpgpu_frfcfs_dram_sched_queue_size = 32;
  config.gpgpu_dram_return_queue_size = 8;
  config.dram_bnkgrp_indexing_policy = HIGHER_BITS;
  if (argc == 2 && (!strcmp(argv[1],"gate") ||
                   !strcmp(argv[1],"unsupported-simple") ||
                   !strcmp(argv[1],"unsupported-write"))) {
    config.simple_dram_model = !strcmp(argv[1],"unsupported-simple");
    config.seperate_write_queue_enabled = !strcmp(argv[1],"unsupported-write");
    dram_t d(0,&config,NULL,NULL,NULL);
    return 0;
  }
  if (argc == 2) {
    host_dram_quiet_test::negative(config,argv[1]); return 1;
  }
  for (unsigned scheduler = 0; scheduler < 2; ++scheduler)
    for (unsigned dual = 0; dual < 2; ++dual)
      for (unsigned cl : {0u,1u,7u})
        for (unsigned index = 0; index < 2; ++index)
          for (host_dram_quiet::mode mode : {host_dram_quiet::on,host_dram_quiet::shadow}) {
            config.scheduler_type = scheduler ? DRAM_FRFCFS : DRAM_FIFO;
            config.dual_bus_interface = dual;
            config.CL = cl;
            config.dram_bnkgrp_indexing_policy = index ? LOWER_BITS : HIGHER_BITS;
            host_dram_quiet_test::run(config,mode);
          }
  printf("native dram differential: 48 configurations pass\n");
}
