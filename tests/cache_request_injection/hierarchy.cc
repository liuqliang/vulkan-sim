// Test-only external traffic driver; no shader/kernel or production hook.
#define CACHE_INJECTION_NO_MAIN
#include "icnt_wrapper.h"
#include "l2cache.h"
#include "probe.cc"

class hierarchy_gpu : public gpgpu_sim {
 public:
  hierarchy_gpu(const gpgpu_sim_config &cfg, gpgpu_context *ctx)
      : gpgpu_sim(cfg, ctx) {
    gpu_sim_cycle = gpu_tot_sim_cycle = 0;
    icnt_init();
  }
  void createSIMTCluster() override {}  // This experiment has no executing SM.
  memory_partition_unit *partition(unsigned i) {
    return m_memory_partition_unit[i];
  }
  memory_sub_partition *sub(unsigned i) { return m_memory_sub_partition[i]; }
};

struct hierarchy_case : test_case {
  hierarchy_gpu &gpu;
  unsigned sent = 0, returned = 0, ingress_stalls = 0, egress_stalls = 0;
  uint64_t reply_hold_until = 0;
  mem_fetch *pending_response = nullptr;
  uint64_t settle_until = 0, last_completion = 0, last_dram_commands = 0;
  uint64_t latency_sum = 0, latency_max = 0;
  unsigned long long max_noc_horizon = 0;
  hierarchy_case(gpgpu_context &ctx, memory_config &mem, hierarchy_gpu &g,
                 std::vector<request> r, bool verbose)
      : test_case(ctx, mem, std::move(r), 0, verbose), gpu(g) {
    if (const char *hold = std::getenv("CACHE_HIERARCHY_REPLY_HOLD_UNTIL")) {
      reply_hold_until = number(hold);
      if (reply_hold_until > 10000)
        throw std::runtime_error("reply hold must be <=10000");
    }
  }
  bool full(unsigned size, bool write) const override {
    return !icnt_has_buffer(0, write ? size : 8);
  }
  void push(mem_fetch *mf) override {
    ++sent;
    (mf->get_is_write() ? lower_writes : lower_reads)++;
    mf->set_status(IN_ICNT_TO_MEM, now);
    icnt_push(0, 1 + mf->get_sub_partition_id(), mf,
              mf->get_is_write() ? mf->size() : mf->get_ctrl_size());
  }
  // busy() tracks external partition requests, not every internal writeback.
  // Keep a bounded settling tail as well; this is not a general all-queue
  // quiescence API. Resident dirty cache lines need not be flushed.
  bool lower_busy() const override {
    if (now < settle_until || pending_response || icnt_busy()) return true;
    for (unsigned p = 0; p < mem.m_n_mem; ++p)
      if (gpu.partition(p)->busy()) return true;
    return false;
  }
  void finish(mem_fetch *mf) override {
    test_case::finish(mf);
    settle_until = now + 1024;
    last_completion = now;
    const auto latency = now - requests.at(ids.at(mf)).arrival;
    latency_sum += latency;
    latency_max = std::max(latency_max, latency);
  }
  void lower_cycle() override {
    gpu.gpu_sim_cycle = now;
    // Same stage ordering as gpu-sim.cc with all clock domains at 1:1.
    if (now >= reply_hold_until && !pending_response)
      pending_response = static_cast<mem_fetch *>(icnt_pop(0));
    if (pending_response &&
        (pending_response->get_is_write() || cache->fill_port_free())) {
      auto *mf = pending_response;
      pending_response = nullptr;
      ++returned;
      assert(ids.count(mf));
      if (mf->get_is_write())
        finish(mf);
      else
        cache->fill(mf, now);
    }
    for (unsigned i = 0; i < mem.m_n_mem_sub_partition; ++i) {
      auto *sub = gpu.sub(i);
      auto *mf = sub->top();
      if (!mf) continue;
      const unsigned size =
          mf->get_is_write() ? mf->get_ctrl_size() : mf->size();
      if (icnt_has_buffer(1 + i, size)) {
        mf->set_return_timestamp(now);
        mf->set_status(IN_ICNT_TO_SHADER, now);
        icnt_push(1 + i, 0, mf, size);
        assert(sub->pop() == mf);
      } else
        ++egress_stalls;
    }
    for (unsigned p = 0; p < mem.m_n_mem; ++p) gpu.partition(p)->dram_cycle();
    for (unsigned i = 0; i < mem.m_n_mem_sub_partition; ++i) {
      auto *sub = gpu.sub(i);
      if (!sub->full(SECTOR_CHUNCK_SIZE))
        sub->push(static_cast<mem_fetch *>(icnt_pop(1 + i)), now);
      else
        ++ingress_stalls;
      sub->cache_cycle(now);
      const auto deadline = sub->noc_busy_until();
      if (deadline > now) {
        assert(sub->busy());
        max_noc_horizon = std::max(max_noc_horizon, deadline - now);
      }
    }
    // Existing power API omits the separate L2-WB command counter; include
    // admissions here and report the full native DRAM counters below.
    uint64_t commands = 0;
    for (unsigned p = 0; p < mem.m_n_mem; ++p) {
      unsigned c, a, n, ac, pr, r, w, q;
      gpu.partition(p)->set_dram_power_stats(c, a, n, ac, pr, r, w, q);
      commands += ac + pr + r + w + q;
    }
    if (commands != last_dram_commands) settle_until = now + 1024;
    last_dram_commands = commands;
    icnt_transfer();
    cache->cycle();
  }
  void report() {
    assert(sent == returned && !lower_busy());
    cache_stats l2;
    unsigned act = 0, pre = 0, rd = 0, wr = 0, req = 0;
    for (unsigned i = 0; i < mem.m_n_mem_sub_partition; ++i) {
      assert(gpu.sub(i)->noc_busy_until() == 0);
      gpu.sub(i)->accumulate_L2cache_stats(l2);
    }
    for (unsigned p = 0; p < mem.m_n_mem; ++p) {
      unsigned c, a, n, ac, pr, r, w, q;
      gpu.partition(p)->set_dram_power_stats(c, a, n, ac, pr, r, w, q);
      gpu.partition(p)->print(stdout);
      act += ac;
      pre += pr;
      rd += r;
      wr += w;
      req += q;
    }
    std::cout << "HIERARCHY sent=" << sent << " returned=" << returned
              << " l2_read_hit=" << l2(GLOBAL_ACC_R, HIT, false)
              << " l2_read_miss=" << l2(GLOBAL_ACC_R, MISS, false)
              << " l2_sector_miss=" << l2(GLOBAL_ACC_R, SECTOR_MISS, false)
              << " dram_act=" << act << " dram_pre=" << pre << " dram_rd=" << rd
              << " dram_nonwb_wr=" << wr << " dram_req=" << req
              << " ingress_stalls=" << ingress_stalls
              << " egress_stalls=" << egress_stalls
              << " max_noc_horizon=" << max_noc_horizon
              << " mean_arrival_to_complete="
              << double(latency_sum) / requests.size()
              << " max_arrival_to_complete=" << latency_max
              << " last_completion=" << last_completion
              << " external_drained=1 settle_guard=1024\n";
  }
};
int main(int argc, char **argv) {
  try {
    if (argc != 2) throw std::runtime_error("usage: run_hierarchy.sh [trace]");
    setenv("VULKAN_SIM_SHARED_L1_BANK_INGRESS", "1", 1);
    gpgpu_context &ctx = *GPGPU_Context();
    gpgpu_sim_config cfg(&ctx);
    auto options = option_parser_create();
    ctx.func_sim->ptx_opcocde_latency_options(options);
    cfg.reg_options(options);
    icnt_reg_options(options);
    option_parser_delimited_string(
        options,
        "-gpgpu_ptx_inst_debug_file /dev/null "
        "-network_mode 2 -icnt_in_buffer_limit 4 -icnt_out_buffer_limit 4 "
        "-gpgpu_n_clusters 1 -gpgpu_n_cores_per_cluster 1 -gpgpu_n_mem 1 "
        "-gpgpu_n_sub_partition_per_mchannel 1 "
        "-gpgpu_cache:il1 N:4:128:4,L:R:f:N:L,A:2:32,4:0,32 "
        "-gpgpu_tex_cache:l1 N:8:128:5,L:R:m:N:L,F:128:4,128:2 "
        "-gpgpu_const_cache:l1 N:64:64:2,L:R:f:N:L,A:2:32,4:0,32 "
        "-gpgpu_rt_cache:l1 N:64:64:2,L:R:f:N:L,A:2:32,4:0,32 "
        "-gpgpu_cache:dl2 S:4:128:4,L:B:m:L:L,A:8:4,4:0,32 "
        "-gpgpu_cache:dl2_texture_only 0 -gpgpu_simple_dram_model 0 "
        "-gpgpu_frfcfs_dram_sched_queue_size 8 -gpgpu_dram_return_queue_size 4 "
        "-gpgpu_dram_partition_queues 4:4:4:4 -gpgpu_l2_rop_latency 1 "
        "-gpgpu_noc_read_return_latency 0 "
        "-dram_latency 20 -gpgpu_clock_domains 500:500:500:500",
        " ");
    // Timing knobs belong to this fixture, never production defaults.
    if (std::getenv("CACHE_HIERARCHY_NOC")) {
      option_parser_delimited_string(options,
          "-gpgpu_noc_request_latency 1 -gpgpu_noc_read_return_latency 17", " ");
    }
    if (const char *lat = std::getenv("CACHE_HIERARCHY_DRAM_LATENCY")) {
      const auto value = number(lat);
      if (value > 1000) throw std::runtime_error("DRAM latency must be <=1000");
      const auto option = std::string("-dram_latency ") + std::to_string(value);
      option_parser_delimited_string(options, option.c_str(), " ");
    }
    if (const char *bypass = std::getenv("CACHE_HIERARCHY_L2_BYPASS")) {
      const auto value = number(bypass);
      if (value > 1) throw std::runtime_error("L2 bypass must be 0 or 1");
      if (value)
        option_parser_delimited_string(options,
                                       "-gpgpu_cache:dl2_texture_only 1", " ");
    }
    cfg.init();
    hierarchy_gpu gpu(cfg, &ctx);
    ctx.the_gpgpusim->g_the_gpu = &gpu;
    ctx.the_gpgpusim->g_the_gpu_config = &cfg;
    hierarchy_case t(ctx, const_cast<memory_config &>(*gpu.getMemoryConfig()),
                     gpu, load(argv[1]), true);
    t.run("real-hierarchy");
    t.report();
    option_parser_destroy(options);
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
