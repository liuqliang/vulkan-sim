#ifndef VULKAN_SIM_NAK_ISSUE_H
#define VULKAN_SIM_NAK_ISSUE_H

#include "../abstract_hardware_model.h"
#include <memory>

class function_info;
class symbol_table;
class ptx_thread_info;
class nak_issue_frontend {
 public:
  // Separate simulated code address space from assembled PTX and data.
  static constexpr unsigned base = 0x08000000;
  static bool enabled();
  static bool is_rt_entry(function_info *entry);
  explicit nak_issue_frontend(const core_config *config, unsigned warps);
  ~nak_issue_frontend();
  void bind(function_info *entry, bool core_idle);
  address_type fetch_address(address_type pc) const;
  static void register_stage(function_info *entry, symbol_table *symbols, const std::string &path);
  address_type entry_pc() const;
  unsigned functional_pc(unsigned pc) const;
  unsigned timing_pc(unsigned pc) const;
  void launch(unsigned wid, unsigned kernel_id);
  const warp_inst_t *fetch(address_type pc) const;
  bool ready(unsigned wid, address_type pc, unsigned long long cycle, bool stores_done,
             const active_mask_t *mask = nullptr) const;
  void execute(warp_inst_t &inst, ptx_thread_info **lanes, simt_stack &stack,
               unsigned sid, unsigned long long cycle);
  void collected(const warp_inst_t &inst, unsigned long long cycle);
  void complete(const warp_inst_t &inst, unsigned long long cycle);

 private:
  struct state;
  std::unique_ptr<state> data;
};
#endif
