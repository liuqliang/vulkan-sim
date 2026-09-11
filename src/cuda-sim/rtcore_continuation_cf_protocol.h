#ifndef RTCORE_CONTINUATION_CF_PROTOCOL_H
#define RTCORE_CONTINUATION_CF_PROTOCOL_H

#include <cstdint>

namespace rtcore {
namespace continuation {

class CfControlPort;

// A finite, per-physical-warp model of the four continuation control-flow
// interface families.  It owns only auxiliary control; user registers, the
// semantic SIMT image and memory payloads remain in their named structures.
class CfProtocol {
 public:
  enum Mode { idle, user, save, restore, fault };
  enum Status { ok, waiting, busy, bad_state, invalid, bounds };
  enum MetaField {
    meta_entry_count,
    meta_saved_live_mask,
    meta_saved_call_mask,
    meta_valid_control_words,
    meta_frame_base_low,
    meta_frame_base_high,
    meta_frame_bytes,
    meta_pending_top,
    meta_continue_pc_low,
    meta_continue_pc_high
  };
  enum TransferDirection { no_transfer, control_read, control_write };

  static const uint32_t kWordsPerInstruction = 32;
  static const uint32_t kWordsPerControlCycle = 8;  // one 32B port
  static const uint32_t kAuxiliaryBudgetBytes = 64;

  struct BeginSave {
    uint64_t frame_base = 0;
    uint32_t frame_bytes = 0;
    uint32_t new_top = 0;
    uint64_t continue_pc = 0;
    uint32_t live_mask = 0;
    uint32_t call_mask = 0;
    uint32_t entry_count = 0;
    uint32_t record_bound = 0;
  };

  struct BeginRestore {
    uint64_t frame_base = 0;
    uint32_t frame_bytes = 0;
    uint32_t restored_top = 0;
    uint32_t live_mask = 0;
    uint32_t call_mask = 0;
    uint32_t entry_count = 0;
    uint32_t record_bound = 0;
  };

  CfProtocol() { clear(idle); }

  Mode mode() const { return mode_; }
  bool user_control_frozen() const { return mode_ == save; }
  bool helper_uses_all_lanes() const {
    return mode_ == save || mode_ == restore;
  }
  TransferDirection transfer_direction() const { return direction_; }
  uint32_t control_cursor() const { return control_cursor_; }
  uint32_t valid_control_words() const { return 4 + 6 * entry_count_; }
  uint32_t transfer_word_base() const { return control_cursor_; }
  uint32_t transfer_words_remaining() const {
    return transfer_words_remaining_;
  }
  uint64_t frame_base() const { return frame_base_; }
  uint32_t frame_bytes() const { return frame_bytes_; }
  uint32_t pending_top() const { return pending_top_; }
  uint64_t continue_pc() const { return continue_pc_; }
  uint32_t live_mask() const { return live_mask_; }
  uint32_t call_mask() const { return call_mask_; }
  uint32_t entry_count() const { return entry_count_; }

  Status activate_initial_user() {
    if (mode_ != idle) return bad_state;
    clear(user);
    return ok;
  }

  // A restored shader segment has resumed ordinary user execution but may
  // itself be only the logical callee of an older continuation frame.  Its
  // terminal handoff has no new frame payload to save; it simply relinquishes
  // this physical segment before the older frame is restored.
  Status release_user_return() {
    if (mode_ != user || direction_ != no_transfer) return bad_state;
    clear(idle);
    return ok;
  }

  Status begin_save(const BeginSave &input, bool operands_captured,
                    bool prior_work_drained) {
    if (mode_ != user) return bad_state;
    if (!save_input_valid(input)) return invalid;
    if (!operands_captured || !prior_work_drained) return waiting;
    clear(save);
    frame_base_ = input.frame_base;
    frame_bytes_ = input.frame_bytes;
    pending_top_ = input.new_top;
    continue_pc_ = input.continue_pc;
    live_mask_ = input.live_mask;
    call_mask_ = input.call_mask;
    entry_count_ = input.entry_count;
    return ok;
  }

  Status begin_restore(const BeginRestore &input, bool frame_checked) {
    if (mode_ != idle) return bad_state;
    if (!restore_input_valid(input)) return invalid;
    if (!frame_checked) return waiting;
    clear(restore);
    frame_base_ = input.frame_base;
    frame_bytes_ = input.frame_bytes;
    pending_top_ = input.restored_top;
    // RESTORE obtains these masks from words 1 and 2 of the subsequently
    // imported CONTROL image. Requiring them at BEGIN would create an
    // unmodelled side channel absent from the four-operation interface.
    live_mask_ = 0;
    call_mask_ = 0;
    entry_count_ = input.entry_count;
    return ok;
  }

  Status read_meta(MetaField field, uint32_t *value) const {
    if (mode_ != save || value == 0) return bad_state;
    switch (field) {
      case meta_entry_count:
        *value = entry_count_;
        return ok;
      case meta_saved_live_mask:
        *value = live_mask_;
        return ok;
      case meta_saved_call_mask:
        *value = call_mask_;
        return ok;
      case meta_valid_control_words:
        *value = valid_control_words();
        return ok;
      case meta_frame_base_low:
        *value = uint32_t(frame_base_);
        return ok;
      case meta_frame_base_high:
        *value = uint32_t(frame_base_ >> 32);
        return ok;
      case meta_frame_bytes:
        *value = frame_bytes_;
        return ok;
      case meta_pending_top:
        *value = pending_top_;
        return ok;
      case meta_continue_pc_low:
        *value = uint32_t(continue_pc_);
        return ok;
      case meta_continue_pc_high:
        *value = uint32_t(continue_pc_ >> 32);
        return ok;
    }
    return invalid;
  }

  Status start_control_read(uint32_t word_base) {
    if (mode_ != save) return bad_state;
    return start_control_transfer(control_read, word_base);
  }

  Status start_control_write(uint32_t word_base) {
    if (mode_ != restore) return bad_state;
    return start_control_transfer(control_write, word_base);
  }

  Status predicate_transfer_complete() {
    if (mode_ != save && mode_ != restore) return bad_state;
    predicate_complete_ = true;
    return ok;
  }

  bool save_image_complete() const {
    return mode_ == save && direction_ == no_transfer &&
           control_cursor_ == valid_control_words() && predicate_complete_;
  }

  // Submission owns the actual handoff.  This method only prevents the old
  // physical slot from returning to idle before publication and acceptance.
  Status release_after_accept(bool frame_published, bool receiver_accepted) {
    if (mode_ != save) return bad_state;
    if (!save_image_complete() || !frame_published || !receiver_accepted)
      return waiting;
    clear(idle);
    return ok;
  }

  // A continuation-style shader call may publish its caller frame without
  // transferring ownership to RT. The physical warp stays resident, but the
  // temporary all-lane save helper must relinquish control before the
  // ordinary callable instruction executes. The callable later returns to
  // this same segment, which begins a normal restore from idle.
  Status continue_in_place_after_save(bool frame_published) {
    if (mode_ != save) return bad_state;
    if (!save_image_complete() || !frame_published) return waiting;
    clear(idle);
    return ok;
  }

  Status resume(bool reload_complete, bool context_complete,
                bool top_commit_ready) {
    if (mode_ != restore) return bad_state;
    if (direction_ != no_transfer || control_cursor_ != valid_control_words() ||
        !predicate_complete_ || !reload_complete || !context_complete ||
        !top_commit_ready) {
      return waiting;
    }
    clear(user);
    return ok;
  }

  Status resume_in_place(bool reload_complete, bool context_complete,
                         bool top_commit_ready) {
    if (mode_ != restore) return bad_state;
    if (direction_ != no_transfer || control_cursor_ != valid_control_words() ||
        !predicate_complete_ || !reload_complete || !context_complete ||
        !top_commit_ready) {
      return waiting;
    }
    // The caller remains part of an ordinary nested shader-call chain.  Idle
    // here means there is no active CF transfer; a later save activates user
    // state from the still-resident SIMT/register context.
    clear(idle);
    return ok;
  }

  void fail() { clear(fault); }

 private:
  friend class CfControlPort;

  // Called only after the per-SM shared port grants this warp. A full 32-lane
  // CONTROL operation needs four grants and remains outstanding meanwhile.
  Status service_control_words() {
    if (direction_ == no_transfer) return bad_state;
    const uint32_t serviced = transfer_words_remaining_ < kWordsPerControlCycle
                                  ? transfer_words_remaining_
                                  : kWordsPerControlCycle;
    transfer_words_remaining_ -= serviced;
    if (transfer_words_remaining_ != 0) return waiting;
    control_cursor_ = transfer_word_end_;
    direction_ = no_transfer;
    transfer_word_end_ = 0;
    return ok;
  }

  static bool common_input_valid(uint64_t frame_base, uint32_t frame_bytes,
                                 uint32_t live_mask, uint32_t call_mask,
                                 uint32_t entry_count, uint32_t record_bound) {
    return frame_base != 0 && !(frame_base & 31) && frame_bytes >= 32 &&
           !(frame_bytes & 31) &&
           frame_base <= UINT64_MAX - (frame_bytes - 1) && live_mask &&
           call_mask && !(call_mask & ~live_mask) && entry_count &&
           entry_count <= record_bound && record_bound <= (UINT32_MAX - 4) / 6;
  }

  static bool save_input_valid(const BeginSave &input) {
    return common_input_valid(input.frame_base, input.frame_bytes,
                              input.live_mask, input.call_mask,
                              input.entry_count, input.record_bound) &&
           input.continue_pc != 0 && input.new_top >= input.frame_bytes &&
           !(input.new_top & 31);
  }

  static bool restore_input_valid(const BeginRestore &input) {
    return input.frame_base != 0 && !(input.frame_base & 31) &&
           input.frame_bytes >= 32 && !(input.frame_bytes & 31) &&
           input.frame_base <= UINT64_MAX - (input.frame_bytes - 1) &&
           input.entry_count && input.entry_count <= input.record_bound &&
           input.record_bound <= (UINT32_MAX - 4) / 6 &&
           !(input.restored_top & 31);
  }

  Status start_control_transfer(TransferDirection direction,
                                uint32_t word_base) {
    if (direction_ != no_transfer) return busy;
    if (word_base != control_cursor_ || word_base >= valid_control_words())
      return bounds;
    direction_ = direction;
    const uint32_t available = valid_control_words() - word_base;
    transfer_words_remaining_ =
        available < kWordsPerInstruction ? available : kWordsPerInstruction;
    transfer_word_end_ = word_base + transfer_words_remaining_;
    return ok;
  }

  void clear(Mode next) {
    mode_ = next;
    direction_ = no_transfer;
    frame_base_ = 0;
    continue_pc_ = 0;
    frame_bytes_ = 0;
    pending_top_ = 0;
    live_mask_ = 0;
    call_mask_ = 0;
    entry_count_ = 0;
    control_cursor_ = 0;
    transfer_word_end_ = 0;
    transfer_words_remaining_ = 0;
    predicate_complete_ = false;
  }

  Mode mode_;
  TransferDirection direction_;
  uint64_t frame_base_;
  uint64_t continue_pc_;
  uint32_t frame_bytes_;
  uint32_t pending_top_;
  uint32_t live_mask_;
  uint32_t call_mask_;
  uint32_t entry_count_;
  uint32_t control_cursor_;
  uint32_t transfer_word_end_;
  uint32_t transfer_words_remaining_;
  bool predicate_complete_;
};

static_assert(sizeof(CfProtocol) <= CfProtocol::kAuxiliaryBudgetBytes,
              "continuation CF auxiliary state exceeds the 64B budget");

// One instance belongs to one SM. Reads and writes use the same grant, so at
// most one 32B control-storage access is serviced in a Simulator cycle.
class CfControlPort {
 public:
  CfControlPort() : seen_cycle_(false), last_cycle_(0) {}

  CfProtocol::Status service(uint64_t cycle, CfProtocol *protocol) {
    if (protocol == 0 ||
        protocol->transfer_direction() == CfProtocol::no_transfer) {
      return CfProtocol::bad_state;
    }
    if (seen_cycle_ && cycle <= last_cycle_) {
      return cycle == last_cycle_ ? CfProtocol::busy : CfProtocol::invalid;
    }
    seen_cycle_ = true;
    last_cycle_ = cycle;
    return protocol->service_control_words();
  }

 private:
  bool seen_cycle_;
  uint64_t last_cycle_;
};

}  // namespace continuation
}  // namespace rtcore

#endif
