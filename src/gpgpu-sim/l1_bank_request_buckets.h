#ifndef L1_BANK_REQUEST_BUCKETS_H
#define L1_BANK_REQUEST_BUCKETS_H

#include <cassert>
#include <cstddef>
#include <deque>
#include <list>
#include <vector>

// Software scheduling index, not a new hardware capacity model. The original
// instruction retains its accesses (including origin/masks) until acceptance.
// While bound, only this index may remove accesses from that instruction.
template <typename Access>
class l1_bank_request_buckets {
 public:
  typedef std::list<Access> access_list;
  typedef typename access_list::iterator iterator;

  l1_bank_request_buckets() : pending_(NULL), owner_(0), remaining_(0) {}
  l1_bank_request_buckets(const l1_bank_request_buckets &) = delete;
  l1_bank_request_buckets &operator=(const l1_bank_request_buckets &) = delete;

  template <typename BankFor>
  void bind(access_list &pending, unsigned owner, unsigned banks,
            BankFor bank_for) {
    assert(banks != 0);
    if (pending_ != NULL) {
      assert(pending_ == &pending && owner_ == owner);
      assert(buckets_.size() == banks && remaining_ == pending.size());
      return;
    }
    buckets_.clear();
    buckets_.resize(banks);
    pending_ = &pending;
    owner_ = owner;
    remaining_ = pending.size();
    // accessq_back() is the legacy issue head: preserve that order per bank.
    for (iterator it = pending.end(); it != pending.begin();) {
      --it;
      const unsigned bank = bank_for(*it);
      assert(bank < banks);
      buckets_[bank].push_back(it);
    }
  }

  // Try each bank head once; a rejected head never blocks another bank.
  // Acceptance transfers the existing access's responsibility downstream.
  template <typename Accept>
  unsigned issue(Accept accept) {
    assert(pending_ != NULL && remaining_ == pending_->size());
    unsigned issued = 0;
    for (unsigned bank = 0; bank < buckets_.size(); ++bank) {
      if (buckets_[bank].empty()) continue;
      const iterator it = buckets_[bank].front();
      if (!accept(bank, static_cast<const Access &>(*it))) continue;
      buckets_[bank].pop_front();
      pending_->erase(it);
      --remaining_;
      ++issued;
    }
    if (remaining_ == 0) pending_ = NULL;
    return issued;
  }

 private:
  access_list *pending_;
  unsigned owner_;  // Simulator lifetime check, not a hardware request tag.
  unsigned remaining_;
  std::vector<std::deque<iterator> > buckets_;
};

#endif
