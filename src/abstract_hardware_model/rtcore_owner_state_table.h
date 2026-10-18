#ifndef RTCORE_OWNER_STATE_TABLE_H
#define RTCORE_OWNER_STATE_TABLE_H

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <new>
#include <utility>
#include <stdexcept>

static const unsigned kRtcoreOwnerStateCapacity = 256;

// Fixed-shape storage for Simulator state owned by one hardware SM.  The
// active bit preserves the old std::map absence/lifecycle contract without
// allowing worker threads to mutate a shared tree structure.
template <typename T, unsigned Capacity>
class rtcore_owner_state_table {
 private:
  typedef std::pair<unsigned, T> entry_type;
  struct entry_deleter {
    void operator()(entry_type *entry) const {
      entry->~entry_type();
      std::free(entry);
    }
  };
  struct slot {
    slot() : active(false), entry() {}

    bool active;
    // The fixed index is host bookkeeping, not a requirement to eagerly
    // construct every model state for every possible owner/profile.
    std::unique_ptr<entry_type, entry_deleter> entry;
  };

 public:
  typedef unsigned key_type;
  typedef T mapped_type;
  typedef std::pair<unsigned, T> value_type;
  typedef std::size_t size_type;

  class const_iterator;

  class iterator {
   public:
    typedef std::forward_iterator_tag iterator_category;
    typedef std::pair<unsigned, T> value_type;
    typedef std::ptrdiff_t difference_type;
    typedef value_type *pointer;
    typedef value_type &reference;

    iterator() : table_(NULL), index_(Capacity) {}

    reference operator*() const { return *table_->slots_[index_].entry; }
    pointer operator->() const { return table_->slots_[index_].entry.get(); }
    iterator &operator++() {
      ++index_;
      skip_inactive();
      return *this;
    }
    iterator operator++(int) {
      iterator old = *this;
      ++(*this);
      return old;
    }
    bool operator==(const iterator &other) const {
      return table_ == other.table_ && index_ == other.index_;
    }
    bool operator!=(const iterator &other) const { return !(*this == other); }

   private:
    friend class rtcore_owner_state_table<T, Capacity>;
    friend class const_iterator;
    iterator(rtcore_owner_state_table *table, unsigned index,
             bool advance_to_active)
        : table_(table), index_(index) {
      if (advance_to_active) skip_inactive();
    }
    void skip_inactive() {
      while (index_ < Capacity && !table_->slots_[index_].active) ++index_;
    }

    rtcore_owner_state_table *table_;
    unsigned index_;
  };

  class const_iterator {
   public:
    typedef std::forward_iterator_tag iterator_category;
    typedef std::pair<unsigned, T> value_type;
    typedef std::ptrdiff_t difference_type;
    typedef const value_type *pointer;
    typedef const value_type &reference;

    const_iterator() : table_(NULL), index_(Capacity) {}
    const_iterator(const iterator &other)
        : table_(other.table_), index_(other.index_) {}

    reference operator*() const { return *table_->slots_[index_].entry; }
    pointer operator->() const { return table_->slots_[index_].entry.get(); }
    const_iterator &operator++() {
      ++index_;
      skip_inactive();
      return *this;
    }
    const_iterator operator++(int) {
      const_iterator old = *this;
      ++(*this);
      return old;
    }
    bool operator==(const const_iterator &other) const {
      return table_ == other.table_ && index_ == other.index_;
    }
    bool operator!=(const const_iterator &other) const {
      return !(*this == other);
    }

   private:
    friend class rtcore_owner_state_table<T, Capacity>;
    const_iterator(const rtcore_owner_state_table *table, unsigned index,
                   bool advance_to_active)
        : table_(table), index_(index) {
      if (advance_to_active) skip_inactive();
    }
    void skip_inactive() {
      while (index_ < Capacity && !table_->slots_[index_].active) ++index_;
    }

    const rtcore_owner_state_table *table_;
    unsigned index_;
  };

  rtcore_owner_state_table() : slots_(), size_(0) {}

  T &operator[](unsigned owner) {
    require_owner(owner);
    slot &selected = slots_[owner];
    if (!selected.entry) {
      // Construct directly on the heap, without a potentially large T copy.
      selected.entry.reset(allocate_entry(owner));
    }
    if (!selected.active) {
      selected.active = true;
      size_.fetch_add(1, std::memory_order_relaxed);
    }
    return selected.entry->second;
  }

  // Checked lookup must not construct or activate an absent hardware owner.
  T &at(unsigned owner) {
    require_owner(owner);
    if (!slots_[owner].active) throw std::out_of_range("inactive RT owner");
    return slots_[owner].entry->second;
  }
  const T &at(unsigned owner) const {
    require_owner(owner);
    if (!slots_[owner].active) throw std::out_of_range("inactive RT owner");
    return slots_[owner].entry->second;
  }

  iterator find(unsigned owner) {
    require_owner(owner);
    return slots_[owner].active ? iterator(this, owner, false) : end();
  }
  const_iterator find(unsigned owner) const {
    require_owner(owner);
    return slots_[owner].active ? const_iterator(this, owner, false) : end();
  }

  size_type count(unsigned owner) const {
    require_owner(owner);
    return slots_[owner].active ? 1 : 0;
  }

  size_type erase(unsigned owner) {
    require_owner(owner);
    slot &selected = slots_[owner];
    if (!selected.active) return 0;
    selected.active = false;
    selected.entry->second = T();
    size_.fetch_sub(1, std::memory_order_relaxed);
    return 1;
  }

  iterator begin() { return iterator(this, 0, true); }
  iterator end() { return iterator(this, Capacity, false); }
  const_iterator begin() const { return const_iterator(this, 0, true); }
  const_iterator end() const { return const_iterator(this, Capacity, false); }

  bool empty() const { return size() == 0; }
  size_type size() const { return size_.load(std::memory_order_relaxed); }

  void clear() {
    for (unsigned owner = 0; owner < Capacity; ++owner) {
      slots_[owner].active = false;
      // Retain allocation/reference identity across erase and kernel reset.
      // Also reset inactive constructed entries, matching the old contract.
      if (slots_[owner].entry) slots_[owner].entry->second = T();
    }
    size_.store(0, std::memory_order_relaxed);
  }

 private:
  static entry_type *allocate_entry(unsigned owner) {
    // The project builds as C++11, where plain new does not guarantee the
    // 32/64-byte alignment required by some existing backing/codec states.
    void *storage = NULL;
    const size_type alignment = alignof(entry_type) < sizeof(void *)
                                    ? sizeof(void *) : alignof(entry_type);
    if (posix_memalign(&storage, alignment, sizeof(entry_type)))
      throw std::bad_alloc();
    try {
      entry_type *entry = new (storage) entry_type();
      entry->first = owner;
      return entry;
    } catch (...) {
      std::free(storage);
      throw;
    }
  }

  static void require_owner(unsigned owner) {
    if (owner >= Capacity) std::abort();
  }

  std::array<slot, Capacity> slots_;
  std::atomic<size_type> size_;
};

// Map-compatible storage for identities whose key already carries an SM
// owner.  Each owner gets an independent std::map, so insert/erase operations
// by different Workers never rebalance the same red-black tree.  Whole-table
// iteration is reserved for coordinator/reporting phases; Worker code should
// use shard(owner) when it scans more than one entry.
template <typename Key, typename T, unsigned Capacity, typename OwnerOfKey>
class rtcore_owner_sharded_map {
 private:
  typedef std::map<Key, T> shard_type;

 public:
  typedef Key key_type;
  typedef T mapped_type;
  typedef typename shard_type::value_type value_type;
  typedef std::size_t size_type;

  class const_iterator;

  class iterator {
   public:
    typedef std::forward_iterator_tag iterator_category;
    typedef typename shard_type::value_type value_type;
    typedef std::ptrdiff_t difference_type;
    typedef value_type *pointer;
    typedef value_type &reference;

    iterator() : table_(NULL), owner_(Capacity), inner_() {}
    reference operator*() const { return *inner_; }
    pointer operator->() const { return &*inner_; }
    iterator &operator++() {
      ++inner_;
      skip_empty();
      return *this;
    }
    iterator operator++(int) {
      iterator old = *this;
      ++(*this);
      return old;
    }
    bool operator==(const iterator &other) const {
      if (table_ != other.table_ || owner_ != other.owner_) return false;
      return owner_ == Capacity || inner_ == other.inner_;
    }
    bool operator!=(const iterator &other) const { return !(*this == other); }

   private:
    friend class rtcore_owner_sharded_map<Key, T, Capacity, OwnerOfKey>;
    friend class const_iterator;
    iterator(rtcore_owner_sharded_map *table, unsigned owner,
             typename shard_type::iterator inner, bool advance)
        : table_(table), owner_(owner), inner_(inner) {
      if (advance) skip_empty();
    }
    void skip_empty() {
      while (owner_ < Capacity && inner_ == table_->shards_[owner_].end()) {
        ++owner_;
        if (owner_ < Capacity) inner_ = table_->shards_[owner_].begin();
      }
    }

    rtcore_owner_sharded_map *table_;
    unsigned owner_;
    typename shard_type::iterator inner_;
  };

  class const_iterator {
   public:
    typedef std::forward_iterator_tag iterator_category;
    typedef typename shard_type::value_type value_type;
    typedef std::ptrdiff_t difference_type;
    typedef const value_type *pointer;
    typedef const value_type &reference;

    const_iterator() : table_(NULL), owner_(Capacity), inner_() {}
    const_iterator(const iterator &other)
        : table_(other.table_), owner_(other.owner_), inner_(other.inner_) {}
    reference operator*() const { return *inner_; }
    pointer operator->() const { return &*inner_; }
    const_iterator &operator++() {
      ++inner_;
      skip_empty();
      return *this;
    }
    const_iterator operator++(int) {
      const_iterator old = *this;
      ++(*this);
      return old;
    }
    bool operator==(const const_iterator &other) const {
      if (table_ != other.table_ || owner_ != other.owner_) return false;
      return owner_ == Capacity || inner_ == other.inner_;
    }
    bool operator!=(const const_iterator &other) const {
      return !(*this == other);
    }

   private:
    friend class rtcore_owner_sharded_map<Key, T, Capacity, OwnerOfKey>;
    const_iterator(const rtcore_owner_sharded_map *table, unsigned owner,
                   typename shard_type::const_iterator inner, bool advance)
        : table_(table), owner_(owner), inner_(inner) {
      if (advance) skip_empty();
    }
    void skip_empty() {
      while (owner_ < Capacity && inner_ == table_->shards_[owner_].end()) {
        ++owner_;
        if (owner_ < Capacity) inner_ = table_->shards_[owner_].begin();
      }
    }

    const rtcore_owner_sharded_map *table_;
    unsigned owner_;
    typename shard_type::const_iterator inner_;
  };

  rtcore_owner_sharded_map() : shards_(), size_(0) {}

  T &operator[](const Key &key) {
    shard_type &selected = shard(owner_of(key));
    typename shard_type::iterator found = selected.find(key);
    if (found != selected.end()) return found->second;
    typename shard_type::iterator inserted =
        selected.insert(std::make_pair(key, T())).first;
    size_.fetch_add(1, std::memory_order_relaxed);
    return inserted->second;
  }

  std::pair<iterator, bool> insert(const value_type &value) {
    const unsigned owner = owner_of(value.first);
    shard_type &selected = shard(owner);
    std::pair<typename shard_type::iterator, bool> inserted =
        selected.insert(value);
    if (inserted.second) size_.fetch_add(1, std::memory_order_relaxed);
    return std::make_pair(iterator(this, owner, inserted.first, false),
                          inserted.second);
  }

  iterator find(const Key &key) {
    const unsigned owner = owner_of(key);
    typename shard_type::iterator found = shards_[owner].find(key);
    return found == shards_[owner].end()
               ? end()
               : iterator(this, owner, found, false);
  }
  const_iterator find(const Key &key) const {
    const unsigned owner = owner_of(key);
    typename shard_type::const_iterator found = shards_[owner].find(key);
    return found == shards_[owner].end()
               ? end()
               : const_iterator(this, owner, found, false);
  }

  // Like whole-table iteration, computing a global successor may read other
  // owners. Workers discarding the successor must use erase(key) instead.
  iterator erase(iterator position) {
    if (position.table_ != this || position.owner_ >= Capacity) return end();
    const unsigned owner = position.owner_;
    typename shard_type::iterator next =
        shards_[owner].erase(position.inner_);
    size_.fetch_sub(1, std::memory_order_relaxed);
    return iterator(this, owner, next, true);
  }
  size_type erase(const Key &key) {
    const unsigned owner = owner_of(key);
    const size_type erased = shards_[owner].erase(key);
    if (erased != 0) size_.fetch_sub(erased, std::memory_order_relaxed);
    return erased;
  }

  iterator begin() {
    return iterator(this, 0, shards_[0].begin(), true);
  }
  iterator end() {
    return iterator(this, Capacity, typename shard_type::iterator(), false);
  }
  const_iterator begin() const {
    return const_iterator(this, 0, shards_[0].begin(), true);
  }
  const_iterator end() const {
    return const_iterator(this, Capacity,
                          typename shard_type::const_iterator(), false);
  }

  shard_type &shard(unsigned owner) {
    require_owner(owner);
    return shards_[owner];
  }
  const shard_type &shard(unsigned owner) const {
    require_owner(owner);
    return shards_[owner];
  }

  void clear_shard(unsigned owner) {
    shard_type &selected = shard(owner);
    const size_type removed = selected.size();
    selected.clear();
    if (removed != 0) size_.fetch_sub(removed, std::memory_order_relaxed);
  }

  bool empty() const { return size() == 0; }
  size_type size() const { return size_.load(std::memory_order_relaxed); }

  void clear() {
    for (unsigned owner = 0; owner < Capacity; ++owner) shards_[owner].clear();
    size_.store(0, std::memory_order_relaxed);
  }

 private:
  static unsigned owner_of(const Key &key) {
    const unsigned owner = OwnerOfKey()(key);
    require_owner(owner);
    return owner;
  }
  static void require_owner(unsigned owner) {
    if (owner >= Capacity) std::abort();
  }

  std::array<shard_type, Capacity> shards_;
  std::atomic<size_type> size_;
};

#endif
