#include "rtcore_owner_state_table.h"
#include <cassert>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <thread>
#include <vector>

struct alignas(64) Payload {
  static std::atomic<unsigned> constructions;
  static std::atomic<int> live;
  static bool fail;
  unsigned value;
  unsigned char padding[4096];
  std::vector<unsigned> values;
  std::map<unsigned, unsigned> tree;
  Payload() : value(0), padding(), values(), tree() {
    if (fail) throw std::runtime_error("fixture construction failure");
    constructions.fetch_add(1);
    live.fetch_add(1);
  }
  ~Payload() { live.fetch_sub(1); }
};
std::atomic<unsigned> Payload::constructions{0};
std::atomic<int> Payload::live{0};
bool Payload::fail = false;
using Table = rtcore_owner_state_table<Payload, 256>;

int main() {
  {
    Table table;
    static_assert(sizeof(Table) < 65536, "no eager embedded payload array");
    assert(Payload::constructions == 0 && table.empty());
    table.clear();
    assert(Payload::constructions == 0 && table.find(7) == table.end());
    try { table.at(7); assert(false); }
    catch (const std::out_of_range &) {}
    const Table &empty_view = table;
    try { empty_view.at(8); assert(false); }
    catch (const std::out_of_range &) {}
    assert(table.empty() && Payload::constructions == 0);
    auto &value = table[7];
    auto *address = &value;
    auto *entry = &*table.find(7);
    assert(reinterpret_cast<uintptr_t>(address) % alignof(Payload) == 0);
    assert(Payload::constructions == 1 && table.size() == 1 && entry->first == 7);
    assert(&table.at(7) == address && &empty_view.at(7) == address);
    value.value = 42;
    value.values.push_back(2);
    value.tree[4] = 5;
    assert(table.erase(6) == 0 && Payload::constructions == 1);
    assert(table.erase(7) == 1 && Payload::constructions == 2);
    assert(value.value == 0 && value.values.empty() && value.tree.empty());
    assert(table.find(7) == table.end());
    try { empty_view.at(7); assert(false); }
    catch (const std::out_of_range &) {}
    assert(table.empty() && Payload::constructions == 2);
    value.value = 9; // an inactive constructed reference still participates in clear
    table.clear();
    assert(Payload::constructions == 3 && value.value == 0);
    assert(&table[7] == address && &*table.find(7) == entry);
    assert(Payload::constructions == 3);
    table[252].value = 252;
    table[2].value = 2;
    std::vector<unsigned> order;
    const Table &view = table;
    for (const auto &item : view) order.push_back(item.first);
    assert((order == std::vector<unsigned>{2, 7, 252}));
    assert(Payload::live == 3);
    table.clear();
    assert(table.size() == 0 && view.begin() == view.end());
    assert(value.value == 0 && &table[7] == address);
    Payload::fail = true;
    try { table[20]; assert(false); }
    catch (const std::runtime_error &) {}
    Payload::fail = false;
    assert(table.count(20) == 0 && table.size() == 1);
    assert(table[20].value == 0);
  }
  assert(Payload::live == 0);
  {
    Table table;
    std::vector<std::thread> workers;
    for (unsigned owner = 0; owner < 8; ++owner)
      workers.emplace_back([&, owner] {
        auto *identity = &table[owner];
        for (unsigned i = 0; i < 300; ++i) {
          auto &value = table[owner];
          assert(&value == identity && table.find(owner)->first == owner);
          value.value = owner + i;
          value.values.push_back(i);
          value.tree[i] = owner;
          assert(table.erase(owner) == 1);
          assert(value.value == 0 && value.values.empty() && value.tree.empty());
          assert(table.find(owner) == table.end());
        }
      });
    for (auto &worker : workers) worker.join();
    assert(table.empty() && Payload::live == 8);
    table.clear(); // whole-table operations only after joining owners
    assert(table.empty());
  }
  assert(Payload::live == 0);
  std::printf("HOST_OWNER_LAZY fixture=pass alignment=64 owners=8 transactions=2400\n");
}
