// Parameter-buffer ownership regression for ordinary PTX CALL. No GPU required.
#include "ptx_ir.h"
#include <cassert>
#include <cstdint>
#include <list>

// Only identity allocation is substituted. Buffer ownership uses the production
// arg_buffer_t definition, including its constructors, assignment and destructor.
unsigned symbol::get_uid() { static unsigned n = 0; return ++n; }
unsigned operand_info::get_uid() { static unsigned n = 0; return ++n; }

int main() {
  type_info param(nullptr, type_info_key(param_space_local, 0, 0, 8, 0, 0));
  symbol dst("arg", &param, "test", 8, nullptr);
  operand_info src(static_cast<gpgpu_context *>(nullptr));
  uint64_t expected = UINT64_C(0xfeed0123456789ab);
  arg_buffer_t original(&dst, src, &expected, sizeof(expected));
  {
    std::list<arg_buffer_t> args;
    args.push_back(original);
    args.push_back(arg_buffer_t(&dst, src, &expected, sizeof(expected)));
    auto &copy = args.front();
    assert(copy.get_param_buffer() != original.get_param_buffer());
    copy = copy;
    copy = args.back();
    assert(copy.get_param_buffer() != args.back().get_param_buffer());
    assert(*static_cast<const uint64_t *>(copy.get_param_buffer()) == expected);
  }
  assert(*static_cast<const uint64_t *>(original.get_param_buffer()) == expected);
}
