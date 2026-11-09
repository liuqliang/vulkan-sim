#ifndef CALLER_SAVE_LOCAL_SELECTOR_H
#define CALLER_SAVE_LOCAL_SELECTOR_H
#include "ptx_ir.h"
#include "opcodes.h"
// V/M: exact reserved compiler object and operand identity, not PTX text match.
inline bool ispass_caller_save_local(const ptx_instruction *p) {
  if(!p || p->get_space()!=local_space ||
     (p->get_opcode()!=LD_OP && p->get_opcode()!=ST_OP))return false;
  const operand_info &a=p->get_opcode()==LD_OP?p->src1():p->dst();
  if(!a.is_memory_operand())return false;
  const symbol *s=a.get_symbol();
  if(!s || !s->is_local() || s->name()!="__rt_call_save_area")return false;
  const unsigned offset=a.get_addr_offset();
  assert(a.get_addr_offset()>=0 && offset<s->get_size_in_bytes());
  return true;
}
#endif
