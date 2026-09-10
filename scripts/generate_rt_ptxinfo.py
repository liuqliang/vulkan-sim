# Copyright (c) 2022, Mohammadreza Saed, Yuan Hsi Chou, Lufei Liu, Tor M. Aamodt,
# The University of British Columbia
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
# Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution. Neither the name of
# The University of British Columbia nor the names of its contributors may be
# used to endorse or promote products derived from this software without
# specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.


# Usage
# python3 generate_rt_<filename>.ptx
# It will generate <filename>.ptxinfo in the same location as the ptx file

import os
import re
import sys
import subprocess

inputfile = sys.argv[1]

RT_HARD_OPS = [
    "rt_publish_trace_context",
    "rt_traverse",
    "rt_release",
    "rt_submit",
    "rt_retire_context",
    "rt_execute_callable",
    "rt_terminate_ray",
    "rt_report_terminate",
    "rt_report_active",
    "rt_continuation_frame_push",
    "rt_continuation_frame_pop",
    "rt_continuation_frame_fault",
    "rt_trace_depth",
    "rt_cf_begin",
    "rt_cf_read",
    "rt_cf_write",
    "rt_cf_resume",
    "rt_detach_callable",
    "rt_detach_return",
]


def ptx_mov_opcode(ptx_type):
    if ptx_type is None:
        return None
    if ptx_type in [".pred"]:
        return None
    return "mov" + ptx_type


def write_zero_assignment(output, operand, symbol_table):
    ptx_type = symbol_table.get(operand)
    opcode = ptx_mov_opcode(ptx_type)
    if opcode is None:
        return
    if ptx_type in [".f32"]:
        zero = "0f00000000"
    elif ptx_type in [".f64"]:
        zero = "0d0000000000000000"
    else:
        zero = "0"
    output.write(opcode + " " + operand + ", " + zero + ";\n")


def write_self_assignment(output, operand, symbol_table):
    ptx_type = symbol_table.get(operand)
    opcode = ptx_mov_opcode(ptx_type)
    if opcode is None:
        return
    output.write(opcode + " " + operand + ", " + operand + ";\n")


def write_rt_hard_op_placeholder(output, op_name, operands, symbol_table):
    if op_name not in RT_HARD_OPS:
        return False

    output.write("// ptxinfo placeholder for " + op_name + "\n")
    if op_name == "rt_publish_trace_context":
        for operand in operands:
            write_self_assignment(output, operand, symbol_table)
    elif op_name in ["rt_traverse", "rt_submit"] and len(operands) > 0:
        write_zero_assignment(output, operands[0], symbol_table)
        for operand in operands[1:]:
            write_self_assignment(output, operand, symbol_table)
    elif op_name == "rt_cf_read" and len(operands) > 0:
        write_zero_assignment(output, operands[0], symbol_table)
        for operand in operands[1:]:
            write_self_assignment(output, operand, symbol_table)
    elif op_name in {"rt_report_terminate", "rt_report_active"} and len(operands) == 1:
        output.write("setp.eq.u32 " + operands[0] + ", 0, 1;\n")
    else:
        for operand in operands:
            write_self_assignment(output, operand, symbol_table)
    return True

proc = subprocess.Popen(["ptxas " + inputfile], stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
stdout, stderr = proc.communicate()
#print("program output:")


unknown_symbols = []
unknown_op_name = []
unknown_op_line = []

lines = str(stderr, 'utf-8').splitlines()
for l in lines:
    #print(l)
    if (l.find("Unknown symbol") != -1):
        idx1 = l.index("'")
        idx2 = l.index("'", idx1+1)
        #print(idx1, idx2)
        #print(l[idx1+1:idx2])
        unknown_symbols.append(l[idx1+1:idx2])
    
    if (l.find("Not a name of any known instruction") != -1):
        idx1 = l.index("'")
        idx2 = l.index("'", idx1+1)
        #print(idx1, idx2)
        #print(l[idx1+1:idx2])
        unknown_op_name.append(l[idx1+1:idx2])

        idx3 = l.index("line ")
        idx4 = l.index(";")
        #print(l[idx3+5:idx4])
        unknown_op_line.append(int(l[idx3+5:idx4]))

unknown_symbols = list(set(unknown_symbols)) # removes duplicates

#print("Parsed unknown symbols and ops.")
#print(unknown_symbols)
#print(unknown_op_name)
#print(unknown_op_line)



f = open(inputfile, 'r')
tempoutput = open("temp_ptxas_shader.ptx", 'w')

# Create the symbol table
symbol_table = {}
is_vec = {}

for l in f.readlines():
    if (l.find(".reg") != -1):
        chunks = l.replace(";", "").split()
        if (len(chunks) == 3):
            symbol_table[chunks[-1]] = chunks[-2]
            is_vec[chunks[-1]] = False
        elif (len(chunks) == 4):
            symbol_table[chunks[-1]] = chunks[-2]
            is_vec[chunks[-1]] = True

#print("Created symbol table")
#print(symbol_table)
#print(is_vec)


# Writing a fake ptx file for ptxas
linenum = 0


def write_ptxas_compatible_typed_line(output, line, line_number,
                                      symbols):
    """Bitcast legacy float registers used as integer operands.

    GPGPU-Sim's semantic PTX accepts the register union's raw bits for these
    Mesa-generated uses.  Modern ptxas, which is invoked only to obtain the
    resource count, requires a type-compatible source register.  Materialize
    an equivalent b32 alias in the disposable ptxas input instead of changing
    the executable PTX.
    """
    instruction = line.split('//', 1)[0].strip()
    if not instruction:
        output.write(line)
        return
    if instruction.startswith('@'):
        pieces = instruction.split(None, 1)
        if len(pieces) != 2:
            output.write(line)
            return
        instruction = pieces[1]
    opcode = instruction.split(None, 1)[0]
    integer_sources = False
    if opcode.startswith('setp.') and opcode.rsplit('.', 1)[-1] in (
            'u32', 's32', 'b32'):
        integer_sources = True
    elif opcode.startswith('cvt.') and opcode.rsplit('.', 1)[-1] in (
            'u32', 's32', 'b32'):
        integer_sources = True
    if not integer_sources:
        output.write(line)
        return

    rewritten = line
    aliases = []
    operand_text = instruction.split(None, 1)
    if len(operand_text) != 2:
        output.write(line)
        return
    operands = [operand.strip().rstrip(';')
                for operand in operand_text[1].split(',')]
    source_symbols = set()
    for operand in operands[1:]:
        source_symbols.update(re.findall(r'%[A-Za-z_][A-Za-z0-9_]*',
                                         operand))
    for symbol in sorted(source_symbols):
        if symbols.get(symbol) != '.f32':
            continue
        alias = symbol + '_ptxinfo_bits_' + str(line_number)
        aliases.append((alias, symbol))
        rewritten = re.sub(r'(?<![A-Za-z0-9_])' + re.escape(symbol) +
                           r'(?![A-Za-z0-9_])', alias, rewritten)
    for alias, symbol in aliases:
        output.write('.reg .b32 ' + alias + ';\n')
        output.write('mov.b32 ' + alias + ', ' + symbol + ';\n')
    output.write(rewritten)

f.seek(0)
for l in f.readlines():
    linenum += 1

    # Mesa keeps the legacy PTX 2.0/sm_10 header because GPGPU-Sim consumes
    # the semantic PTX directly.  The temporary artifact exists only to ask
    # a modern ptxas for resource counts; continuation publication uses
    # global atomics, so give that disposable artifact a matching target.
    if l.startswith(".version "):
        tempoutput.write(".version 6.2\n")
        continue
    if l.startswith(".target "):
        tempoutput.write(".target sm_52\n")
        continue

    if (linenum in unknown_op_line):
        idx = unknown_op_line.index(linenum)
        #print("this is the line")
        #print("// " + l)
        segs = l.split("//")[0].replace(",", "").replace(";", "").split()
        #print(segs)
        op_name = segs[0]
        if(op_name == unknown_op_name[idx]):
            #print("unknown op matches")
            segs.remove(op_name)
            operands = []
            for item in segs:
                #print(item)
                if(not item.isnumeric()):
                    operands.append(item)
            #print(operands)
            num_operands = len(operands)
            #print(num_operands)

            if write_rt_hard_op_placeholder(tempoutput, op_name, operands, symbol_table):
                continue

            for i in reversed(range(num_operands-1)):
                #print(operands[i+1] + " is type " + symbol_table[operands[i+1]])
                #print(operands[i] + " is type " + symbol_table[operands[i]])

                # Convert unknown op to convert chain
                # Printing Instruction
                if((symbol_table[operands[i]][2:] != symbol_table[operands[i+1]][2:])): # When bit sizes dont match
                    #print(symbol_table[operands[i]][2:])
                    #print(symbol_table[operands[i+1]][2:])
                    #print(".reg " + symbol_table[operands[i+1]][1] + symbol_table[operands[i]][2:] + " " + operands[i+1] + "_tempreg;") # make temp reg
                    tempoutput.write(".reg " + symbol_table[operands[i+1]][0:2] + symbol_table[operands[i]][2:] + " " + operands[i+1] + "_tempreg" + str(linenum) +";\n")
                    #print("cvt." + symbol_table[operands[i+1]][1] + symbol_table[operands[i]][2:]+ symbol_table[operands[i+1]] + " " + operands[i+1] + "_tempreg, " + operands[i+1] + ";")
                    tempoutput.write("cvt." + symbol_table[operands[i+1]][1] + symbol_table[operands[i]][2:]+ symbol_table[operands[i+1]] + " " + operands[i+1] + "_tempreg" + str(linenum) + ", " + operands[i+1] + ";\n")

                    if(symbol_table[operands[i]] == ".b32"):
                        #print("mov.b32 ", end='')
                        tempoutput.write("mov.b32 ")
                    elif(symbol_table[operands[i]] == ".b64"):
                        #print("mov.b64 ", end='')
                        tempoutput.write("mov.b64 ")
                    elif(".b" in symbol_table[operands[i+1]]):
                        #print("mov" + symbol_table[operands[i]] + " ", end='')
                        tempoutput.write("mov" + symbol_table[operands[i]] + " ")
                    else:
                        #print("cvt", end='')
                        tempoutput.write("cvt")

                        if((".f" in symbol_table[operands[i]] and ".f" not in symbol_table[operands[i+1]]) or (".f" not in symbol_table[operands[i]] and ".f" in symbol_table[operands[i+1]])):
                            if(".f" in symbol_table[operands[i]]):
                                #print(".rn", end='')
                                tempoutput.write(".rn")
                            else:
                                #print(".rni", end='')
                                tempoutput.write(".rni")
                    
                    # Operand printing
                    if(".b" not in symbol_table[operands[i]] and ".b" not in symbol_table[operands[i+1]]):
                        #print(symbol_table[operands[i]] + symbol_table[operands[i+1]] + " ", end='')
                        tempoutput.write(symbol_table[operands[i]] + symbol_table[operands[i+1]][0:2] + symbol_table[operands[i]][2:] + " ")

                    #print(operands[i], end='')
                    tempoutput.write(operands[i])

                    if(is_vec[operands[i]]):
                        #print(".x", end='')
                        tempoutput.write(".x")
                    
                    #print(", " + operands[i+1] + "_tempreg", end='')
                    tempoutput.write(", " + operands[i+1] + "_tempreg" + str(linenum))

                    if(is_vec[operands[i+1]]):
                        #print(".x", end='')
                        tempoutput.write(".x")
                    
                    #print(";")
                    tempoutput.write(";\n")
                
                else: # When the bit sizes match but type is different
                    if(symbol_table[operands[i]] == ".b32"):
                        #print("mov.b32 ", end='')
                        tempoutput.write("mov.b32 ")
                    elif(symbol_table[operands[i]] == ".b64"):
                        #print("mov.b64 ", end='')
                        tempoutput.write("mov.b64 ")
                    elif(".b" in symbol_table[operands[i+1]]):
                        #print("mov" + symbol_table[operands[i]] + " ", end='')
                        tempoutput.write("mov" + symbol_table[operands[i]] + " ")
                    else:
                        #print("cvt", end='')
                        tempoutput.write("cvt")

                        if((".f" in symbol_table[operands[i]] and ".f" not in symbol_table[operands[i+1]]) or (".f" not in symbol_table[operands[i]] and ".f" in symbol_table[operands[i+1]])):
                            if(".f" in symbol_table[operands[i]]):
                                #print(".rn", end='')
                                tempoutput.write(".rn")
                            else:
                                #print(".rni", end='')
                                tempoutput.write(".rni")
                    
                    # Operand printing
                    if(".b" not in symbol_table[operands[i]] and ".b" not in symbol_table[operands[i+1]]):
                        #print(symbol_table[operands[i]] + symbol_table[operands[i+1]] + " ", end='')
                        tempoutput.write(symbol_table[operands[i]] + symbol_table[operands[i+1]] + " ")

                    #print(operands[i], end='')
                    tempoutput.write(operands[i])

                    if(is_vec[operands[i]]):
                        #print(".x", end='')
                        tempoutput.write(".x")
                    
                    #print(", " + operands[i+1], end='')
                    tempoutput.write(", " + operands[i+1])

                    if(is_vec[operands[i+1]]):
                        #print(".x", end='')
                        tempoutput.write(".x")
                    
                    #print(";")
                    tempoutput.write(";\n")



    else:
        #print(l)
        write_ptxas_compatible_typed_line(
            tempoutput, l, linenum, symbol_table)

    if (l.find("/* preds: */") != -1):
        #print(".reg .f64 tempuse;")
        #tempoutput.write(".reg .f64 tempuse;\n")

        for symbol in unknown_symbols:
            #print(".reg .v4 .f32 " + symbol + ";")
            tempoutput.write(".reg .v4 .f32 " + symbol + ";\n")
            symbol_table[symbol] = ".f32"
            is_vec[symbol] = True



f.close()
tempoutput.close()

# Run PTXAS on the tempoutput and get ptxinfo then delete the tempoutput
fout = open(inputfile+"info", 'w')
proc = subprocess.Popen(["ptxas -v -m 32 " + "temp_ptxas_shader.ptx"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=True)
stdout, stderr = proc.communicate()
lines = str(stderr, 'utf-8').splitlines()
for l in lines:
    print(l)
    fout.writelines(l+"\n")

if not os.environ.get("RTCORE_KEEP_TEMP_PTXINFO"):
    os.system("rm -rf temp_ptxas_shader.ptx")
os.system("rm -rf elf.o")
