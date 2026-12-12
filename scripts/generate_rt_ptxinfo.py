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
import sys
import subprocess
import json
import argparse
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('inputfile')
parser.add_argument('--dependency-audit', action='store_true')
parser.add_argument('--sm', type=int, default=52,
                    help='PTXAS target; runtime passes configured occupancy SM')
args = parser.parse_args()
if args.sm <= 0:
    parser.error('--sm must be positive')
inputfile = args.inputfile
with open(inputfile) as source:
    model_publication = '// rtcore_sm_publication_model=store_v1' in source.read().splitlines()
# Explicit diagnostic output: never overwrite the PTXINFO loaded by Simulator.
dependency_audit = args.dependency_audit
if dependency_audit:
    from rt_ptxinfo_dependencies import emit_dependency_witness, AUDIT_OPS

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
    if op_name not in RT_HARD_OPS and not (dependency_audit and op_name in AUDIT_OPS):
        return False

    if op_name == 'rt_publish_trace_context' and model_publication:
        output.write('// Simulator-only publication annotation; no hardware operands\n')
        return True

    if dependency_audit:
        output.write(emit_dependency_witness(op_name, operands, symbol_table))
        return True
    output.write("// ptxinfo placeholder for " + op_name + "\n")
    if op_name == "rt_publish_trace_context":
        for operand in operands:
            write_self_assignment(output, operand, symbol_table)
    elif op_name in ["rt_traverse", "rt_submit"] and len(operands) > 0:
        write_zero_assignment(output, operands[0], symbol_table)
        for operand in operands[1:]:
            write_self_assignment(output, operand, symbol_table)
    elif op_name in {"rt_report_terminate", "rt_report_active"} and len(operands) == 1:
        output.write("setp.eq.u32 " + operands[0] + ", 0, 1;\n")
    else:
        for operand in operands:
            write_self_assignment(output, operand, symbol_table)
    return True

# Loader annotations are not PTX hardware directives. Strip them before the
# diagnostic PTXAS pass as well as the final resource witness. Preserve line
# numbers so unknown hardware-operation diagnostics still map to source.
with tempfile.TemporaryDirectory(prefix='rt-ptxinfo-model-') as directory:
    probe = os.path.join(directory, 'probe.ptx')
    with open(inputfile) as source, open(probe, 'w') as output:
        for line in source:
            if line.lstrip().startswith('.rt_model_publish '):
                if not model_publication: raise ValueError('missing publication model contract')
                output.write('// Simulator-only publication annotation\n')
            else:
                output.write(line)
    proc = subprocess.Popen(["ptxas", "--gpu-name=sm_"+str(args.sm), probe,
                             '-o', os.path.join(directory, 'probe.cubin')],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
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
audit_storage_declared = False
custom_op_audit = []

f.seek(0)
for l in f.readlines():
    linenum += 1
    if l.lstrip().startswith('.rt_model_publish '):
        if not model_publication: raise ValueError('missing publication model contract')
        tempoutput.write('// Simulator-only publication annotation; no hardware operands\n')
        continue

    if dependency_audit and not audit_storage_declared and l.lstrip().startswith(
            (".extern", ".visible", ".entry", ".func", ".global", ".const")):
        tempoutput.write(".global .align 8 .b8 __rt_resource_io[8];\n")
        audit_storage_declared = True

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

            if dependency_audit:
                custom_op_audit.append(dict(line=linenum, opcode=op_name,
                    reviewed=op_name in AUDIT_OPS, operands=segs))
            if write_rt_hard_op_placeholder(tempoutput, op_name, segs if dependency_audit else operands, symbol_table):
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
                    # PTX cvt accepts numeric types; size a raw bit register as unsigned.
                    numeric_src = symbol_table[operands[i+1]].replace(".b", ".u")
                    tempoutput.write("cvt." + numeric_src[1] + symbol_table[operands[i]][2:]+ numeric_src + " " + operands[i+1] + "_tempreg" + str(linenum) + ", " + operands[i+1] + ";\n")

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
        tempoutput.write(l)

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
if dependency_audit:
    with open(inputfile + ".dependency-ops.json", "w") as audit:
        json.dump(custom_op_audit, audit, indent=2)
    with open("temp_ptxas_shader.ptx") as translated, open(inputfile + ".dependency-audit.ptx", "w") as retained:
        retained.write(translated.read())

# Run PTXAS on the tempoutput and get ptxinfo then delete the tempoutput
fout = open(inputfile + (".dependency-auditinfo" if dependency_audit else "info"), "w")
compile_only = ["-c"] if "__rt_sm_terminal_" in open(inputfile).read() else []
proc = subprocess.Popen(["ptxas"] + compile_only + ["--gpu-name=sm_"+str(args.sm), "-v", "-m", "32", "temp_ptxas_shader.ptx"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
stdout, stderr = proc.communicate()
lines = str(stderr, 'utf-8').splitlines()
for l in lines:
    print(l)
    fout.writelines(l+"\n")

os.system("rm -rf temp_ptxas_shader.ptx")
os.system("rm -rf elf.o")

# The first assembly diagnoses custom instructions and may fail by design.
# The transformed assembly must succeed before the caller loads resource data.
fout.close()
if proc.returncode != 0:
    print("PTXINFO generation failed: transformed assembly rejected", file=sys.stderr)
    sys.exit(proc.returncode if proc.returncode > 0 else 1)
