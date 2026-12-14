# Copyright (c) 2009-2011, Tor M. Aamodt
# Wilson W.L. Fung, Timothy G. Rogers, Ali Bakhoda
# The University of British Columbia
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.
# Redistributions in binary form must reproduce the above copyright notice, this
# list of conditions and the following disclaimer in the documentation and/or
# other materials provided with the distribution.
# Neither the name of The University of British Columbia nor the names of its
# contributors may be used to endorse or promote products derived from this
# software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
# ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
# WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

default: libgpgpu_ptx_sim.a 
 
INTEL=0
DEBUG?=0
TRACE?=0
RTCORE_SEMANTIC_AUDIT?=0

CPP = g++ $(SNOW)
ifeq ($(INTEL),1)
	CPP = icpc
	CC = icc
endif

include ../../version_detection.mk

OUTPUT_DIR=$(SIM_OBJ_FILES_DIR)/cuda-sim

# A caller supplying MESA_PATH explicitly requests the isolated Lavapipe
# comparison build. The NVK ICD consumes only the simulator host interface.
ifneq ($(strip $(MESA_PATH)),)
VULKAN_PATHS += -I$(MESA_PATH)/src/intel/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/intel/
VULKAN_PATHS += -I$(MESA_PATH)/include/
VULKAN_PATHS += -I$(MESA_PATH)/src/

# Lavapipe additions
VULKAN_PATHS += -I$(MESA_PATH)/src/compiler/nir/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/compiler/nir/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/gallium/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/vulkan/util/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/vulkan/runtime/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/gallium/frontends/lavapipe/
VULKAN_PATHS += -I$(MESA_PATH)/src/gallium/auxiliary/
VULKAN_PATHS += -I$(MESA_PATH)/src/gallium/frontends/lavapipe/
VULKAN_PATHS += -I$(MESA_PATH)/src/vulkan/runtime/

VULKAN_PATHS += -I$(MESA_PATH)/src/gallium/include/
VULKAN_PATHS += -I$(MESA_PATH)/src/mesa
VULKAN_PATHS += -I$(MESA_PATH)/src/mapi/
VULKAN_PATHS += -I$(MESA_PATH)/src/vulkan/util/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/intel/vulkan/
VULKAN_PATHS += -I$(MESA_PATH)/build/src/intel/vulkan/
VULKAN_PATHS += -I$(MESA_PATH)/src/vulkan/wsi/

LLVM_CONFIG ?= $(shell command -v llvm-config-17 || command -v llvm-config || true)
LLVM_INCLUDE_DIR :=

ifneq ($(LLVM_DIR),)
ifneq ($(wildcard $(LLVM_DIR)/include/llvm/Config/llvm-config.h),)
LLVM_INCLUDE_DIR := $(LLVM_DIR)/include
endif
endif

ifeq ($(strip $(LLVM_INCLUDE_DIR)),)
ifneq ($(wildcard /usr/lib/llvm-17/include/llvm/Config/llvm-config.h),)
LLVM_INCLUDE_DIR := /usr/lib/llvm-17/include
else ifneq ($(wildcard /usr/lib/llvm-18/include/llvm/Config/llvm-config.h),)
LLVM_INCLUDE_DIR := /usr/lib/llvm-18/include
else ifneq ($(strip $(LLVM_CONFIG)),)
LLVM_INCLUDE_DIR := $(shell $(LLVM_CONFIG) --includedir 2>/dev/null)
endif
endif

LLVM_PATH =
ifneq ($(strip $(LLVM_INCLUDE_DIR)),)
LLVM_PATH = -I$(LLVM_INCLUDE_DIR)
endif

LIB_Vulkan_Intel_DIR = $(MESA_PATH)/build/install/lib/x86_64-linux-gnu/
endif

OPT	:= -fpermissive -O3 -g3 -Wall -Wno-unused-function -Wno-sign-compare $(VULKAN_PATHS) $(LLVM_PATH)
ifeq ($(DEBUG),1)
	OPT := -fpermissive -g3 -Wall  -Wno-unused-function -Wno-sign-compare $(VULKAN_PATHS) $(LLVM_PATH)
endif
OPT += -I$(CUDA_INSTALL_PATH)/include  -I$(OUTPUT_DIR)/ -I. -I$(SIM_OBJ_FILES_DIR)
OPT += -fPIC 
OPT += -DRTCORE_SEMANTIC_AUDIT=$(RTCORE_SEMANTIC_AUDIT)

ifneq ($(strip $(MESA_PATH)),)
OPT += -DMESA_USE_LVPIPE_DRIVER
else
OPT += -DVSIM_USE_NVK
endif
ifeq ($(DEBUG),1)
	OPT += -DVSIM_DEBUG_PRINT=1
else
	OPT += -DVSIM_DEBUG_PRINT=0
endif

ifeq ($(TRACE),1)
	OPT += -DTRACING_ON=1
endif

CXX_OPT = $(OPT)
ifeq ($(INTEL),1)
    CXX_OPT += -std=c++0x
else 
ifeq ($(GNUC_CPP0X),1)
    CXX_OPT += -std=c++14
endif
endif

OBJS	:= $(OUTPUT_DIR)/ptx_parser.o $(OUTPUT_DIR)/ptx_loader.o $(OUTPUT_DIR)/cuda_device_printf.o $(OUTPUT_DIR)/gpgpusim_calls_from_mesa.o $(OUTPUT_DIR)/intersection_table.o $(OUTPUT_DIR)/vulkan_ray_tracing.o $(OUTPUT_DIR)/rtcore_v05_typed_node_kernel.o $(OUTPUT_DIR)/rtcore_v05_functional_driver.o $(OUTPUT_DIR)/rtcore_v05_result_semantic_applier.o $(OUTPUT_DIR)/rtcore_v05_node_timing_driver.o $(OUTPUT_DIR)/rtcore_v05_stall_attribution.o $(OUTPUT_DIR)/rtcore_v05_selected_fetch_transition.o $(OUTPUT_DIR)/rtcore_v05_typed_stack_kernel.o $(OUTPUT_DIR)/rtcore_v05_short_stack_replay.o $(OUTPUT_DIR)/rtcore_v05_short_stack_shared_codec.o $(OUTPUT_DIR)/rtcore_v05_short_stack_transition.o $(OUTPUT_DIR)/rtcore_v05_short_stack_timing_service.o $(OUTPUT_DIR)/rtcore_v05_genrt_replay_metadata.o $(OUTPUT_DIR)/rtcore_v05_typed_stack_result_stream.o $(OUTPUT_DIR)/rtcore_v05_stack_operation_queue.o $(OUTPUT_DIR)/rtcore_v05_stack_private_shared_bridge.o $(OUTPUT_DIR)/rtcore_v05_stack_timing_driver.o $(OUTPUT_DIR)/rtcore_v05_stack_result_semantic_applier.o $(OUTPUT_DIR)/rtcore_v05_stack_result_commit.o $(OUTPUT_DIR)/rtcore_v05_stack_shared_transport.o $(OUTPUT_DIR)/rtcore_v05_stack_spill_recovery.o $(OUTPUT_DIR)/rtcore_v05_fetch_target_queue.o $(OUTPUT_DIR)/rtcore_v05_stack_target_transport.o $(OUTPUT_DIR)/rtcore_v05_target_memory_bridge.o $(OUTPUT_DIR)/rtcore_v05_target_shared_memory_bridge.o $(OUTPUT_DIR)/rtcore_v05_live_global_memory_adapter.o $(OUTPUT_DIR)/rtcore_v05_private_frontier_layout.o $(OUTPUT_DIR)/rtcore_v05_private_shared_backing.o $(OUTPUT_DIR)/rtcore_v05_request_owner_binding.o $(OUTPUT_DIR)/rtcore_v05_timing_driver.o $(OUTPUT_DIR)/rtcore_v05_typed_primitive_kernel.o $(OUTPUT_DIR)/rtcore_v05_typed_instance_kernel.o $(OUTPUT_DIR)/rtcore_v05_instance_result_semantic_applier.o $(OUTPUT_DIR)/rtcore_v05_instance_shared_transport.o $(OUTPUT_DIR)/rtcore_v05_instance_timing_driver.o $(OUTPUT_DIR)/rtcore_v05_typed_blas_decode_context.o $(OUTPUT_DIR)/astc_decomp.o $(OUTPUT_DIR)/instructions.o $(OUTPUT_DIR)/cuda-sim.o $(OUTPUT_DIR)/ptx_ir.o $(OUTPUT_DIR)/ptx_sim.o  $(OUTPUT_DIR)/memory.o $(OUTPUT_DIR)/ptx-stats.o $(OUTPUT_DIR)/decuda_pred_table/decuda_pred_table.o $(OUTPUT_DIR)/ptx.tab.o $(OUTPUT_DIR)/lex.ptx_.o $(OUTPUT_DIR)/ptxinfo.tab.o $(OUTPUT_DIR)/lex.ptxinfo_.o $(OUTPUT_DIR)/cuda_device_runtime.o
OBJS	+= $(OUTPUT_DIR)/rtcore_v05_functional_stack_instance_driver.o $(OUTPUT_DIR)/rtcore_v05_primitive_result_semantic_applier.o $(OUTPUT_DIR)/rtcore_v05_functional_primitive_driver.o $(OUTPUT_DIR)/rtcore_v05_functional_engine.o $(OUTPUT_DIR)/rtcore_v05_primitive_timing_driver.o $(OUTPUT_DIR)/rtcore_v05_primitive_shared_transport.o $(OUTPUT_DIR)/rtcore_v05_boundary_publication.o $(OUTPUT_DIR)/rtcore_v05_continuation_lifecycle.o $(OUTPUT_DIR)/rtcore_v05_typed_diagnostic_collector.o $(OUTPUT_DIR)/rtcore_v05_private_state_384_codec.o $(OUTPUT_DIR)/rtcore_v05_private_global_region.o $(OUTPUT_DIR)/rtcore_v05_address_range_registry.o $(OUTPUT_DIR)/rtcore_v05_allocation_identity_authority.o $(OUTPUT_DIR)/rtcore_v05_pre_submit_publication_bridge.o $(OUTPUT_DIR)/rtcore_v05_private_storage_profile.o $(OUTPUT_DIR)/rtcore_v05_private_state_384_operand_plan.o $(OUTPUT_DIR)/rtcore_v05_private_state_384_operand_materializer.o $(OUTPUT_DIR)/rtcore_v05_private_state_384_backing.o $(OUTPUT_DIR)/rtcore_v05_private_state_384_live_bridge.o $(OUTPUT_DIR)/rtcore_v05_target_private_state_384_bridge.o
ifeq ($(RTCORE_SEMANTIC_AUDIT),1)
OBJS	+= $(OUTPUT_DIR)/rtcore_v05_conservation_recorder.o
endif

OBJS	+= $(OUTPUT_DIR)/rtcore_v05_context_192_codec.o $(OUTPUT_DIR)/rtcore_v05_context_480_codec.o $(OUTPUT_DIR)/rtcore_v05_context_480_bridge.o $(OUTPUT_DIR)/rtcore_v05_private_state_352_codec.o $(OUTPUT_DIR)/rtcore_v05_private_state_139_codec.o $(OUTPUT_DIR)/rtcore_v05_private139_live_launch.o $(OUTPUT_DIR)/rtcore_v05_private139_field_contract.o $(OUTPUT_DIR)/rtcore_v05_private139_sram_timing.o $(OUTPUT_DIR)/rtcore_v05_private139_sram_payload.o $(OUTPUT_DIR)/rtcore_v05_private139_address_prefetch.o $(OUTPUT_DIR)/rtcore_v05_private139_atomic_sram.o $(OUTPUT_DIR)/rtcore_v05_private_state_352_live_bridge.o $(OUTPUT_DIR)/rtcore_v05_request_control.o $(OUTPUT_DIR)/rtcore_v05_transition_router.o $(OUTPUT_DIR)/rtcore_v05_frontier_control.o $(OUTPUT_DIR)/rtcore_v05_complex_stack_timing.o $(OUTPUT_DIR)/rtcore_v05_operation_field_contract.o $(OUTPUT_DIR)/rtcore_v05_result_commit.o $(OUTPUT_DIR)/rtcore_v05_pmu_attribution.o

OPT += -DCUDART_VERSION=$(CUDART_VERSION)

OBJS	+= $(OUTPUT_DIR)/rtcore_v05_metadata_sidecar.o $(OUTPUT_DIR)/rtcore_v05_metadata_query.o

include rtcore_custom_models.mk

SRCS = $(shell ls *.cc)

$(OUTPUT_DIR)/Makefile.makedepend: depend

depend:
	touch $(OUTPUT_DIR)/Makefile.makedepend
	makedepend -f$(OUTPUT_DIR)/Makefile.makedepend -p$(OUTPUT_DIR)/ $(SRCS) 2> /dev/null

libgpgpu_ptx_sim.a: $(OBJS) 
	rm -f $(OUTPUT_DIR)/libgpgpu_ptx_sim.a
	ar rcs $(OUTPUT_DIR)/libgpgpu_ptx_sim.a $(OUTPUT_DIR)/ptx.tab.o $(OUTPUT_DIR)/lex.ptx_.o $(OUTPUT_DIR)/ptxinfo.tab.o $(OUTPUT_DIR)/lex.ptxinfo_.o $(OBJS)

$(OUTPUT_DIR)/ptx.tab.o: $(OUTPUT_DIR)/ptx.tab.c
	$(CPP) -c $(CXX_OPT) -DYYDEBUG $(OUTPUT_DIR)/ptx.tab.c -o $(OUTPUT_DIR)/ptx.tab.o

$(OUTPUT_DIR)/lex.ptx_.o: $(OUTPUT_DIR)/lex.ptx_.c 
	$(CPP) -c $(CXX_OPT) $(OUTPUT_DIR)/lex.ptx_.c -o $(OUTPUT_DIR)/lex.ptx_.o

$(OUTPUT_DIR)/ptxinfo.tab.o: $(OUTPUT_DIR)/ptxinfo.tab.c
	$(CPP) -c $(CXX_OPT) -DYYDEBUG $(OUTPUT_DIR)/ptxinfo.tab.c -o $(OUTPUT_DIR)/ptxinfo.tab.o

$(OUTPUT_DIR)/lex.ptxinfo_.o: $(OUTPUT_DIR)/lex.ptxinfo_.c $(OUTPUT_DIR)/ptxinfo.tab.c
	$(CPP) -c $(CXX_OPT) $(OUTPUT_DIR)/lex.ptxinfo_.c -o $(OUTPUT_DIR)/lex.ptxinfo_.o

$(OUTPUT_DIR)/ptx.tab.c: ptx.y
	bison --name-prefix=ptx_ -v -d ptx.y --file-prefix=$(OUTPUT_DIR)/ptx

$(OUTPUT_DIR)/ptxinfo.tab.c: ptxinfo.y
	bison --name-prefix=ptxinfo_ -v -d ptxinfo.y --file-prefix=$(OUTPUT_DIR)/ptxinfo

$(OUTPUT_DIR)/lex.ptx_.c: ptx.l
	flex --outfile=$(OUTPUT_DIR)/lex.ptx_.c ptx.l 

$(OUTPUT_DIR)/lex.ptxinfo_.c: ptxinfo.l
	flex --outfile=$(OUTPUT_DIR)/lex.ptxinfo_.c ptxinfo.l 

clean:
	rm -f *~ *.o *.gcda *.gcno *.gcov libgpgpu_ptx_sim.a \
		ptx.tab.h ptx.tab.c ptx.output lex.ptx_.c \
		ptxinfo.tab.h ptxinfo.tab.c ptxinfo.output lex.ptxinfo_.c \
		instructions.h ptx_parser_decode.def directed_tests.log 
	rm -f $(OUTPUT_DIR)/decuda_pred_table/*.o
	rm -f $(OUTPUT_DIR)/Makefile.makedepend $(OUTPUT_DIR)/Makefile.makedepend.bak

$(OUTPUT_DIR)/%.o: %.c
	$(CPP) -c $(OPT) $< -o $(OUTPUT_DIR)/$*.o
$(OUTPUT_DIR)/%.o: %.cc
	$(CPP) -c $(CXX_OPT) $< -o $(OUTPUT_DIR)/$*.o

$(OUTPUT_DIR)/rtcore_v05_typed_node_kernel.o: CXX_OPT += -ffp-contract=off
$(OUTPUT_DIR)/rtcore_v05_typed_stack_kernel.o: CXX_OPT += -ffp-contract=off -fno-fast-math
$(OUTPUT_DIR)/rtcore_v05_typed_primitive_kernel.o: CXX_OPT += -ffp-contract=off -fno-fast-math
$(OUTPUT_DIR)/rtcore_v05_typed_instance_kernel.o: CXX_OPT += -ffp-contract=off -fno-fast-math
$(OUTPUT_DIR)/rtcore_v05_typed_blas_decode_context.o: CXX_OPT += -ffp-contract=off -fno-fast-math

$(OUTPUT_DIR)/instructions.h: instructions.cc
	@touch $*.h
	@chmod +w $*.h
	@echo "// DO NOT EDIT THIS FILE! IT IS AUTOMATICALLY GENERATED BY THE MAKEFILE (see target for instructions.h)" > $*.h
	@echo "#include \"ptx_ir.h\"" >> $*.h
	@echo "#ifndef instructions_h_included" >> $*.h
	@echo "#define instructions_h_included" >> $*.h
	@cat $< | grep "_impl(" | sed 's/{.*//' | sed 's/$$/;/' >> $*.h
	@echo "#endif" >> $*.h
	@chmod -w $*.h
	@echo "created $(OUTPUT_DIR)/instructions.h"

$(OUTPUT_DIR)/ptx_parser_decode.def: $(OUTPUT_DIR)/ptx.tab.c
	awk '/^[[:space:]]*[A-Za-z_][A-Za-z0-9_]*[[:space:]]*=[[:space:]]*-?[0-9]+,/{name=$$1; printf("DEF(%s,\"%s\")\n", name, name);}' \
		$(OUTPUT_DIR)/ptx.tab.h > $(OUTPUT_DIR)/ptx_parser_decode.def

$(OUTPUT_DIR)/instructions.o: $(OUTPUT_DIR)/instructions.h $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/cuda_device_printf.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/vulkan_ray_tracing.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/intersection_table.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/astc_decomp.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/gpgpusim_calls_from_mesa.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/ptx_ir.o: $(OUTPUT_DIR)/ptx.tab.c $(OUTPUT_DIR)/ptx_parser_decode.def
$(OUTPUT_DIR)/ptx_loader.o: $(OUTPUT_DIR)/ptx.tab.c $(OUTPUT_DIR)/ptx_parser_decode.def
$(OUTPUT_DIR)/ptx_parser.o: $(OUTPUT_DIR)/ptx.tab.c $(OUTPUT_DIR)/ptx_parser_decode.def
$(OUTPUT_DIR)/ptxinfo.tab.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/ptx-stats.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/ptx_sim.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/cuda-sim.o: $(OUTPUT_DIR)/ptx.tab.c $(SIM_OBJ_FILES_DIR)/detailed_version
$(OUTPUT_DIR)/lex.ptxinfo_.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/lex.ptx_.o: $(OUTPUT_DIR)/ptx.tab.c
$(OUTPUT_DIR)/cuda_device_runtime.o: $(OUTPUT_DIR)/ptx.tab.c

include $(OUTPUT_DIR)/Makefile.makedepend
