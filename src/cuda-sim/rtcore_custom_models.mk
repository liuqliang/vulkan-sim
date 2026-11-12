# Optional pinned component models. Runtime selection remains separately off.
# Build directory is produced by tests/rtcore_custom_compute/run.py, never fetched.
RTCORE_CUSTOM_MODELS ?=
RTCORE_VERILATOR_ROOT ?= /opt/verilator/v5.050/share/verilator
CUSTOM_CONFIG := $(OUTPUT_DIR)/rtcore_custom_build_config.h
CUSTOM_ENABLED := $(if $(strip $(RTCORE_CUSTOM_MODELS)),1,0)
$(shell mkdir -p $(OUTPUT_DIR); printf '\043define RTCORE_CUSTOM_MODELS %s\n// model directory: %s\n' $(CUSTOM_ENABLED) '$(RTCORE_CUSTOM_MODELS)' > $(CUSTOM_CONFIG).tmp; cmp -s $(CUSTOM_CONFIG).tmp $(CUSTOM_CONFIG) || cp $(CUSTOM_CONFIG).tmp $(CUSTOM_CONFIG); rm -f $(CUSTOM_CONFIG).tmp)
CXX_OPT += -include $(CUSTOM_CONFIG)
$(OBJS): $(CUSTOM_CONFIG)
ifneq ($(strip $(RTCORE_CUSTOM_MODELS)),)
CUSTOM_INC := $(RTCORE_VERILATOR_ROOT)/include
CXX_OPT += -I$(CUSTOM_INC) -I$(CUSTOM_INC)/vltstd $(foreach k,Aabb Triangle Instance,-I$(RTCORE_CUSTOM_MODELS)/$(k))
CUSTOM_SOURCES := rtcore_custom_compute rtcore_simplified_numeric rtcore_custom_ray_codec rtcore_custom_instance rtcore_custom_node rtcore_custom_triangle
CUSTOM_OBJS := $(foreach s,$(CUSTOM_SOURCES),$(OUTPUT_DIR)/$(s).o)
CUSTOM_LIBS := $(foreach k,Aabb Triangle Instance,$(RTCORE_CUSTOM_MODELS)/$(k)/Vrtc$(k)__ALL.a)
OBJS += $(CUSTOM_OBJS) $(OUTPUT_DIR)/rtcore_custom_models.o $(OUTPUT_DIR)/verilated.o $(OUTPUT_DIR)/verilated_threads.o
$(CUSTOM_OBJS): $(CUSTOM_CONFIG)
$(OUTPUT_DIR)/rtcore_simplified_numeric.o: CXX_OPT += -ffp-contract=off -fno-fast-math
$(OUTPUT_DIR)/rtcore_custom_models.o: $(CUSTOM_LIBS) $(CUSTOM_CONFIG)
	$(CPP) -r -nostdlib -Wl,--whole-archive $(CUSTOM_LIBS) -Wl,--no-whole-archive -o $@
$(OUTPUT_DIR)/verilated.o: $(CUSTOM_INC)/verilated.cpp
	$(CPP) -std=c++14 -O2 -fPIC -pthread -I$(CUSTOM_INC) -I$(CUSTOM_INC)/vltstd -c $< -o $@
$(OUTPUT_DIR)/verilated_threads.o: $(CUSTOM_INC)/verilated_threads.cpp
	$(CPP) -std=c++14 -O2 -fPIC -pthread -I$(CUSTOM_INC) -I$(CUSTOM_INC)/vltstd -c $< -o $@
endif
