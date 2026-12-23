/* Offline NVK compiler for Vulkan-Sim RT pipeline stages. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "compiler/spirv/nir_spirv.h"
#include "nir.h"
#include "nvk_device.h"
#include "vsim/include/vsim_rt_target.h"
#include "nvk_physical_device.h"
#include "nvk_shader.h"
#include "vk_pipeline.h"
#include "vk_shader.h"
#include "vk_shader_module.h"
#include "vulkan/vk_icd.h"

#define TRY(call)                                    \
  do {                                               \
    VkResult r = (call);                             \
    if (r != VK_SUCCESS) {                           \
      fprintf(stderr, "%s returned %d\n", #call, r); \
      return 1;                                      \
    }                                                \
  } while (0)
#define INSTANCE_PROC(n) \
  ((PFN_vk##n)vk_icdGetInstanceProcAddr(instance, "vk" #n))

#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#include "nak.h"
#include "nir_builder.h"

#include "vsim_nir_rt.h"
#include "vsim_nir_rt_abi.h"

static bool dump(const char *path, nir_shader *nir) {
  FILE *file = fopen(path, "wx");
  if (!file) return false;
  nir_print_shader(nir, file);
  return fclose(file) == 0;
}

static bool compile_part(nir_shader *nir, const struct nak_compiler *nak,
                         unsigned part, unsigned *frame_bytes, unsigned *outgoing,
                         const abi_pipeline *layout,
                         const vsim_rt_interface *iface) {
  /* Generic NIR call intrinsics assume a payload deref in alias analyses.
   * At this point it is the computed 64-bit address in the resident arena. */
  nir_function_impl *impl = nir_shader_get_entrypoint(nir);
  nir_foreach_block(block, impl) {
    nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_intrinsic) continue;
      nir_intrinsic_instr *in = nir_instr_as_intrinsic(instr);
      /* Packing is per call site. A later call with no live values can
       * leave scratch_size smaller than an earlier suspended frame. */
      if (nir_intrinsic_has_stack_size(in))
        *frame_bytes = MAX2(*frame_bytes, nir_intrinsic_stack_size(in));
      if (in->intrinsic == nir_intrinsic_rt_trace_ray)
        in->intrinsic = nir_intrinsic_vsim_rt_trace;
      else if (in->intrinsic == nir_intrinsic_rt_execute_callable)
        in->intrinsic = nir_intrinsic_vsim_rt_callable;
    }
  }
  if (layout && !vsim_nir_lower_abi_part(nir, layout, iface)) return false;
  *outgoing = MAX2(*outgoing, vsim_nir_outgoing_bytes(nir));
  char name[48];
  snprintf(name, sizeof(name), "part-%u.nir", part);
  if (!dump(name, nir)) return false;
  snprintf(name, sizeof(name), "part-%u", part);
  if (setenv("VSIM_NVK_EXPORT", name, 1) != 0) return false;
  /* The Vulkan-facing shader retains its RT stage until all continuation
   * decisions have been made. NAK uses its compute execution envelope. */
  nir->info.stage = MESA_SHADER_COMPUTE;
  memset(&nir->info.cs, 0, sizeof(nir->info.cs));
  nir->info.workgroup_size[0] = 32;
  nir->info.workgroup_size[1] = nir->info.workgroup_size[2] = 1;
  return nak_vsim_compile_rt_part(nir, nak);
}

static abi_pipeline pipeline;
static bool session;
static struct pending_stage {
  nir_shader *nir;
  const struct nvk_physical_device *physical;
  VkDevice dev;
  VkInstance instance;
  char *directory;
  vsim_rt_interface iface;
} jobs[20];

static int finish_stage(nir_shader *nir,
                        const struct nvk_physical_device *physical,
                        unsigned stage_bit, const abi_pipeline *layout,
                        const vsim_rt_interface *iface) {
  if (layout) vsim_nir_shader_abi(nir, layout);
  nir_lower_shader_calls_options lower = {
      .address_format = nir_address_format_32bit_offset,
      .stack_alignment = 16,
      .localized_loads = true,
  };
  nir_shader **resumes = NULL;
  uint32_t count = 0;
  nir_lower_shader_calls(nir, &lower, &resumes, &count, nir);
  unsigned scratch = 0, outgoing = 0;
  for (unsigned i = 0; i <= count; ++i) {
    nir_shader *part = i ? resumes[i - 1] : nir;
    scratch = MAX2(scratch, part->scratch_size);
    if (!compile_part(part, physical->nak, i, &scratch, &outgoing, layout, iface))
      return 1;
  }
  unsigned parts = count + 1;
  if (layout &&
      strtoul(getenv("VSIM_NVK_SESSION_STAGE"), NULL, 10) == layout->id[0]) {
    /* These entries execute inside an ordinary CALL, including publication
     * of a null Any-Hit acceptance or a null Intersection rejection. */
    for (unsigned role = 0; role < 2; role++) {
      nir_shader *empty = vsim_nir_null_shader(nir->options, role != 0);
      bool ok =
          compile_part(empty, physical->nak, parts++, &scratch, &outgoing, NULL, NULL);
      ralloc_free(empty);
      if (!ok) return 1;
    }
  }
  FILE *parameters = fopen("parameters", "wx");
  if (!parameters || !vsim_nir_write_parameters(parameters, outgoing, layout && layout->record_index) || fclose(parameters))
    return 1;
  FILE *manifest = fopen("stage", "wx");
  if (!manifest) return 1;
  fprintf(manifest,
          "stage %u\nsm %u\nparts %u\nshader_parts %u\nabi_version %u\nscratch "
          "%u\n",
          stage_bit, physical->info.sm, parts, count + 1, layout ? 1u : 0u,
          scratch);
  fprintf(manifest, "record_bytes %u\n", iface->record_bytes);
  if (fclose(manifest)) return 1;
  ralloc_free(nir);
  return 0;
}

static int finish_pipeline(void) {
  for (unsigned i = 0; i < pipeline.count; i++) {
    struct pending_stage *j = &jobs[i];
    char id[16];
    snprintf(id, sizeof(id), "%u", pipeline.id[i]);
    if (chdir(j->directory) || setenv("VSIM_NVK_SESSION_STAGE", id, 1) ||
        finish_stage(j->nir, j->physical, pipeline.stage[i], &pipeline,
                     &j->iface)) {
      fprintf(stderr, "NVK_SIM_COMPILE_ERROR stage=%s type=0x%x phase=finish_stage\n",
              id, pipeline.stage[i]);
      return 1;
    }
    VkInstance instance = j->instance;
    PFN_vkDestroyDevice destroy = (PFN_vkDestroyDevice)INSTANCE_PROC(
        GetDeviceProcAddr)(j->dev, "vkDestroyDevice");
    destroy(j->dev, NULL);
    INSTANCE_PROC(DestroyInstance)(instance, NULL);
    free(j->directory);
  }
  return 0;
}

static bool read_specialization(const char *path, VkSpecializationInfo *out) {
  char name[4096];
  if (snprintf(name, sizeof(name), "%s.spec", path) >= sizeof(name)) return false;
  FILE *f = fopen(name, "rb");
  if (!f) return errno == ENOENT;
  uint32_t header[2];
  bool ok = fread(header, sizeof(header), 1, f) == 1 &&
            header[0] && header[1] && !fseek(f, 0, SEEK_END) &&
            ftell(f) == 8 + 12ull * header[0] + header[1] && !fseek(f, 8, SEEK_SET);
  VkSpecializationMapEntry *map = ok ? calloc(header[0], sizeof(*map)) : NULL;
  void *data = map ? malloc(header[1]) : NULL;
  ok = data != NULL;
  for (unsigned i = 0; ok && i < header[0]; ++i) {
    uint32_t e[3];
    ok = fread(e, sizeof(e), 1, f) == 1 && e[1] < header[1] && e[2] &&
         e[2] <= header[1] - e[1];
    if (ok) map[i] = (VkSpecializationMapEntry){e[0], e[1], e[2]};
  }
  ok = ok && fread(data, header[1], 1, f) == 1;
  fclose(f);
  if (ok) *out = (VkSpecializationInfo){header[0], map, header[1], data};
  else { free(data); free(map); }
  return ok;
}

static int compile_stage(int argc, char **argv) {
  if (argc != 5) {
    fprintf(stderr,
            "usage: nvk-vsim-rt STAGE ENTRY MODULE.spv NEW_OUTPUT_DIRECTORY\n");
    return 2;
  }
  const unsigned stage_bit = strtoul(argv[1], NULL, 10);
  FILE *f = fopen(argv[3], "rb");
  if (!f || fseek(f, 0, SEEK_END)) return 1;
  long length = ftell(f);
  if (length < 20 || length % 4 || fseek(f, 0, SEEK_SET)) return 1;
  uint32_t *words = malloc(length);
  if (!words || fread(words, 1, length, f) != (size_t)length || fclose(f))
    return 1;

  if (words[0] != 0x07230203 || mkdir(argv[4], 0777) != 0 ||
      chdir(argv[4]) != 0) {
    perror("RT stage output or SPIR-V");
    return 1;
  }
  VkInstance instance = VK_NULL_HANDLE;
  VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                           .apiVersion = VK_API_VERSION_1_2};
  VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                              .pApplicationInfo = &app};
  TRY(INSTANCE_PROC(CreateInstance)(&ici, NULL, &instance));
  uint32_t n = 1;
  VkPhysicalDevice gpu;
  TRY(INSTANCE_PROC(EnumeratePhysicalDevices)(instance, &n, &gpu));
  if (n != 1) return 1;
  uint32_t families = 0, family = UINT32_MAX;
  INSTANCE_PROC(GetPhysicalDeviceQueueFamilyProperties)(gpu, &families, NULL);
  VkQueueFamilyProperties *props = calloc(families, sizeof(*props));
  INSTANCE_PROC(GetPhysicalDeviceQueueFamilyProperties)(gpu, &families, props);
  for (unsigned i = 0; i < families; ++i) {
    if (props[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
      family = i;
      break;
    }
  }
  free(props);
  if (family == UINT32_MAX) return 1;
  float priority = 1.0;
  VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = family,
      .queueCount = 1,
      .pQueuePriorities = &priority};
  VkDeviceCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                           .queueCreateInfoCount = 1,
                           .pQueueCreateInfos = &qi};
  VkDevice hdev;
  TRY(INSTANCE_PROC(CreateDevice)(gpu, &ci, NULL, &hdev));
  struct vk_device *dev = vk_device_from_handle(hdev);
  if (dev->shader_ops != &nvk_device_shader_ops) return 1;

  VkShaderModuleCreateInfo module = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = length,
      .pCode = words};
  VkPipelineShaderStageCreateInfo stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .pNext = &module,
      .stage = stage_bit,
      .pName = argv[2]};
  VkSpecializationInfo spec = {0};
  if (!read_specialization(argv[3], &spec)) return 1;
  if (spec.mapEntryCount) stage.pSpecializationInfo = &spec;
  gl_shader_stage gl_stage = vk_to_mesa_shader_stage(stage.stage);
  struct vk_pipeline_robustness_state rs = {0};
  vk_pipeline_robustness_state_fill(dev, &rs, NULL, stage.pNext);
  const nir_shader_compiler_options *opts =
      dev->shader_ops->get_nir_options(dev->physical, gl_stage, &rs);
  struct spirv_to_nir_options spirv_opts =
      dev->shader_ops->get_spirv_options(dev->physical, gl_stage, &rs);
  spirv_opts.vsim_rt_atomics = true;
  nir_shader *nir = NULL;
  TRY(vk_pipeline_shader_stage_to_nir(dev, 0, &stage, &spirv_opts, opts, NULL,
                                      &nir));
  if (!nir || nir->info.stage != gl_stage) return 1;
  const struct nvk_physical_device *physical =
      nvk_device_physical(nvk_device_from_handle(hdev));
  if (physical->info.sm != VSIM_RT_SM || physical->info.chipset != VSIM_RT_CHIPSET ||
      gl_stage < MESA_SHADER_RAYGEN ||
      gl_stage > MESA_SHADER_CALLABLE) {
    fprintf(stderr, "unsupported Simulator target SM%u/stage %u\n",
            physical->info.sm, gl_stage);
    return 1;
  }
  vsim_rt_interface iface = {0};
  /* Capture the declared SPIR-V layout before optimizing field offsets. */
  nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
    nir_foreach_instr(instr, block) {
      if (instr->type != nir_instr_type_deref) continue;
      nir_deref_instr *d = nir_instr_as_deref(instr);
      if (d->deref_type != nir_deref_type_cast ||
          d->parent.ssa->parent_instr->type != nir_instr_type_intrinsic ||
          nir_instr_as_intrinsic(d->parent.ssa->parent_instr)->intrinsic !=
              nir_intrinsic_load_shader_record_ptr) continue;
      unsigned bytes = glsl_get_explicit_size(d->type, false);
      if (!bytes || bytes > UINT32_MAX - 32) return 1;
      iface.record_bytes = MAX2(iface.record_bytes, bytes);
    }
  }
  if (!session && iface.record_bytes) {
    fprintf(stderr, "SBT record addressing requires a linked RT pipeline (--session)\n");
    return 1;
  }
  dev->shader_ops->preprocess_nir(dev->physical, nir, &rs);
  if (nir->info.stage != gl_stage || !vsim_nir_lower_rt(nir, &iface) ||
      !dump("abi.nir", nir))
    return 1;
  free((void *)spec.pMapEntries);
  free((void *)spec.pData);
  free(words);
  if (session) {
    if (pipeline.count >= ARRAY_SIZE(jobs)) return 1;
    unsigned i = pipeline.count++;
    pipeline.stage[i] = stage_bit;
    pipeline.record_index |= iface.record_bytes && gl_stage != MESA_SHADER_RAYGEN;
    pipeline.id[i] = strtoul(getenv("VSIM_NVK_SESSION_STAGE"), NULL, 10);
    jobs[i] = (struct pending_stage){.nir = nir,
                                     .physical = physical,
                                     .dev = hdev,
                                     .instance = instance,
                                     .directory = strdup(argv[4]),
                                     .iface = iface};
    if (!jobs[i].directory) return 1;
    pipeline.attr_bytes = MAX2(pipeline.attr_bytes, iface.attr_bytes);
    return 0;
  }
  int rc = finish_stage(nir, physical, stage_bit, NULL, &iface);

  PFN_vkDestroyDevice destroy = (PFN_vkDestroyDevice)INSTANCE_PROC(
      GetDeviceProcAddr)(hdev, "vkDestroyDevice");
  destroy(hdev, NULL);
  INSTANCE_PROC(DestroyInstance)(instance, NULL);
  return rc;
}

/* The parent links ABI code only after every SPIR-V stage has been compiled.
 * Requests are NUL-delimited so Vulkan entry points and paths remain literal.
 */
extern int nak_vsim_compile(const char *, const char *);
int main(int argc, char **argv) {
  if (argc != 2 || strcmp(argv[1], "--session"))
    return compile_stage(argc, argv);
  session = true;
  char *cwd = getcwd(NULL, 0);
  if (!cwd) return 1;
  for (;;) {
    char *arg[6] = {0};
    size_t cap = 0;
    if (getdelim(&arg[0], &cap, 0, stdin) < 0) {
      free(arg[0]);
      break;
    }
    bool stage = !strcmp(arg[0], "stage");
    bool finish = !strcmp(arg[0], "finish");
    int count = stage ? 6 : finish ? 1 : 3;
    if (!stage && !finish && strcmp(arg[0], "link")) return 2;
    for (int i = 1; i < count; ++i) {
      cap = 0;
      if (getdelim(&arg[i], &cap, 0, stdin) < 0) return 2;
    }
    int rc;
    if (stage) {
      if (setenv("VSIM_NVK_SESSION_STAGE", arg[1], 1)) return 1;
      rc = compile_stage(5, arg + 1);
      if (rc)
        fprintf(stderr, "NVK_SIM_COMPILE_ERROR stage=%s type=%s phase=spirv_to_rt_nir\n",
                arg[1], arg[2]);
      if (chdir(cwd)) return 1;
    } else if (finish) {
      rc = finish_pipeline();
      if (chdir(cwd)) return 1;
    } else {
      unsetenv("VSIM_NVK_EXPORT");
      rc = nak_vsim_compile(arg[1], arg[2]);
    }
    for (int i = 0; i < count; ++i) free(arg[i]);
    if (rc) return rc;
    if (puts("VSIM_OK") == EOF || fflush(stdout)) return 1;
  }
  free(cwd);
  return 0;
}
