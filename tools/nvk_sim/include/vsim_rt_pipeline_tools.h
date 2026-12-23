#ifndef VSIM_RT_PIPELINE_TOOLS_H
#define VSIM_RT_PIPELINE_TOOLS_H
#include "vsim_driver.h"
#include "vsim_rtcore_execution_mode.h"
#include "host_prepare_tools.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <errno.h>
#define VSIM_KHR_CONTINUATION_STACK_DEFAULT_BYTES 4096u
#define VSIM_KHR_CONTINUATION_STACK_MAX_BYTES (1u << 20)
#define VSIM_KHR_CONTINUATION_FRAME_FOOTER_BYTES 8u
#define VSIM_KHR_CALLABLE_DEPTH_CAPACITY 8u

static bool
vsim_khr_continuation_profile_enabled(bool *enabled_out)
{
   const char *gate =
      getenv("VULKAN_SIM_RTCORE_MEGAKERNEL_CONTINUATION_STACK");
   if (!enabled_out)
      return false;
   if (gate && gate[0] && strcmp(gate, "1"))
      return false;
   *enabled_out = true;
   return true;
}

static bool
vsim_khr_continuation_stack_capacity(uint32_t *capacity_out)
{
   const char *text = getenv("VULKAN_SIM_RTCORE_CONTINUATION_STACK_BYTES");
   if (!text || !text[0]) {
      *capacity_out = VSIM_KHR_CONTINUATION_STACK_DEFAULT_BYTES;
      return true;
   }
   char *end = NULL;
   unsigned long value = strtoul(text, &end, 10);
   if (!end || end == text || *end != '\0' || value == 0 ||
       (value & 7u) != 0 || value > VSIM_KHR_CONTINUATION_STACK_MAX_BYTES) {
      return false;
   }
   *capacity_out = (uint32_t)value;
   if (*capacity_out != VSIM_KHR_CONTINUATION_STACK_DEFAULT_BYTES)
      return false;
   return true;
}

static bool
vsim_validate_compiled_continuation_stack(
   const VkRayTracingPipelineCreateInfoKHR *info,
   char shader_paths[20][200],
   uint32_t expected_execution_mode,
   uint32_t *compiled_execution_mode_out,
   struct vsim_continuation *descriptor_out)
{
   if (!compiled_execution_mode_out)
      return false;
   memset(descriptor_out, 0, sizeof(*descriptor_out));
   bool pipeline_mode_seen = false;
   uint32_t pipeline_mode = UINT32_MAX;
   bool continuation_enabled = false;
   if (!vsim_khr_continuation_profile_enabled(&continuation_enabled)) {
      fprintf(stderr,
              "NVK simulator: continuation gate conflicts with the selected Simulator "
              "profile\n");
      return false;
   }
   if (!continuation_enabled)
      return true;

   uint32_t capacity = 0;
   if (!vsim_khr_continuation_stack_capacity(&capacity)) {
      fprintf(stderr,
              "NVK simulator: invalid VULKAN_SIM_RTCORE_CONTINUATION_STACK_BYTES; "
              "expected an 8-byte-aligned integer in [8, 1048576]\n");
      return false;
   }

   uint32_t max_trace_frame = 0;
   uint32_t max_callable_frame = 0;
   uint32_t max_report_frame = 0;
   bool descriptor_seen = false;
   for (uint32_t index = 0; index < info->stageCount; ++index) {
      if (!shader_paths[index][0])
         continue;
      FILE *file = fopen(shader_paths[index], "r");
      if (!file) {
         fprintf(stderr,
                 "NVK simulator: cannot inspect compiled continuation profile %s\n",
                 shader_paths[index]);
         return false;
      }
      char line[1024];
      bool execution_mode_seen = false;
      while (fgets(line, sizeof(line), file)) {
         char *mode_marker = strstr(line, "rtcore_execution_mode mode=");
         if (mode_marker) {
            char mode_name[32] = {0};
            uint32_t parsed_mode = UINT32_MAX;
            if (execution_mode_seen ||
                sscanf(mode_marker, "rtcore_execution_mode mode=%31s",
                       mode_name) != 1 ||
                !vsim_rtcore_execution_mode_parse(mode_name, &parsed_mode) ||
                parsed_mode != expected_execution_mode ||
                (pipeline_mode_seen && pipeline_mode != parsed_mode)) {
               fclose(file);
               fprintf(stderr,
                       "NVK simulator: RTcore compiled artifact mode mismatch\n");
               return false;
            }
            pipeline_mode = parsed_mode;
            pipeline_mode_seen = true;
            execution_mode_seen = true;
         }
         char *descriptor_marker = strstr(
            line, "rtcore_continuation_resource_descriptor version=");
         if (descriptor_marker) {
            struct vsim_continuation parsed = {0};
            unsigned frozen = 0;
            if (sscanf(descriptor_marker,
                       "rtcore_continuation_resource_descriptor version=%u "
                       "trace_depth=%u callable_depth=%u report_depth=%u "
                       "trace_frame_bytes=%u callable_frame_bytes=%u "
                       "report_frame_bytes=%u stack_bytes_per_lane=%u "
                       "ccs_depth_class=%u compile_time_frozen=%u",
                       &parsed.version, &parsed.trace_depth,
                       &parsed.callable_depth, &parsed.report_depth,
                       &parsed.trace_frame_bytes,
                       &parsed.callable_frame_bytes,
                       &parsed.report_frame_bytes,
                       &parsed.stack_bytes_per_lane,
                       &parsed.ccs_depth_class, &frozen) != 10 ||
                frozen != 1) {
               fclose(file);
               fprintf(stderr,
                       "NVK simulator: malformed compiled continuation resource "
                       "descriptor\n");
               return false;
            }
            if (!descriptor_seen) {
               *descriptor_out = parsed;
               descriptor_seen = true;
            } else if (memcmp(descriptor_out, &parsed, sizeof(parsed))) {
               fclose(file);
               fprintf(stderr,
                       "NVK simulator: inconsistent continuation resource descriptors "
                       "across pipeline shaders\n");
               return false;
            }
         }
         char *marker = strstr(line, "rtcore_continuation_push site=");
         if (!marker)
            continue;
         unsigned site = 0;
         unsigned frame_bytes = 0;
         char kind[16] = {0};
         if (sscanf(marker,
                    "rtcore_continuation_push site=%u kind=%15s "
                    "frame_bytes=%u",
                    &site, kind, &frame_bytes) != 3 ||
             frame_bytes < VSIM_KHR_CONTINUATION_FRAME_FOOTER_BYTES ||
             (frame_bytes & 7u) != 0) {
            fclose(file);
            fprintf(stderr,
                    "NVK simulator: malformed compiled continuation frame marker\n");
            return false;
         }
         if (!strcmp(kind, "trace"))
            max_trace_frame = MAX2(max_trace_frame, frame_bytes);
         else if (!strcmp(kind, "callable"))
            max_callable_frame = MAX2(max_callable_frame, frame_bytes);
         else if (!strcmp(kind, "report"))
            max_report_frame = MAX2(max_report_frame, frame_bytes);
         else {
            fclose(file);
            fprintf(stderr,
                    "NVK simulator: unknown compiled continuation frame kind %s\n",
                    kind);
            return false;
         }
      }
      if (!execution_mode_seen) {
         fclose(file);
         fprintf(stderr, "NVK simulator: RTcore compiled artifact has no mode marker\n");
         return false;
      }
      fclose(file);
   }
   if (!pipeline_mode_seen)
      return false;
   *compiled_execution_mode_out = pipeline_mode;

   if (!descriptor_seen || descriptor_out->version != 1) {
      fprintf(stderr,
              "NVK simulator: missing or unsupported compiled continuation resource "
              "descriptor\n");
      return false;
   }
   const uint32_t expected_trace_depth =
      max_trace_frame ? info->maxPipelineRayRecursionDepth : 0;
   const uint32_t expected_callable_depth =
      max_callable_frame ? VSIM_KHR_CALLABLE_DEPTH_CAPACITY : 0;
   const uint32_t expected_report_depth = max_report_frame ? 1 : 0;
   const uint64_t required =
      (uint64_t)expected_trace_depth * max_trace_frame +
      (uint64_t)expected_callable_depth * max_callable_frame +
      (uint64_t)expected_report_depth * max_report_frame;
   uint32_t expected_ccs_class = 0;
   uint32_t max_depth = MAX2(expected_trace_depth,
                             MAX2(expected_callable_depth,
                                  expected_report_depth));
   if (max_depth) {
      expected_ccs_class = 1;
      while (expected_ccs_class < max_depth)
         expected_ccs_class <<= 1;
   }
   if (required > capacity || required > UINT32_MAX ||
       descriptor_out->trace_depth != expected_trace_depth ||
       descriptor_out->callable_depth != expected_callable_depth ||
       descriptor_out->report_depth != expected_report_depth ||
       descriptor_out->trace_frame_bytes != max_trace_frame ||
       descriptor_out->callable_frame_bytes != max_callable_frame ||
       descriptor_out->report_frame_bytes != max_report_frame ||
       descriptor_out->stack_bytes_per_lane != required ||
       descriptor_out->ccs_depth_class != expected_ccs_class) {
      fprintf(stderr,
              "NVK simulator: RTCORE_KHR_PIPELINE_STACK_CONFIG required_bytes=%llu "
              "capacity_bytes=%u trace_frame_bytes=%u trace_depth=%u "
              "callable_frame_bytes=%u callable_depth=%u "
              "report_frame_bytes=%u validated=0 "
              "reason=compiled_descriptor_mismatch_or_capacity_exceeded\n",
              (unsigned long long)required, capacity, max_trace_frame,
              expected_trace_depth, max_callable_frame,
              expected_callable_depth, max_report_frame);
      return false;
   }
   printf("NVK simulator: RTCORE_KHR_PIPELINE_STACK_CONFIG required_bytes=%llu "
          "compile_ceiling_bytes=%u trace_frame_bytes=%u trace_depth=%u "
          "callable_frame_bytes=%u callable_depth=%u "
          "report_frame_bytes=%u ccs_depth_class=%u "
          "descriptor_version=%u compile_time_frozen=1 validated=1\n",
          (unsigned long long)required, capacity, max_trace_frame,
          expected_trace_depth, max_callable_frame,
          expected_callable_depth, max_report_frame,
          descriptor_out->ccs_depth_class, descriptor_out->version);
   return true;
}


static bool vsim_prepare_spirv_stage(const void *data, size_t size, unsigned stage_flag,
                                     const char *entry, const char *stage_name, unsigned id,
                                     bool referenced, char *shader_path, size_t path_size,
                                     const char *directory)
{
   const char *sim = getenv("GPGPUSIM_ROOT");
   if (!sim) return false;
   char work[512], spv[640], tool[1024], stage_arg[16], id_arg[16];
   snprintf(id_arg, sizeof(id_arg), "%u", id);
   snprintf(stage_arg, sizeof(stage_arg), "%u", stage_flag);
   size_t length = strlen(directory);
   if (!length || directory[length-1] != '/' ||
       snprintf(work, sizeof(work), "%.*s.nvk", (int)length-1, directory) >= sizeof(work) ||
       snprintf(spv, sizeof(spv), "%s/stage-%u.spv", work, id) >= sizeof(spv) ||
       snprintf(tool, sizeof(tool), "%s/tools/nak_rt/rt_stage.py", sim) >= sizeof(tool) ||
       snprintf(shader_path, path_size, "%s%s_%u.ptx", directory, stage_name, id) >= path_size)
      return false;
   if (mkdir(work, 0777) && errno != EEXIST) return false;
   FILE *f = fopen(spv, "wbx");
   if (!f) return false;
   bool complete = fwrite(data, 1, size, f) == size;
   if (fclose(f) || !complete) return false;
   // Keep the complete input capture, but issue no compiler request for a hole.
   if (!referenced) {
      shader_path[0] = '\0';
      return true;
   }
   char *argv[] = {"python3", "-B", tool, stage_arg, (char *)entry,
                   spv, id_arg, shader_path, NULL};
   return vsim_run_prepare_tool(argv) == 0;
}
#endif
