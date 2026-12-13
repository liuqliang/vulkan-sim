# A private ICD sharing libnvk with the normal Nouveau Vulkan driver.
if get_option('vsim-icd')
  if not with_vsim_nak
    error('vsim-icd requires -Dvsim-nak=true')
  endif
  vsim_lib = get_option('vsim-library')
  vsim_embree = get_option('vsim-embree')
  vsim_fs = import('fs')
  if not vsim_fs.is_absolute(vsim_lib) or not vsim_fs.is_file(vsim_lib)
    error('vsim-library must point to the simulator shared library')
  endif
  if not vsim_fs.is_absolute(vsim_embree) or not vsim_fs.is_file(vsim_embree / 'include/embree3/rtcore.h')
    error('vsim-embree must point to an Embree 3 installation')
  endif
  vsim_embree_dep = cc.find_library('embree3', dirs : [vsim_embree / 'lib'])
  vsim_deps = []
  foreach dep : nvk_deps
    vsim_deps += [dep.partial_dependency(compile_args: true, includes: true)]
  endforeach
  vsim_driver = shared_library(
    'vulkan_nvk_sim',
    [nvk_entrypoints[0], sha1_h, 'acceleration.c', 'device.c', 'resources.c',
     'descriptors.c', 'rt.c', 'bvh/vsim_bvh_build.c'],
    link_whole : [libnvk],
    link_args : [ld_args_build_id, ld_args_bsymbolic, ld_args_gc_sections,
                 '-Wl,--wrap=nvk_create_drm_physical_device', vsim_lib],
    link_depends : [vsim_lib],
    include_directories : [inc_gallium, inc_gallium_aux, inc_include, inc_src,
                           include_directories('..', 'bvh', 'include')],
    dependencies : [vsim_deps, vsim_embree_dep, dep_thread],
    c_args : [no_override_init_args, nvk_flags, '-I' + (vsim_embree / 'include')],
    gnu_symbol_visibility : 'hidden',
    build_rpath : vsim_fs.parent(vsim_lib) + ':' + (vsim_embree / 'lib'),
    install : false,
  )
  executable(
    'nvk-vsim-link', 'rt_link.cpp',
    override_options : ['cpp_std=c++17'],
    cpp_args : ['-fexceptions'],
    dependencies : [dependency('nlohmann_json'), dependency('libcrypto')],
    install : false,
  )
  configure_file(
    input : 'nvk_sim.json.in',
    output : 'nvk_sim.json',
    configuration : {'VSIM_LIBRARY': vsim_driver.full_path()},
  )
endif
