"""Single RT state layout. Ordinary Shared memory remains an LSU address space."""
import os


def validate():
    placement = os.environ.get('VULKAN_SIM_RTCORE_V05_PRIVATE_PLACEMENT', '')
    if placement not in ('', 'rtcore_sram'):
        raise ValueError('RT storage requires rtcore_sram (Context480 + Private139); '
                         'Context192/Shared352 is retired: ' + placement)
    for name in ('VULKAN_SIM_RTCORE_V05_CONTEXT480_CANDIDATE',
                 'VULKAN_SIM_RTCORE_V05_PRIVATE139_LIVE_CANDIDATE'):
        if os.environ.get(name, '') not in ('', '1'):
            raise ValueError(name + ' conflicts with the only supported Context480/Private139 layout')
    if os.environ.get('VULKAN_SIM_RTCORE_BACKEND_V1_SHARED_INVERSE', '') not in ('', '0', 'off', 'false', 'no', 'disabled'):
        raise ValueError('Shared traversal-state inverse encoding is retired')


# Physical placement candidate. Logical fields remain Context480/Private139.
def aligned_layout():
    value = os.environ.get('VULKAN_SIM_RTCORE_CONTEXT512_LAYOUT', '0')
    if value not in ('0', '1', ''):
        raise ValueError('VULKAN_SIM_RTCORE_CONTEXT512_LAYOUT must be 0 or 1')
    return value == '1'


def lane_stride():
    return 512 if aligned_layout() else 480


def warp_prefix():
    return 0 if aligned_layout() else 64


def warp_stride():
    return warp_prefix() + 32 * lane_stride()
