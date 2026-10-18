#!/usr/bin/env python3
"""Exercise the real optional RT detail observer without a GPU workload."""
import json
import os
from pathlib import Path
import subprocess
import tempfile

from parse_host_sim_profile import parse_log


PROBE = r'''
#include "host_sim_profile.h"
#include <assert.h>
#include <stdio.h>
using namespace host_sim_profile;
void early(unsigned owner) {
  rt_detail_scope sample(owner, RT_DETAIL_NODE_ACCEPT);
  volatile unsigned sum = 0;
  for (unsigned i = 0; i < 1000; ++i) sum += i;
  return;
}
int main() {
  reset(1, 1, 1, 1);
  for (unsigned c = 0; c < 64; ++c) {
    begin_window_worker_cycle(0, c);
    {
      rt_detail_scope outer(0, RT_DETAIL_COMMON_CALL);
      rt_detail_scope inner(0, RT_DETAIL_COMMON_BODY);
      early(0);
      // Invalid observation ownership must neither assert nor add a call.
      early(99);
      assert(rt_detail_offer_depth == 0);
      {
        rt_detail_offer_context offer;
        if (rt_detail_gate && sample_scope_active(SAMPLE_FUNCTION_UNIT))
          assert(rt_detail_offer_depth == 1);
        {
          rt_detail_offer_context nested;
          if (rt_detail_gate && sample_scope_active(SAMPLE_FUNCTION_UNIT))
            assert(rt_detail_offer_depth == 2);
          rt_detail_scope ack(0, RT_DETAIL_CONTEXT_ACK_OFFER);
        }
      }
      assert(rt_detail_offer_depth == 0);
      { rt_detail_scope response(0, RT_DETAIL_CONTEXT_ACK); }
    }
    end_window_worker_cycle();
  }
  report(stdout);
}
'''


def main():
    source = Path(__file__).resolve().parents[1] / "src/gpgpu-sim"
    with tempfile.TemporaryDirectory(prefix="host-rt-detail-") as directory:
        temp = Path(directory)
        cpp, binary = temp / "probe.cc", temp / "probe"
        cpp.write_text(PROBE)
        subprocess.run(["g++", "-std=c++14", "-O2", "-I", str(source),
                        str(cpp), str(source / "host_sim_profile.cc"),
                        "-o", str(binary)], check=True)
        base_env = {k: v for k, v in os.environ.items()
                    if not k.startswith("VULKAN_SIM_")}
        base_env.update(VULKAN_SIM_HOST_PROFILE="1",
                        VULKAN_SIM_HOST_PROFILE_MODE="window",
                        VULKAN_SIM_HOST_PROFILE_PERIOD="4")
        for gate in ("0", "1"):
            env = dict(base_env, VULKAN_SIM_HOST_RT_DETAIL=gate)
            output = subprocess.check_output([str(binary)], env=env, text=True)
            records, _ = parse_log(output.splitlines())
            detail = {r["name"]: r for r in records
                      if r.get("kind") == "window_rt_detail_stage"}
            if gate == "0":
                assert not detail and "rt_detail_stage" not in output
                continue
            assert len(detail) == 13
            calls = detail["common_body"]["calls"]
            assert calls > 0
            for name in ("node_accept", "context_ack_offer", "context_ack_handler"):
                assert detail[name]["calls"] == calls, name
            assert (detail["common_call"]["cpu_ns"] >=
                    detail["common_body"]["cpu_ns"] >=
                    detail["node_accept"]["cpu_ns"])
    print(json.dumps(dict(status="pass", sampled_calls=calls,
        checks=["owner_guard", "early_return", "inclusive_containment",
                "nested_offer_context", "disabled_emission"])))


if __name__ == "__main__":
    main()
