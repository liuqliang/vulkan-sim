#ifndef RTCORE_PROCEDURAL_REPORT_EFFECTS_H
#define RTCORE_PROCEDURAL_REPORT_EFFECTS_H

namespace rtcore {

enum procedural_anyhit_decision {
  RTCORE_PROCEDURAL_ANYHIT_ACCEPT = 0,
  RTCORE_PROCEDURAL_ANYHIT_IGNORE,
  RTCORE_PROCEDURAL_ANYHIT_TERMINATE,
};

struct procedural_report_effect_plan {
  bool commit_candidate;
  bool restore_committed_attributes;
  bool terminate_search;
  bool report_result;
};

inline procedural_report_effect_plan plan_procedural_report_effect(
    procedural_anyhit_decision decision) {
  procedural_report_effect_plan plan = {};
  plan.commit_candidate = decision != RTCORE_PROCEDURAL_ANYHIT_IGNORE;
  plan.restore_committed_attributes =
      decision == RTCORE_PROCEDURAL_ANYHIT_IGNORE;
  plan.terminate_search =
      decision == RTCORE_PROCEDURAL_ANYHIT_TERMINATE;
  plan.report_result = plan.commit_candidate;
  return plan;
}

// HitT and AttributeT deliberately remain Profile-local types. The shared
// semantic rule is whole-object replacement/preservation, not a public layout.
template <typename HitT, typename AttributeT>
inline procedural_report_effect_plan apply_procedural_report_effect(
    procedural_anyhit_decision decision, const HitT &candidate_hit,
    const AttributeT &candidate_attributes, HitT *committed_hit,
    AttributeT *committed_attributes) {
  const procedural_report_effect_plan plan =
      plan_procedural_report_effect(decision);
  if (plan.commit_candidate) {
    *committed_hit = candidate_hit;
    *committed_attributes = candidate_attributes;
  }
  return plan;
}

}  // namespace rtcore

#endif  // RTCORE_PROCEDURAL_REPORT_EFFECTS_H
