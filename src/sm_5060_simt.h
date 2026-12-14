#ifndef SM_5060_SIMT_H
#define SM_5060_SIMT_H

#include <algorithm>

namespace sm_5060_simt {
// A functional path change and a compiled control instruction are distinct.
// E.g. the final iteration of a uniform loop can still execute BSYNC.
enum class event { none, split, park, resume, uniform };
enum class marker { none, branch, fallthrough_sync, join_sync };

struct control {
  marker kind;
  unsigned wait;
  control(marker k = marker::none, unsigned w = 5) : kind(k), wait(w) {}
};

struct action {
  event kind;
  unsigned hold;     // minimum spacing, overlaps normal instruction readiness
  unsigned prepare;  // nonzero for a new fetch, excludes lookup and service
  action(event k = event::none, unsigned h = 0, unsigned p = 0)
      : kind(k), hold(h), prepare(p) {}
};

inline action resolve(event change, control op, bool sequential) {
  const bool sync = op.kind == marker::join_sync ||
                    (op.kind == marker::fallthrough_sync && sequential);
  if (change == event::split) {
    const unsigned w = op.kind == marker::branch ? op.wait : 5;
    return action(change, std::max(w, w < 5 ? 10u : 7u));
  }
  if (change == event::park) return action(change, 0, 6);
  if (change == event::resume || sync) {
    const unsigned w = sync ? op.wait : 5;
    return action(change == event::resume ? change : event::uniform,
                  w, w < 5 ? 6 : 3);
  }
  return action(event::none, op.kind == marker::branch ? op.wait : 0);
}
}  // namespace sm_5060_simt
#endif
