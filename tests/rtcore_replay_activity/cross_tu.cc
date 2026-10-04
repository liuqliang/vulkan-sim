#include "rtcore_replay_activity.h"
void cross_translation_unit() {
  rtcore::replay_activity::add(rtcore::replay_activity::issued);
}
