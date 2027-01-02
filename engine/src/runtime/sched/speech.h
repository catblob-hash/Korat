

#pragma once
#include "arch/speech.h"
#include "arch/transducer.h"

namespace korat::sched {

void speech_plan(kern::RelAttn& a);
void speech_plan(kern::ConvMid& a);
void speech_plan(kern::NormPair& a);
void speech_plan(kern::Transducer& a);

struct SpeechKnobs { int rel_nw = 0, mid_rows = 0, mid_nw = 0, pair_rows = 0, pair_nw = 0, trans_window = 0, trans_groups = 0; };
extern SpeechKnobs speech_try;

}
