

#pragma once
#include "arch/conv_lds.h"
#include "arch/vision.h"

namespace korat::sched {

kern::VisPlan vis_plan(const kern::FnArgs& a);
kern::VisPlan vis_plan(const kern::ResizeArgs& a);
kern::VisPlan vis_plan(const kern::D2SArgs& a);
kern::VisPlan vis_plan(const kern::PoolArgs& a);
kern::VisPlan vis_plan(const kern::GConvArgs& a);
kern::VisPlan vis_plan(const kern::SampleArgs& a);
kern::VisPlan vis_plan(const kern::RoiArgs& a);

kern::ConvLdsPlan conv_lds(const kern::ConvParams& p, const kern::ResizeArgs* r, const kern::GConvArgs* d);

}
