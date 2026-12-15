// The GPU module (libkorat-gpu.so, CMakeLists.txt korat_gpu): device, arch, runtime/sched and the codecs' GPU decoders,
// linked whole from their libraries. The trunk asks it which GPU targets it has code for (device::built_archs) when it
// selects the GPU and logs it.
#include "device/gpu.h"
