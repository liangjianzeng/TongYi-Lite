// strata_cl_force.hpp — force-include 伞头（CMake 重复 token 去重面规避：单 -include  token）。
// Tier B 面 = cpu guards；opencl 档（STRATA_BACKEND_OPENCL）追加 cl dispatch 面。
#include "strata_cpu_guards.hpp"
#ifdef STRATA_BACKEND_OPENCL
#include "strata_cl_dispatch.hpp"
#endif
