#pragma once
// Delta D4: CPU-tier mma.h stub. The wmma surface of mma.h is only consumed under
// L32_VOLTA_PATH (undefined on CPU/Android builds), and the amdgcn wmma builtins in
// ling32_dev.cuh are guarded by __GFX11__/__GFX12__, so an empty namespace suffices here.
namespace nvcuda {}