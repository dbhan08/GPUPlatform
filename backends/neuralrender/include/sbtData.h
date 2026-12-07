#pragma once

#include "mesh.h"
#include <cuda.h>


#include <cstdint>

struct HitgroupData {
    CUdeviceptr vertices;
    CUdeviceptr indices;
};