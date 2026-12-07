#pragma once
#include <cuda.h>



struct HitgroupData {
    CUdeviceptr vertices;
    CUdeviceptr indices;
};