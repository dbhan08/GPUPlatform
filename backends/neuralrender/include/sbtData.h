#pragma once
#include <cuda.h>

struct Material {
    float3 albedo;
};


struct HitgroupData {
    CUdeviceptr vertices;
    CUdeviceptr indices;
    Material material;
};