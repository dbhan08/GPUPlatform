
#pragma once

#include <cuda_runtime.h>
#include <cmath>

struct CameraBasis {
    float3 position;
    float3 right;
    float3 up;
    float3 forward;
    float tanHalfFov;
};