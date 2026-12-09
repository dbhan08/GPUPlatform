#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include "cameraBasis.h"

enum RayType {
    RAY_TYPE_PRIMARY = 0,
    RAY_TYPE_SHADOW  = 1,
    RAY_TYPE_COUNT   = 2
};

struct LaunchParams {
    unsigned int frameIndex;
    unsigned int width;
    unsigned int height;
    float4 *frameBuffer;
    OptixTraversableHandle traversable;
    CameraBasis camera;
    float3 light_direction; // Unit direction from the surface toward the light
    float3 light_color;     // RGB strength of the direct light
    float3 ambient;         // Small RGB contribution for surfaces in shade
    float4* normalBuffer;
    float4* albedoBuffer;
    unsigned int showNormals; // 1 = write normal * 0.5 + 0.5 instead of lit color

};
