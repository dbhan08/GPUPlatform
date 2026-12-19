#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include "cameraBasis.h"

enum RayType {
    RAY_TYPE_PRIMARY = 0,
    RAY_TYPE_SHADOW  = 1,
    RAY_TYPE_COUNT   = 2
};

enum class DisplayMode : unsigned int {
    Lit = 0,
    Normals,
    Depth
};

struct AreaLight {
    float3 corner;    // World-space position of one corner.
    float3 edge1;     // From that corner to the next corner along the width.
    float3 edge2;     // From that corner to the next corner along the height.
    float3 radiance;  // RGB light emitted from the front of the panel.
};

struct DirectionalLight {
    float3 direction;   // From the surface toward the light. Normalized in the shader.
    float3 irradiance;  // RGB irradiance on a surface facing the light. Zero turns it off.
};

struct LaunchParams {
    unsigned int frameIndex;
    unsigned int width;
    unsigned int height;
    float4 *frameBuffer;
    OptixTraversableHandle traversable;
    CameraBasis camera;
    DirectionalLight sun;
    AreaLight areaLight;
    unsigned int lightSamplesPerHit;
    float4* normalBuffer;
    float4* albedoBuffer;
    float* depthBuffer;
    DisplayMode displayMode;

};
