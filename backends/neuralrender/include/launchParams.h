#pragma once
#include <cuda_runtime.h>
#include <optix.h>
#include "cameraBasis.h"



struct LaunchParams {
    unsigned int frameIndex;
    unsigned int width;
    unsigned int height;
    float4 *frameBuffer;
    OptixTraversableHandle traversable;
    CameraBasis camera;
    
};
