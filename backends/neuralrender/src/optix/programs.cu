#include "launchParams.h"


#include <optix_device.h>

extern "C" __constant__ LaunchParams optixLaunchParams;


extern "C" __global__ void __closesthit__() {
    const float3 color = make_float3(1.0f, 0.85f, 0.0f);

    const uint3 launch_idx = optixGetLaunchIndex();

    const unsigned int pixelIndex =
        launch_idx.y * optixLaunchParams.width + launch_idx.x;

    optixLaunchParams.frameBuffer[pixelIndex] =
        make_float4(color.x, color.y, color.z, 1.0f);
}




extern "C" __global__ void __miss__radiance()
{
    const uint3 launch_idx = optixGetLaunchIndex();

    const float3 rayDirection = optixGetWorldRayDirection();

    const float t = 0.5f * (rayDirection.y + 1.0f);

    const float3 bottomColor = make_float3(1.0f, 1.0f, 1.0f);
    const float3 topColor    = make_float3(0.5f, 0.7f, 1.0f);

    const float3 color = make_float3(
        (1.0f - t) * bottomColor.x + t * topColor.x,
        (1.0f - t) * bottomColor.y + t * topColor.y,
        (1.0f - t) * bottomColor.z + t * topColor.z
    );

    const unsigned int pixelIndex =
        launch_idx.y * optixLaunchParams.width + launch_idx.x;

    optixLaunchParams.frameBuffer[pixelIndex] =
        make_float4(color.x, color.y, color.z, 1.0f);
}


extern "C" __global__ void __raygen__renderFrame() {

  unsigned int w = optixLaunchParams.width;
  unsigned int h = optixLaunchParams.height;

  const uint3 launch_idx = optixGetLaunchIndex();

  const float u = 2.0f * ((static_cast<float>(launch_idx.x) + 0.5f) / static_cast<float>(w)) - 1.0f;

  const float v = 2.0f * ((static_cast<float>(launch_idx.y) + 0.5f)/ static_cast<float>(h));

  const float aspectRatio =
      static_cast<float>(w) / static_cast<float>(h);

  const CameraBasis& cam = optixLaunchParams.camera;
  const float scale = cam.tanHalfFov;


  float3 rayDirection = make_float3(
    cam.forward.x + u * aspectRatio * scale * cam.right.x + v * scale * cam.up.x,
    cam.forward.y + u * aspectRatio * scale * cam.right.y + v * scale * cam.up.y,
    cam.forward.z + u * aspectRatio * scale * cam.right.z + v * scale * cam.up.z
  );


  const float length = sqrtf(
          rayDirection.x * rayDirection.x +
          rayDirection.y * rayDirection.y +
          rayDirection.z * rayDirection.z
      );

    rayDirection.x /= length;
    rayDirection.y /= length;
    rayDirection.z /= length;
    optixTrace(
    optixLaunchParams.traversable,         // scene to trace through

    cam.position,                             // where the ray starts
                                          

    rayDirection,                          // normalized direction the ray travels
                                           // built from the current pixel's image-plane position

    0.001f,                                // tmin: ignore intersections closer than this
                                           // avoids self-intersection issues later

    1e20f,                                 // tmax: stop searching after this distance
                                           // effectively "very far away"

    0.0f,                                  // ray time
                                           // only matters for motion blur / time-varying geometry

    OptixVisibilityMask(255),              // which geometry this ray is allowed to see
                                           // 255 = all 8 visibility bits enabled

    OPTIX_RAY_FLAG_NONE,                   // no special ray-tracing behavior
                                           // later flags can skip any-hit, terminate early, etc.

    0,                                     // SBT offset
                                           // only one ray type right now, so start at record 0

    1,                                     // SBT stride
                                           // move by 1 record per ray type

    0                                      // miss SBT index
                                           // use miss record 0, which will point to __miss__radiance
);




}
