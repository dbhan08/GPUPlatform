#include "launchParams.h"
#include "sbtData.h"
#include "vertex.h"


#include <optix_device.h>
#include <cstddef>
#include <cstdint>


extern "C" __constant__ LaunchParams optixLaunchParams;

// Ray Tracing Gems II, ch. 4, listing 4-1. Move a point below a vertex's
// tangent plane up to it, but never push it inward on concave surfaces.
// side = -1 measures from the back of the surface (back-face hits).
static __forceinline__ __device__ float3 tangentPlaneOffset(
    const float3 p, const Vertex& vertex, const float side)
{
    const float3 n = make_float3(side * vertex.normal.x, side * vertex.normal.y, side * vertex.normal.z);
    const float n2 = n.x * n.x + n.y * n.y + n.z * n.z;
    if (n2 == 0.0f) return make_float3(0.0f, 0.0f, 0.0f);

    const float distanceScale =
        (vertex.position.x - p.x) * n.x +
        (vertex.position.y - p.y) * n.y +
        (vertex.position.z - p.z) * n.z;
    // OBJ normals need not have unit length.
    const float scale = fmaxf(0.0f, distanceScale) / n2;
    return make_float3(scale * n.x, scale * n.y, scale * n.z);
}


extern "C" __global__ void __closesthit__() {
    // Get the addresses of this mesh's GPU buffers from the SBT.
    const HitgroupData* data =
        (const HitgroupData*)optixGetSbtDataPointer();
    const Vertex* vertices = (const Vertex*)data->vertices;
    const unsigned* indices = (const unsigned*)data->indices;

    // Each triangle occupies three slots in the index buffer.
    std::size_t triangle = optixGetPrimitiveIndex();
    std::size_t first = triangle * 3;

    // Look up the normal at each of the hit triangle's corners.
    const Vertex& a = vertices[indices[first]];
    const Vertex& b = vertices[indices[first + 1]];
    const Vertex& c = vertices[indices[first + 2]];

    float3 n0 = a.normal;
    float3 n1 = b.normal;
    float3 n2 = c.normal;

    // Use the hit location to decide how much each corner contributes.
    float2 bary = optixGetTriangleBarycentrics();
    float w1 = bary.x;
    float w2 = bary.y;
    float w0 = 1.0f - w1 - w2;

    // Blend the three normals one component at a time.
    float x = w0 * n0.x + w1 * n1.x + w2 * n2.x;
    float y = w0 * n0.y + w1 * n1.y + w2 * n2.y;
    float z = w0 * n0.z + w1 * n1.z + w2 * n2.z;


    // Calculate the triangle's two edge vectors.
    const float3 ab = make_float3(b.position.x - a.position.x, b.position.y - a.position.y, b.position.z - a.position.z);

    const float3 ac = make_float3( c.position.x - a.position.x, c.position.y - a.position.y, c.position.z - a.position.z);

    // Calculate the geometric normal independently.
    float3 Ng = make_float3(ab.y * ac.z - ab.z * ac.y,ab.z * ac.x - ab.x * ac.z,ab.x * ac.y - ab.y * ac.x);

    const float ngLength = sqrtf(Ng.x * Ng.x + Ng.y * Ng.y + Ng.z * Ng.z);

    if (ngLength > 0.0f) {
        Ng.x /= ngLength;
        Ng.y /= ngLength;
        Ng.z /= ngLength;
    }


    // Give the blended normal length 1 while keeping its direction.
    float length = sqrtf(x * x + y * y + z * z);
    if (length > 0.0f) {
        x /= length;
        y /= length;
        z /= length;
    }
    const float normalAlignment = Ng.x * x + Ng.y * y + Ng.z * z;

    if (normalAlignment < 0.0f) {
        Ng.x = -Ng.x;
        Ng.y = -Ng.y;
        Ng.z = -Ng.z;
    }

    const float3 rayOrigin = optixGetWorldRayOrigin();
    const float3 rayDir = optixGetWorldRayDirection();
    const float hitT = optixGetRayTmax();

    // If the ray hit the triangle's back, light the side the camera sees.
    // Only lighting uses this; the normal buffer keeps the stored normal.
    const float side = (Ng.x * rayDir.x + Ng.y * rayDir.y + Ng.z * rayDir.z > 0.0f) ? -1.0f : 1.0f;
    Ng.x *= side;
    Ng.y *= side;
    Ng.z *= side;

    // Reconstruct the world-space intersection position.
    const float3 hitP = make_float3(rayOrigin.x + hitT * rayDir.x, rayOrigin.y + hitT * rayDir.y, rayOrigin.z + hitT * rayDir.z);
    // Blend the three projected positions by blending their offsets from P.
    // The single GAS has no instance transform, so vertices and P share a frame.
    const float3 da = tangentPlaneOffset(hitP, a, side);
    const float3 db = tangentPlaneOffset(hitP, b, side);
    const float3 dc = tangentPlaneOffset(hitP, c, side);
    const float bias = 1e-3f;
    const float3 shadowOrig = make_float3(
        hitP.x + (w0 * da.x + w1 * db.x + w2 * dc.x) + bias * Ng.x,
        hitP.y + (w0 * da.y + w1 * db.y + w2 * dc.y) + bias * Ng.y,
        hitP.z + (w0 * da.z + w1 * db.z + w2 * dc.z) + bias * Ng.z
    );

    // Find the framebuffer pixel that launched this ray.
    auto pixel = optixGetLaunchIndex();
    auto pixelIndex = pixel.y * optixLaunchParams.width + pixel.x;

    const float3 albedo = data->material.albedo; 
    optixLaunchParams.albedoBuffer[pixelIndex] = make_float4(albedo.x, albedo.y, albedo.z, 1.0f);
    optixLaunchParams.normalBuffer[pixelIndex] = make_float4(x, y, z, 1.0f);
    optixLaunchParams.depthBuffer[pixelIndex] = hitT;

    if (optixLaunchParams.displayMode == DisplayMode::Depth) {
        constexpr float nearDepth = 1.0f;
        constexpr float farDepth = 9.0f;

        const float gray = __saturatef((farDepth - hitT) / (farDepth - nearDepth));
        optixLaunchParams.frameBuffer[pixelIndex] = make_float4(gray, gray, gray, 1.0f);
        return;
    }

    // Debug view: map the normal's [-1, 1] components to [0, 1] colors.
    if (optixLaunchParams.displayMode == DisplayMode::Normals) {
        optixLaunchParams.frameBuffer[pixelIndex] = make_float4(
            (x + 1.0f) * 0.5f,
            (y + 1.0f) * 0.5f,
            (z + 1.0f) * 0.5f,
            1.0f
        );
        return;
    }

    // Normalize here so a non-unit light_direction can't skew N·L or the shadow ray.
    float3 lightDirection = optixLaunchParams.light_direction;
    const float lightLength = sqrtf(
        lightDirection.x * lightDirection.x +
        lightDirection.y * lightDirection.y +
        lightDirection.z * lightDirection.z);
    if (lightLength > 0.0f) {
        lightDirection.x /= lightLength;
        lightDirection.y /= lightLength;
        lightDirection.z /= lightLength;
    }

    // Compute the cosine between the surface normal and the light direction.
    const float facing = side * (x * lightDirection.x +
                                 y * lightDirection.y +
                                 z * lightDirection.z);

    // Assume the light is blocked until proven visible.
    unsigned int visible = 0;

    // Trace a shadow ray toward the directional light. Skip it when the
    // surface faces away, since the direct term is zero either way.
    if (facing > 0.0f) optixTrace(
        optixLaunchParams.traversable,

        shadowOrig,
        lightDirection,

        0.0f,
        1e16f,

        0.0f,

        OptixVisibilityMask(255),

        OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT |
        OPTIX_RAY_FLAG_DISABLE_CLOSESTHIT |
        OPTIX_RAY_FLAG_DISABLE_ANYHIT,

        RAY_TYPE_SHADOW,
        RAY_TYPE_COUNT,
        RAY_TYPE_SHADOW,

        visible
    );

    // A surface facing away from the light gets zero direct light.
    const float visibility = static_cast<float>(visible);
    float direct = visibility * fmaxf(0.0f, facing);

    float3 lightColor = optixLaunchParams.light_color;
    float3 ambient = optixLaunchParams.ambient;

    // Direct light plus ambient gives the incoming light.
    // Albedo controls how much of it the surface reflects.
    // Units: this omits the Lambertian BRDF's 1/pi, so light_color stands for
    // the light's irradiance divided by pi. Phase 11's albedo/pi BRDF must use
    // the same convention, or direct and indirect light differ by a factor of pi.
    float red   = albedo.x * (lightColor.x * direct + ambient.x);
    float green = albedo.y * (lightColor.y * direct + ambient.y);
    float blue  = albedo.z * (lightColor.z * direct + ambient.z);

    optixLaunchParams.frameBuffer[pixelIndex] = make_float4(red, green, blue, 1.0f);
    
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

    const unsigned int pixelIndex = launch_idx.y * optixLaunchParams.width + launch_idx.x;

    optixLaunchParams.normalBuffer[pixelIndex] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    optixLaunchParams.albedoBuffer[pixelIndex] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    // 0 = no hit. A real hit can't be this close because primary rays start at tmin = 0.001.
    optixLaunchParams.depthBuffer[pixelIndex] = 0.0f;

    // The depth view shows misses as black instead of sky.
    if (optixLaunchParams.displayMode == DisplayMode::Depth) {
        optixLaunchParams.frameBuffer[pixelIndex] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    } else {
        optixLaunchParams.frameBuffer[pixelIndex] = make_float4(color.x, color.y, color.z, 1.0f);
    }
}

extern "C" __global__ void __miss__shadow() {
    optixSetPayload_0(1);
}


extern "C" __global__ void __raygen__renderFrame() {

  unsigned int w = optixLaunchParams.width;
  unsigned int h = optixLaunchParams.height;

  const uint3 launch_idx = optixGetLaunchIndex();

  const float u = 2.0f * ((static_cast<float>(launch_idx.x) + 0.5f) / static_cast<float>(w)) - 1.0f;

  const float v = 2.0f * ((static_cast<float>(launch_idx.y) + 0.5f)/ static_cast<float>(h)) - 1.0f;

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

    RAY_TYPE_PRIMARY,  // SBT offset: select primary hitgroup
    RAY_TYPE_COUNT,    // SBT stride: two records per geometry row
    RAY_TYPE_PRIMARY   // Miss SBT index: select primary miss
                                           // use miss record 0, which will point to __miss__radiance
);




}
