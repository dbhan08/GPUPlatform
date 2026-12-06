
#pragma once

#include <cuda_runtime.h>
#include "cameraBasis.h"

class Camera {
public:
    Camera(float3 pos, float y, float p, float fov, float a);

    ~Camera() = default;

    CameraBasis computeBasis() const;
    void move(float forward_amount, float right_amount, float up_amount, float dt);
    void rotate(float yaw_delta, float pitch_delta);

    float3 position;
    float yaw;
    float pitch;
    float fov_degrees;
    float aspect;
    float3 world_up;

private:
    static float3 cross(float3 a, float3 b);
    static float3 normalize(float3 v);
};
