#include "camera.h"

#include <cmath>

Camera::Camera(float3 pos, float y, float p, float fov, float a)
    : position(pos), yaw(y), pitch(p), fov_degrees(fov), aspect(a),
      world_up(make_float3(0.0f, 1.0f, 0.0f)) {}

CameraBasis Camera::computeBasis() const {
    const float radians = 3.14159265f / 180.0f;

    float yawRad = yaw * radians;
    float pitchRad = pitch * radians;

    float3 forward = make_float3(
        cosf(pitchRad) * cosf(yawRad),
        sinf(pitchRad),
        cosf(pitchRad) * sinf(yawRad)
    );

    forward = normalize(forward);

    float3 right = normalize(cross(forward, world_up));
    float3 up = normalize(cross(right, forward));

    CameraBasis basis = {};
    basis.position = position;
    basis.forward = forward;
    basis.right = right;
    basis.up = up;
    basis.tanHalfFov = tanf(fov_degrees * radians / 2.0f);

    return basis;
}

void Camera::move(float forward_amount, float right_amount, float up_amount, float dt) {
    const float speed = 3.0f;
    CameraBasis basis = computeBasis();

    float3 direction = make_float3(
        forward_amount * basis.forward.x + right_amount * basis.right.x + up_amount * world_up.x,
        forward_amount * basis.forward.y + right_amount * basis.right.y + up_amount * world_up.y,
        forward_amount * basis.forward.z + right_amount * basis.right.z + up_amount * world_up.z
    );

    float length = sqrtf(
        direction.x * direction.x +
        direction.y * direction.y +
        direction.z * direction.z
    );

    if (length > 1.0f) {
        direction.x /= length;
        direction.y /= length;
        direction.z /= length;
    }

    position.x += direction.x * speed * dt;
    position.y += direction.y * speed * dt;
    position.z += direction.z * speed * dt;
}

void Camera::rotate(float yaw_delta, float pitch_delta) {
    yaw += yaw_delta;
    pitch += pitch_delta;

    if (pitch > 89.0f) pitch = 89.0f;
    if (pitch < -89.0f) pitch = -89.0f;
}

float3 Camera::cross(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

float3 Camera::normalize(float3 v) {
    float length = sqrtf(
        v.x * v.x +
        v.y * v.y +
        v.z * v.z
    );

    return make_float3(
        v.x / length,
        v.y / length,
        v.z / length
    );
}
