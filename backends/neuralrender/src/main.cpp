#include "cudaContext.h"
#include "optixContext.h"
#include "Window.h"
#include "Renderer.h"
#include "camera.h"


#include <vector>


int main() {
    CudaContext cuda;
    OptixContext optix(cuda.context());
    Window window(1280, 720, "NeuralRender");

    const float3 triangle[] = {
        make_float3(-0.5f, -0.5f, -2.0f),
        make_float3( 0.5f, -0.5f, -2.0f),
        make_float3( 0.0f,  0.5f, -2.0f)
    };

    Renderer renderer(optix.context(), 1280, 720, triangle, 3);
    Camera camera(
        make_float3(0.0f, 0.0f, 0.0f),
        -90.0f,           // yaw: look down -Z
        0.0f,             // pitch
        60.0f,            // fov degrees
        1280.0f / 720.0f // aspect
    );
    const float mouseSensitivity = 0.1f;


    std::vector<float4> pixels;

    while (!window.shouldClose()) {
        window.pollEvents();

        float dt = window.deltaTime();

        float fwd = 0.0f;
        float right = 0.0f;
        float up = 0.0f;

        if (window.keyDown(Window::Key::W))      fwd += 1.0f;
        if (window.keyDown(Window::Key::S))      fwd -= 1.0f;
        if (window.keyDown(Window::Key::D))      right += 1.0f;
        if (window.keyDown(Window::Key::A))      right -= 1.0f;
        if (window.keyDown(Window::Key::Space))  up += 1.0f;
        if (window.keyDown(Window::Key::LShift)) up -= 1.0f;

        camera.move(fwd, right, up, dt);
        double mdx, mdy;
        window.getMouseDelta(mdx, mdy);

        camera.rotate(
            mdx * mouseSensitivity,
            -mdy * mouseSensitivity
        );

        renderer.updateCamera(camera.computeBasis());
        renderer.render();
        renderer.downloadFramebuffer(pixels);
        window.display(
            reinterpret_cast<const float*>(pixels.data()),
            1280,
            720
        );
       
    }

    return 0;
}
