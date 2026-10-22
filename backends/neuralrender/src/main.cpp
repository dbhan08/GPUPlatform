#include "cudaContext.h"
#include "optixContext.h"
#include "Window.h"
#include "Renderer.h"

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

    std::vector<float4> pixels;

    while (!window.shouldClose()) {
        renderer.render();
        renderer.downloadFramebuffer(pixels);
        window.display(
            reinterpret_cast<const float*>(pixels.data()),
            1280,
            720
        );
        window.pollEvents();
    }

    return 0;
}
