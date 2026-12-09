#include "cudaContext.h"
#include "optixContext.h"
#include "Window.h"
#include "Renderer.h"
#include "camera.h"
#include "mesh.h"



#include <iostream>
#include <vector>



int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: neuralrender <path-to-model.obj>\n";
        return 1;
    }

    MeshData mesh = loadObj(argv[1]);

    CudaContext cuda;
    OptixContext optix(cuda.context());
    Window window(1280, 720, "NeuralRender");

    Renderer renderer(optix.context(), 1280, 720, mesh);

    Camera camera(
        make_float3(0.0f, 0.0f, 0.0f),
        -90.0f,           // yaw: look down -Z
        0.0f,             // pitch
        60.0f             // fov degrees; raygen takes aspect from launch width/height
    );
    const float mouseSensitivity = 0.1f;
    bool showNormals = false;
    bool nWasDown = false;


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

        // Toggle on press, not every frame the key is held.
        bool nDown = window.keyDown(Window::Key::N);
        if (nDown && !nWasDown) {
            showNormals = !showNormals;
            renderer.setShowNormals(showNormals);
        }
        nWasDown = nDown;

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
