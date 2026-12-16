#include "cudaContext.h"
#include "optixContext.h"
#include "Window.h"
#include "Renderer.h"
#include "camera.h"
#include "mesh.h"



#include <iostream>
#include <vector>
#include <array>


int main(int argc, char* argv[]) {
    if (argc != 2) {
        std::cerr << "Usage: neuralrender <path-to-model.obj>\n";
        return 1;
    }

    MeshData mesh = loadObj(argv[1]);

    CudaContext cuda;
    OptixContext optix(cuda.context());
    struct View {
        DisplayMode mode;
        const char* title;
    };

    constexpr std::array<View, 3> views{{
        {DisplayMode::Lit,     "NeuralRender - Lit"},
        {DisplayMode::Normals, "NeuralRender - Normals"},
        {DisplayMode::Depth,   "NeuralRender - Depth"}
    }};

    std::size_t viewIndex = 0;
    Window window(1280, 720, views[viewIndex].title);

    Renderer renderer(optix.context(), 1280, 720, mesh);
    renderer.setDisplayMode(views[viewIndex].mode);

    Camera camera(
        make_float3(0.0f, 0.0f, 0.0f),
        -90.0f,           // yaw: look down -Z
        0.0f,             // pitch
        60.0f             // fov degrees; raygen takes aspect from launch width/height
    );
    const float mouseSensitivity = 0.1f;
    bool nWasDown = false;


    std::vector<float4> pixels;
    unsigned int lightSamples = 1u;
    bool lWasDown = false;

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
        const bool nDown = window.keyDown(Window::Key::N);
        if (nDown && !nWasDown) {
            viewIndex = (viewIndex + 1) % views.size();
            const View& view = views[viewIndex];

            renderer.setDisplayMode(view.mode);
            window.setTitle(view.title);
        }
        nWasDown = nDown;

        const bool lDown = window.keyDown(Window::Key::L);
        if (lDown && !lWasDown) {
            lightSamples = (lightSamples == 1u) ? 16u : 1u;
            renderer.setLightSamplesPerHit(lightSamples);
            std::cout << "Lamp samples per hit: " << lightSamples << '\n';
        }
        lWasDown = lDown;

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
