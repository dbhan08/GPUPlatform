# neuralrender — Graphics Backend

Real-time neural graphics for [GPUPlatform](../../README.md).

A custom CUDA/OptiX path tracer being developed into a **multi-camera physical-AI simulation and perception backend**. After the renderer foundation, pretrained neural denoising and a separate TensorRT perception engine will process time-stamped robot-camera frames using deadline-aware inference batching.

The renderer is the current focus. v1 uses pretrained inference. [Optional modules](../../docs/PHYSICAL_AI_ROADMAP.md#finishing-v1-and-adding-research-modules) include a self-trained U-Net, super-resolution and simulator adapters. See [Physical-AI roadmap](../../docs/PHYSICAL_AI_ROADMAP.md) for multi-camera, pretrained inference, GPU memory, scheduling and simulation integration.

## Status

**Renderer phases 1–20 underway.** Check the current code/build to determine the next unfinished milestone; this README does not assert an unverified completion status.

Renderer Phases 1–20: [`../../PLATFORM.md`](../../PLATFORM.md#renderer-development-phases). Post-renderer Phases 21–33: [`../../docs/PHYSICAL_AI_ROADMAP.md`](../../docs/PHYSICAL_AI_ROADMAP.md).

## Tech stack

- C++17/20
- CUDA (host toolchain: MSVC)
- NVIDIA OptiX
- CMake
- GLFW + OpenGL (initial display path)
- GLM
- OpenEXR (float buffer export, later phase)

## Planned layout

```
neuralrender/
├── CMakeLists.txt
├── src/
│   ├── main.cpp
│   ├── cuda/          # CUDA kernels
│   ├── optix/         # OptiX device programs (.cu compiled to PTX/OPTIX-IR)
│   └── host/          # CPU-side runtime, window, scheduling
├── shaders/           # OpenGL blit
├── scenes/            # meshes, glTF/OBJ inputs
├── datasets/          # evaluation and optional training captures in separate splits — gitignored
├── external/          # third-party (glm, tinyobj/tinygltf, stb, tinyexr)
└── cmake/             # FindOptiX, toolchain helpers
```

## Prerequisites (verify before building)

1. **Visual Studio 2022 Community** — <https://visualstudio.microsoft.com/downloads/>
   - Workload: **Desktop development with C++**
   - Components: MSVC v143 x64 toolset, Windows 11 SDK, CMake tools for Windows
2. **NVIDIA OptiX SDK 9.x** — <https://developer.nvidia.com/rtx/ray-tracing/optix> (NVIDIA developer login required)
   - Default install path: `C:\ProgramData\NVIDIA Corporation\OptiX SDK 9.x.x\`
   - After install, set env var `OPTIX_ROOT` to that path (used by our `FindOptiX.cmake`).

The platform [README](../../README.md#environment) records a historical setup snapshot; verify current compiler/OptiX/CUDA/CMake installation.

## Build

Use the current CMake project; validate exact build commands on the target development machine.
