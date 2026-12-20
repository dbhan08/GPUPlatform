# Full Project Context

I am building a portfolio of technically deep GPU systems projects focused on **CUDA, AI inference, graphics, and real-time GPU scheduling**.

The overall goal is to demonstrate that I can work across:

- CUDA kernels
- C++ GPU runtimes
- AI inference optimization
- graphics workloads
- memory management
- scheduling
- latency-sensitive serving
- GPU profiling
- systems design
- backend infrastructure

The work is intentionally split into separate projects first so that each one is technically clean and understandable. Later, the projects may be integrated into a shared GPU-serving system.

There are currently three conceptual layers.

---

# Project A — FlashServe

FlashServe is a custom **LLM inference runtime** written in C++/CUDA.

Its long-term goal is to implement a miniature modern LLM serving stack rather than relying entirely on existing systems like vLLM.

The target architecture is roughly:

```text
Client
  ↓
LLM request
  ↓
Request scheduler
  ↓
Continuous batching
  ↓
Paged KV cache
  ↓
CUDA Graph decode
  ↓
Custom CUDA kernels
  ↓
RTX 5080
```

Planned features include:

- decoder-only transformer inference
- custom CUDA kernels for operations such as:
  - RMSNorm
  - RoPE
  - SwiGLU
  - sampling
  - attention
- FP16/BF16 execution
- paged KV-cache management
- continuous batching
- CUDA Graphs
- model memory management
- request scheduling
- OpenAI-style streaming API
- potentially:
  - INT4/FP8
  - speculative decoding
  - prefix caching
  - fused attention
  - distributed inference later

Metrics include:

- tokens/sec
- time to first token
- inter-token latency
- p50/p95 latency
- GPU utilization
- VRAM usage
- concurrency

This is the pure **AI inference systems / CUDA runtime** project.

---

# Project B — NeuralRenderRT

**Rescoped product:** a GPU-native multi-camera **physical-AI visual simulation and perception runtime**, built upon the existing C++/CUDA/OptiX renderer.

An external world/robot trajectory drives time-stamped camera viewpoints in a warehouse simulation. The renderer produces low-SPP RGB plus geometry buffers; the **pretrained OptiX AI Denoiser** reconstructs RGB; a separate **pretrained perception model deployed via TensorRT** performs object detection/segmentation. A GPU scheduler coordinates multiple camera streams, cross-camera deadline-aware continuous inference batching, GPU memory residency, and adaptive rendering quality.

```text
scene + camera/robot motion (glTF/GLB initially, OpenUSD optional later)
  → multi-camera frame requests + sensor deadlines
  → custom OptiX/CUDA rendering + depth/normals/IDs/motion
  → pretrained OptiX denoising + temporal reconstruction
  → TensorRT pretrained perception, dynamically batched across cameras
  → time-stamped RGB/depth/perception predictions and live telemetry
```

**GPU competencies retained:** C++/CUDA kernels, OptiX ray tracing, TensorRT, FP16, GPU memory lifetimes/VRAM budgeting, CUDA streams/events, CUDA Graphs when beneficial, Nsight Systems/Compute, asynchronous GPU execution, model request batching, and quality/deadline-aware scheduling.

v1 ships with pretrained inference. An optional offline project trains a custom U-Net for a separate TensorRT reconstruction engine. The OptiX AI Denoiser does **not** use TensorRT; TensorRT runs a separate pretrained perception model (or optional compatible external reconstruction/SR model). FlashServe remains a separate LLM serving project with its own paged KV cache and token-level continuous batching.

**Performance targets:** initially 2–4 camera streams at 30/60 Hz if measured feasible on the RTX 5080; latency/quality/deadline-miss metrics for the entire sensor-to-perception path. A separate interactive **120 FPS / 8.33 ms** viewer mode is an aspirational stretch goal rather than a blanket guarantee.

The existing renderer **Phases 1–20 stay intact**. See [the post-renderer roadmap](./docs/PHYSICAL_AI_ROADMAP.md) for new **Phases 21–33**, system interfaces, implementation gates, and warehouse demo criteria.

---

# Project C — Shared GPU Serving Platform

This is a future integration layer.

FlashServe and NeuralRenderRT may eventually become two execution backends behind a larger GPU service.

The eventual system could look like:

```text
                       Client
                         │
                         ▼
                   API Gateway
                         │
                         ▼
                   Control Plane
                         │
          ┌──────────────┼──────────────┐
          │              │              │
      PostgreSQL       Redis       Object Storage
          │              │              │
          └──────────────┼──────────────┘
                         ▼
                   GPU Scheduler
                         │
              ┌──────────┴──────────┐
              │                     │
              ▼                     ▼
         FlashServe          NeuralRenderRT
         LLM backend         graphics backend
              │                     │
              └──────────┬──────────┘
                         ▼
                    CUDA Runtime
                         │
                         ▼
                       GPU(s)
```

Possible infrastructure features:

- job queue
- async jobs
- model registry
- scene registry
- model/artifact storage
- object storage
- GPU memory budgeting
- model residency management
- model eviction
- admission control
- latency-SLO-aware scheduling
- GPU worker heartbeats
- retries / fault handling
- metrics
- Prometheus
- Grafana
- GPU utilization monitoring
- per-workload latency metrics

Potential API shapes:

```text
POST /generate
```

for LLM inference,

and:

```text
POST /render
```

for neural graphics workloads.

The shared runtime could eventually schedule workloads with different latency requirements.

Example:

```text
LLM token latency target: < 30 ms
Graphics frame target:    < 16.67 ms
```

The research/systems question would be:

> How should a GPU runtime schedule heterogeneous AI workloads with different latency, memory, and compute characteristics?

This future integration is important context, but it should NOT be implemented now.

---

# Current Focus

The current task is **Project B: NeuralRenderRT**.

More specifically, the immediate focus is only the first major component:

# Renderer Foundation

Do not implement FlashServe.

Do not implement the shared serving platform.

Do not implement the neural denoiser yet.

Do not implement TensorRT yet.

Do not implement temporal reconstruction yet.

Do not implement super-resolution yet.

Right now the goal is to build the graphics foundation for pretrained reconstruction and perception. The multi-camera physical-AI product and future phases are detailed in [the post-renderer roadmap](./docs/PHYSICAL_AI_ROADMAP.md).

---

# Renderer Foundation Goal

Build a GPU path tracer that produces:

- noisy low-sample RGB
- clean high-sample reference RGB
- surface normals
- albedo
- depth
- optional world position
- optional material/object IDs

These outputs must align pixel-for-pixel.

The renderer should support:

```text
1–4 SPP
```

for noisy real-time-ish inputs,

and:

```text
128–512+ SPP
```

for clean reference targets.

The **pretrained** AI denoiser will consume approximately:

```text
noisy RGB
+ normals
+ depth
+ albedo
      ↓
neural model
      ↓
clean RGB
```

These buffers support inference and image-quality evaluation. The optional U-Net dataset uses separate training captures with the same schema. Later sensor integration adds camera timestamps, motion vectors, and object IDs.

---

# Renderer Technology Stack

Use:

- C++17 or C++20
- CUDA
- NVIDIA OptiX
- CMake
- GLFW
- OpenGL initially for display
- GLM
- EXR output for floating-point render buffers if practical

Target GPU:

```text
NVIDIA RTX 5080
```

The renderer should be modular enough to integrate later with TensorRT and custom CUDA inference code.

---

# High-Level Renderer Architecture

```text
Scene Loader
    │
    ▼
Geometry / Materials
    │
    ▼
OptiX Acceleration Structures
    │
    ▼
Camera
    │
    ▼
Ray Generation
    │
    ▼
Path Tracing
    │
    ├────────────┬────────────┬────────────┐
    ▼            ▼            ▼            ▼
   RGB         Normal       Albedo        Depth
    │
    ▼
Progressive Accumulation
    │
    ▼
Interactive Display / Dataset Export
```

---

# Renderer Development Phases

## Phase 1 — Toolchain and Application Skeleton

Implement:

- CMake project
- GLFW window
- CUDA initialization
- CUDA device selection
- OptiX initialization
- OptiX context
- CUDA/OptiX error handling
- clean shutdown

Success criteria:

- app builds
- window opens
- RTX 5080 is detected
- CUDA works
- OptiX works
- no rendering yet

---

## Phase 2 — First OptiX Launch

Implement:

- launch parameters
- raygen program
- miss program
- framebuffer
- OptiX module
- program groups
- pipeline
- shader binding table
- `optixLaunch`

No geometry yet.

Every ray should miss and produce a sky/background gradient.

Success criteria:

- GPU-generated image appears
- changing miss shader changes output
- no CPU per-pixel rendering

---

## Phase 3 — First Triangle

Implement:

- triangle vertex buffer
- GAS
- closest-hit program
- hitgroup
- SBT records

Behavior:

```text
triangle hit → color
miss → sky
```

Success criteria:

- first ray-traced triangle renders correctly

---

## Phase 4 — Camera

Add:

- position
- look-at
- up vector
- FOV
- aspect ratio
- camera basis
- pixel-to-ray conversion
- WASD
- mouse look

Success criteria:

- interactive navigation works

---

## Phase 5 — Mesh Loading

Support OBJ or glTF.

Load:

- vertices
- normals
- triangle indices

Upload to GPU and build GAS.

Success criteria:

- arbitrary triangle meshes render

---

## Phase 6 — Surface Normals

Compute:

- barycentric interpolation
- vertex normals
- geometric normals
- world-space normals

Add debug visualization:

```text
RGB = normal * 0.5 + 0.5
```

Create separate normal buffer.

---

## Phase 7 — Materials and Albedo

Start with:

```cpp
struct Material {
    float3 albedo;
};
```

Support basic per-object material colors.

Create separate albedo buffer.

---

## Phase 8 — Depth

Store:

```text
depth = distance(camera, hit_position)
```

Create independent floating-point depth buffer.

---

## Phase 9 — Direct Lighting

Implement:

- point or directional light
- Lambertian shading
- shadow rays

---

## Phase 10 — Area Lighting

Add sampled area lights and soft shadows.

---

## Phase 11 — Path Tracing

Implement:

- hemisphere sampling
- indirect illumination
- 2–4 bounces initially
- Lambertian BRDF

---

## Phase 12 — GPU RNG

Use PCG, Philox, XORWOW, or another appropriate GPU RNG.

Needed for:

- subpixel jitter
- hemisphere sampling
- light sampling

---

## Phase 13 — 1 SPP Mode

Support intentionally noisy:

```text
SPP = 1
```

This becomes the future AI input.

---

## Phase 14 — High-SPP Reference Mode

Support:

```text
64
128
256
512+
```

SPP.

This becomes the high-quality evaluation reference.

---

## Phase 15 — Progressive Accumulation

Accumulate frames progressively.

Reset when:

- camera moves
- geometry changes
- material changes
- lighting changes

---

## Phase 16 — Formal G-Buffer

Expose separate GPU buffers for:

```text
color
normal
albedo
depth
```

Optional:

```text
world position
object ID
material ID
```

Prefer SoA-style layout unless profiling later suggests otherwise.

---

## Phase 17 — Evaluation Capture / Dataset Export

Add offline capture mode.

Example:

```text
scene_00001/
├── noisy.exr
├── reference.exr
├── normal.exr
├── albedo.exr
├── depth.exr
└── metadata.json
```

Metadata should contain:

- camera pose
- projection parameters
- resolution
- noisy SPP
- reference SPP
- scene identifier

---

## Phase 18 — Performance Baseline

Benchmark:

```text
720p
1080p
1440p
4K
```

with:

```text
1 SPP
2 SPP
4 SPP
```

Record:

- frame time
- FPS
- VRAM
- rays/sec if available
- GPU utilization

---

## Phase 19 — Profiling

Use Nsight Systems and Nsight Compute.

Investigate:

- GPU idle time
- synchronization
- launch overhead
- memory bandwidth
- occupancy
- warp divergence
- cache behavior
- instruction throughput

Do not optimize before collecting baseline measurements.

---

## Phase 20 — Targeted Optimization

Only optimize measured bottlenecks.

Possible targets:

- ray payload size
- SBT organization
- memory layout
- material storage
- divergence
- acceleration-structure settings
- synchronization
- accumulation storage
- host/device transfers

For every optimization, preserve:

```text
before
change
after
```

benchmark evidence.

---

# Renderer Definition of Done

The renderer component is finished when it can:

- load a scene
- ray trace using OptiX
- path trace with indirect illumination
- render interactively
- produce 1-SPP noisy frames
- produce high-SPP references
- output normals
- output depth
- output albedo
- progressively accumulate
- generate aligned image-quality evaluation captures
- produce baseline benchmarks
- show profiling evidence

At that point, stop extending the graphics engine temporarily.

---

# What Happens After the Renderer

Continue with [Physical-AI Visual Simulation Runtime — Phases 21–33](./docs/PHYSICAL_AI_ROADMAP.md).

The final application is a warehouse/robotics visual simulation with multiple cameras, pretrained neural denoising, temporal reconstruction, a **separate** TensorRT perception backend, deadline-aware cross-camera dynamic inference batching, GPU memory pools, CUDA streams/Graphs, Nsight-based profiling, and adaptive quality/deadline scheduling. Optional super-resolution supports visualization and OpenUSD/Isaac Sim bridging is a later integration.

Reserve high-SPP test references for evaluation. [The v1 release and optional modules](./docs/PHYSICAL_AI_ROADMAP.md#finishing-v1-and-adding-research-modules) cover separate training pairs, a PyTorch U-Net exported through ONNX to TensorRT, super-resolution, novel views and Omniverse adapters.

Main systems question:

> How should a GPU runtime allocate rendering, reconstruction, and perception inference across multiple cameras while maximizing useful image quality and meeting strict sensor deadlines?

---

# How to Work on This Project

Treat this as an ongoing engineering project, not a one-shot code-generation task.

For each phase:

1. explain the purpose of the phase
2. identify files to create or modify
3. make the smallest correct implementation
4. preserve previous functionality
5. explain nontrivial architecture choices
6. provide exact build/run commands
7. provide validation steps
8. stop after the phase succeeds
9. do not jump ahead unless required by a dependency

When debugging:

- identify root cause
- distinguish environment/setup issues from code issues
- keep CUDA/OptiX error handling intact
- do not silence errors merely to make the build pass

When optimizing:

- measure first
- preserve baseline numbers
- explain why the optimization should help
- rerun the same benchmark after changes

The code should remain understandable enough that I can explain the architecture and implementation choices in a technical interview.

---

# Immediate Task

Continue the **next unfinished renderer milestone (Phases 1–20)** in the existing C++/CUDA/OptiX codebase. Inspect the current implementation/build before claiming any phase complete. Do not jump to TensorRT, multi-camera scheduling, or simulation integration until the graphics foundation works.

When the renderer definition of done is met, start Phase 21 of [the post-renderer roadmap](./docs/PHYSICAL_AI_ROADMAP.md).
