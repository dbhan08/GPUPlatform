# NeuralRenderRT — Physical-AI Visual Simulation Runtime

> **Status:** design / future implementation plan. This document is the post-renderer roadmap, not a claim that these features exist today.
>
> **Scope:** extend the existing C++/CUDA/OptiX renderer into a GPU-native, deadline-aware, multi-camera RGB simulation and perception backend for a warehouse/robotics demo. **No model training from scratch.**

## Product: what the system actually does

A simulated robot (later several robots) moves through a warehouse or industrial digital twin. Its cameras generate time-stamped viewpoints of a changing scene. NeuralRenderRT path traces those viewpoints at low SPP, reconstructs camera frames with pretrained inference components, and runs a **separate pretrained perception network through TensorRT**. A GPU runtime balances rendering, reconstruction, and perception across competing sensor deadlines.

**Inputs**
- A loaded 3D scene with geometry/materials/lights, initially glTF/GLB; optional OpenUSD scene adapter later.
- World-state updates (robot/actor transforms), camera intrinsics/extrinsics, sensor frequency, and simulation timestamps. Start with deterministic recorded camera/actor trajectories; integrate a real simulator later.
- Configuration: per-camera resolution, RGB frame rate/deadline, target quality, inference model/backend, and GPU memory budget.

**Outputs**
- Time-stamped GPU-produced RGB frames for multiple cameras, plus depth, normals, motion vectors, and geometry-derived instance/object IDs when supported.
- Pretrained AI denoised/reconstructed RGB, optional upscaled view for display; **geometric depth and labels remain authoritative simulation outputs**.
- TensorRT-produced detections or segmentation predictions with source-frame IDs and latency metadata.
- Live multi-camera viewer/telemetry, optional recorded sensor streams and annotation/evaluation manifests, and eventually simulator/robot middleware adapters.

### End-to-end architecture

```text
    glTF/GLB scene + world state             Optional OpenUSD / Isaac Sim adapter
                   |                                    |
                   +----------------+-------------------+
                                    |
                         camera rigs + timestamps
                                    |
                         sensor frame request queue
                                    |
              deadline-aware GPU scheduler / admission control
                                    |
                        custom CUDA / OptiX renderer
                       (multi-camera, low-SPP frames)
                                    |
                    RGB + G-buffers + motion + IDs
                                    |
                  GPU-resident frame/resource broker
                                    |
                  +-----------------+------------------+
                  |                                    |
        pretrained OptiX AI denoiser             geometry-derived
        + optional temporal reconstruction      depth / annotations
                  |
            reconstructed RGB
                  |
          +-------+-------------------------+
          |                                 |
 TensorRT perception service       optional super-resolution
 (pretrained ONNX model)             for display/inspection
          |                                 |
 bounding boxes / masks             interactive video view
          +----------------+----------------+
                           |
                  metrics + recorder
```

The GPU scheduler acts **before** rendering (SPP/resolution/camera priorities) and **before** inference (batch selection, deadline admission, model execution). It consumes completion times and quality/perception metrics as feedback.

## Key technical distinctions

1. **OptiX AI Denoiser is pretrained AI, but does not become a TensorRT engine.** Use NVIDIA's built-in denoiser API for the initial reconstruction path. TensorRT executes a *separate*, compatible pretrained ONNX perception network, and optionally a later external pretrained reconstruction/SR network.
2. **Continuous batching here means dynamic batching of sensor *inference requests*** arriving across cameras/robots. Pack shape-compatible tensors into NCHW batches and run TensorRT with the correct optimization profiles. Do not treat path tracing as autoregressive decoding. Multi-camera OptiX launch consolidation is a separate, optional graphics optimization.
3. **Deadlines beat batch size.** Dispatch when a maximum batch fills *or* the oldest request approaches its latest safe start time. Bound wait time; avoid stale-frame inference, support priority and backpressure, measure deadline misses.
4. **Streams do not guarantee overlap.** Rendering and inference can overlap only for independent work when GPU resources permit; use CUDA events and Nsight to demonstrate overlap rather than claiming it unconditionally. Stage-level latency is not necessarily additive when pipelined.
5. **Reconstruction can alter evidence.** Denoising/upscaling may remove small objects or hallucinate texture. Compare perception on raw vs reconstructed inputs, record accuracy and temporal stability; do not treat AI-enhanced RGB as authoritative ground truth.
6. **A full Isaac Sim/Omniverse renderer replacement is not a simple plug-in.** First consume exported/recorded camera poses and compatible assets. A later OpenUSD/Isaac adapter can feed scene updates and consume camera products. NVIDIA's existing RTX renderer stays separate unless a validated custom-render-delegate or SDK bridge is implemented.
7. **120 FPS is a stretch goal for an interactive display camera, not a guarantee for every sensor.** A realistic initial configuration is two to four 30/60 Hz cameras plus perception on one RTX 5080 (16 GB). Each camera has its own sensor deadline; report aggregate throughput and deadline miss rate. Profile before asserting feasible camera count or frame rate.

## Post-renderer implementation phases

These begin **after the existing renderer Phases 1–20**. Do not restart or overwrite existing rendering work. Every phase needs a working demo, tests, and a baseline.

### Phase 21 — Frame and sensor contracts
- Build typed GPU frame resources: radiance, albedo, normals, depth/view-Z, roughness, motion, object ID, and output RGB.
- Add `CameraRequest {camera_id, frame_id, sim_timestamp, pose, intrinsics, deadline, quality}` and `SensorFrame` with explicit frame ownership, stream/event completion, and metadata.
- Separate HDR render buffers from model-ready RGB tensors and keep format/color-space contracts explicit.
- **Done:** a single camera request reliably produces time-stamped, aligned, inspectable GPU outputs.

### Phase 22 — Pretrained spatial denoising
- Integrate the OptiX AI Denoiser with guide images and persistent scratch/state allocations.
- Compare 1/2/4-SPP raw, denoised, and high-SPP *evaluation* references; record latency/quality.
- **Done:** GPU-only render-to-denoise path with image-quality comparison; no PyTorch training.

### Phase 23 — Temporal stability and motion
- Compute motion vectors using current and previous camera/object transforms; validate direction and units.
- Integrate supported temporal denoising/history handling, camera-cut resets and disocclusion protection.
- **Done:** reproducible moving-camera sequence with reduced flicker and no corrupt history after scene cuts.

### Phase 24 — Multi-camera and moving-world harness
- Load a warehouse-like scene and play scripted/recorded robot/camera trajectories and moving objects.
- Produce 2 camera streams first, then 4 if feasible; attach per-camera deadlines and frame IDs.
- Preserve deterministic playback so performance comparisons are repeatable.
- **Done:** multiple synchronized viewpoints of one changing world using the existing OptiX renderer.

### Phase 25 — Pretrained TensorRT perception backend
- Choose one permissively licensed, exportable **pretrained** detection/segmentation model; export/obtain ONNX and build an FP16 TensorRT engine.
- Add CUDA preprocessing (resize/letterbox, normalization, layout, datatype) and postprocessing (decode/NMS as needed).
- Use compatible shape profiles, execution contexts, and asynchronous `enqueueV3` with CUDA stream dependencies.
- **Done:** sensor RGB yields time-stamped, frame-correlated inference predictions without retraining.

### Phase 26 — Deadline-aware continuous batching
- Implement cross-camera inference request queues, grouping by compatible model, resolution/shape and priority.
- Pack up to a configured batch size; dispatch on batch fullness **or** deadline/maximum-wait threshold.
- Track queue latency, batch fill, stale requests, drops, per-camera fairness, p50/p95 latency and missed deadlines.
- Compare batch size 1, static full batch and deadline-aware dynamic batching.
- **Done:** demonstrates a measured batching/throughput improvement without unacceptable p95 tail latency.

### Phase 27 — Shared GPU residency and execution fabric
- Build a bounded GPU frame pool, lifetime tracking, reusable denoiser/TensorRT scratch and history, and CUDA-event fences.
- Avoid per-frame allocations and unnecessary host roundtrips in the steady-state render/reconstruct/infer path.
- Add explicit stream ownership and enforce producer/consumer dependencies; profile actual concurrent execution.
- **Done:** stable VRAM, no use-after-recycle, repeatable long-run multi-camera operation.

### Phase 28 — Quality-aware and deadline-aware scheduling
- Separate **sensor frame deadlines**, **inference freshness deadlines**, and optional **120-FPS viewer target (8.33 ms)**.
- Predict render and inference cost using measured per-mode/shape/scene telemetry; reserve scheduling headroom.
- Select SPP, render resolution, temporal quality, reconstruction mode and per-camera priority; control batch waiting and backpressure.
- Use hysteresis, deadline-aware admission, and safe overload behavior (drop obsolete requests rather than hiding lateness).
- **Done:** demonstrably improves quality or deadline reliability versus a fixed configuration under changing scene complexity.

### Phase 29 — Optional super-resolution and inference variants
- Add a basic spatial upscaling baseline and a deployable **pretrained** SR backend if a compatible GPU model is available.
- Prefer SR on viewer/display RGB; explicitly measure whether it helps or harms perception before using it there.
- If compatible, compare FP16 and other supported inference precisions/engine profiles with measured accuracy effects.
- **Done:** benchmarked accuracy/latency tradeoffs, not an unverified model-quality claim.

### Phase 30 — GPU performance engineering
- Add CUDA event tracing and Nsight Systems/Compute investigations of OptiX, CUDA preprocessing, TensorRT, history, presentation and transfers.
- Introduce safe async execution with CUDA streams and events; double buffering where useful.
- Capture compatible repeatable CUDA/TensorRT subgraphs into CUDA Graphs **only when supported and profitable**; profile before/after.
- **Done:** documented p50/p95 frame/inference latencies, CPU launch cost, VRAM and real Nsight evidence for each retained optimization.

### Phase 31 — Simulation integration boundary
- Define `ISceneSource` / `ISensorSink` adapters. Keep the custom OptiX backend independent from the app that supplies world state.
- First integrate an exported OpenUSD asset + recorded camera/actor poses, converting supported primitives/materials with explicit compatibility checks.
- Stretch: online Isaac Sim/Omniverse state bridge, optional ROS 2 camera/perception messages. Do **not** assume existing RTX render products can be replaced without substantial integration work.
- **Done:** at least one external scene/trajectory source drives the same renderer/inference runtime.

### Phase 32 — Minimal service/observability surface
- Implement a local C++ frame-request API with configurable camera rigs, scene loading, and runtime modes.
- Optional local gRPC/WebSocket or ROS 2 adapter for frame/metadata delivery; record outputs to local or object storage after the GPU critical path.
- Add structured logs/Prometheus-style metrics for p95 latency, deadline misses, batches, VRAM and throughput.
- **Done:** a client can drive camera frames and inspect performance without editing renderer source.

### Phase 33 — Product demo and benchmark report
- Show a moving warehouse robot with 2–4 camera feeds, bounding boxes/segmentation overlays, GPU stage timings, batch sizes, and scheduler decisions.
- Compare: raw low-SPP; denoise/temporal; single-camera; multi-camera with no batching; multi-camera with deadline batching; fixed vs adaptive controller.
- Stress scenes with motion/lighting/complexity changes and increased camera arrival rates; explicitly show when deadlines cannot be met.
- **Done:** reproducible demo plus before/after measurements and a documented quality/latency/VRAM tradeoff.

## Concrete demo / acceptance criteria

**Demo sequence**
1. Load a warehouse scene and a recorded robot trajectory.
2. Render two synchronized RGB camera streams at configured 30/60 Hz plus depth and object IDs.
3. Turn on pretrained OptiX denoising; toggle raw/denoised and show reference comparisons.
4. Feed frames to TensorRT perception; overlay time-stamped detections and show inference latency.
5. Enable cross-camera dynamic batching; expose queue wait, batch utilization and p95 inference delay.
6. Increase camera count or scene complexity; show the scheduler change rendering quality or drop stale work to protect deadlines.
7. Optionally stream an interactive 120-FPS spectator camera as a separate workload.

**Quantitative report**
- Frame/sensor deadline miss rate, p50/p95 end-to-end sensor-to-perception latency (including queue), jitter, and aggregate FPS across cameras.
- OptiX render ms, denoise ms, preprocessing ms, TensorRT ms, batching wait, GPU memory peak, and GPU utilization.
- SSIM/LPIPS/PSNR against a high-SPP RGB reference on matched poses; perception mAP/recall or task-relevant detection consistency against geometry-derived annotations.
- Ablations: with/without denoising, batch 1/static/dynamic, one/four cameras, fixed/adaptive SPP/resolution, graphs on/off where supported.
- Never claim a 120 FPS or speedup result before it has been measured.

## Implementation boundary: what we are NOT building now

- No custom neural training, finetuning, or PyTorch U-Net training pipeline.
- No production-grade robot physics simulator written from scratch; reuse recorded trajectories, then existing robotics/simulation tools.
- No custom LiDAR/radar/physically validated sensor fidelity in v1 (RGB is the primary sensor).
- No replacement for NVIDIA Omniverse RTX rendering internals.
- No distributed multi-GPU scheduling, multi-tenant cloud orchestration, or LLM model hosting in this phase.
- **FlashServe remains independent**: its paged KV cache and token-level continuous batching do not belong in the graphics/perception request scheduler. A future Project C may consolidate both backends under shared GPU admission and VRAM controls.

## Suggested modules (future, not current source layout)

```text
backends/neuralrender/
  src/{renderer,scene,camera,frame,reconstruction,perception,sensors,scheduling,telemetry}/
  include/{frame_contracts,backend_interfaces}/
  apps/{warehouse_demo,benchmark_runner}/
  configs/{sensor_rigs,model_profiles,quality_modes}/
  tests/{temporal,batching,scheduler,frame_lifetimes}/
```

Keep source naming compatible with the current codebase; do not refactor just to match this sketch.

## References for feasibility/integration
- NVIDIA OptiX sample denoiser: https://github.com/NVIDIA/optix-sdk/tree/main/SDK/optixDenoiser
- TensorRT asynchronous execution and optimization profiles: https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/c-api-docs.html
- TensorRT performance / CUDA Graphs: https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/optimization.html
- Isaac Sim camera sensors: https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html
- Omniverse developer paths: https://docs.omniverse.nvidia.com/dev-overview/latest/dev-paths.html
