# NeuralRenderRT — Physical-AI Visual Simulation Runtime

> **Status:** design / future implementation plan. This document is the post-renderer roadmap, not a claim that these features exist today.
>
> **Scope:** extend the existing C++/CUDA/OptiX renderer into a GPU-native, deadline-aware, multi-camera RGB simulation and perception backend for a warehouse/robotics demo. **v1 runs with pretrained models.** [Optional research modules](#finishing-v1-and-adding-research-modules) include training and deploying our own U-Net.

See the [120 FPS benchmark and optional adaptive inference and serving tracks](#120-fps-viewer-benchmark), [neural rendering experiments](#neural-rendering-experiments), the [custom CUDA kernel plan](#custom-cuda-kernel-plan) and the [benchmark protocol](#reconstruction-and-inference-benchmark-protocol) for implementation choices and acceptance tests.

## Complete GPUPlatform architecture

[Renderer phases 1–20](../PLATFORM.md#renderer-development-phases) and [runtime phases 21–33](#post-renderer-implementation-phases) lead to the [standalone v1 release](#finishing-v1-and-adding-research-modules). A–E are optional extensions. FlashServe is an independent backend that may later share GPU admission and memory controls through E.

```text
GPUPlatform
│
├── NeuralRenderRT v1 — Phases 1–33
│   ├── Custom CUDA/OptiX path tracer
│   ├── Neural reconstruction
│   ├── Multi-camera simulation
│   ├── TensorRT perception
│   ├── Custom CUDA kernels
│   ├── Adaptive GPU scheduling
│   └── 120 FPS viewer benchmark
│
├── A. Custom neural networks
│   ├── Dataset generation
│   ├── U-Net training
│   ├── Temporal denoising
│   ├── Learned indirect illumination
│   └── ONNX / TensorRT deployment
│
├── B. Neural graphics extensions
│   ├── NRD comparison
│   ├── Neural super-resolution
│   ├── DLSS / FSR / XeSS
│   ├── Neural radiance caching
│   ├── Neural texture compression
│   └── Gaussian splatting
│
├── C. Simulation integration
│   ├── OpenUSD
│   ├── NVIDIA Omniverse
│   ├── Isaac Sim
│   ├── Robotics sensor simulation
│   └── Optional ROS 2 integration
│
├── D. Adaptive inference extensions
│   ├── Multiple model sizes
│   ├── Precision selection
│   ├── Model residency
│   ├── Quality-aware model selection
│   └── Frame-budget optimization
│
├── E. GPU serving infrastructure
│   ├── Worker orchestration
│   ├── Model registry
│   ├── API gateway
│   ├── Redis / PostgreSQL
│   ├── S3 / MinIO
│   └── Observability
│
└── FlashServe — Independent project
    ├── LLM inference
    ├── Transformer kernels
    ├── Paged KV cache
    └── Token-level continuous batching
```

The [120 FPS benchmark](#120-fps-viewer-benchmark) measures viewer performance separately from sensor deadlines. B covers reconstruction techniques, while D chooses among validated implementations under load.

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
- Run the [spatial guide comparisons](#backend-decisions) and the edge-aware CUDA baseline on identical noisy frames.
- Integrate the OptiX AI Denoiser with guide images and persistent scratch/state allocations.
- Compare 1/2/4-SPP raw, denoised, and high-SPP *evaluation* references; record latency/quality.
- **Done:** GPU-only render-to-denoise path with image-quality comparison; no PyTorch training.

### Phase 23 — Temporal stability and motion
- Validate the [temporal history contract](#temporal-reconstruction-under-motion-and-dropped-frames) against the custom CUDA reprojection control.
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
- Compare [direct batch-slot packing](#camera-rgb-to-tensorrt) against the model reference before optimizing.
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
- Separate **sensor frame deadlines**, **inference freshness deadlines**, and the **120-FPS viewer target (8.33 ms)**.
- Predict render and inference cost using measured per-mode/shape/scene telemetry; reserve scheduling headroom.
- Select SPP, render resolution, temporal quality, reconstruction mode and per-camera priority; control batch waiting and backpressure.
- Use hysteresis, deadline-aware admission, and safe overload behavior (drop obsolete requests rather than hiding lateness).
- **Done:** demonstrably improves quality or deadline reliability versus a fixed configuration under changing scene complexity.

### Phase 29 — Optional super-resolution and inference variants
- Compare bilinear and native rendering with OptiX spatial and temporal 2× reconstruction first. Evaluate a separate pretrained SR engine only if compatible.
- Prefer SR on viewer/display RGB; explicitly measure whether it helps or harms perception before using it there.
- If compatible, compare FP16 and other supported inference precisions/engine profiles with measured accuracy effects.
- **Done:** benchmarked accuracy/latency tradeoffs, not an unverified model-quality claim.

### Phase 30 — GPU performance engineering
- Publish the [kernel evidence](#kernel-verification-and-performance-evidence) for each retained variant.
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

## Finishing v1 and adding research modules

**Release v1 at Phase 33.** A user can replay a warehouse route, see synchronized camera feeds and detections, and reproduce a performance report on one documented GPU. The release works with the bundled configuration and documented pretrained dependencies. No training run, external simulator installation or experimental model is required. Everything below is planned work.

| Milestone | Deliverable that can stand on its own | Exit test |
|---|---|---|
| Phases 1–20 | Renderer and repeatable evaluation capture | Replay a fixed pose, compare low/high-SPP frames with aligned primary guides and publish baseline timings. |
| Phases 21–25 | Single-camera end-to-end demo, then two-camera replay | Toggle raw and OptiX output. Match each TensorRT detection to its original camera, time and frame even when the result arrives late. |
| Phases 26–30 | Bounded multi-camera runtime | Compare batch-one, deadline batching and adaptive quality on identical trajectories. Show overload behavior, memory use and deadline misses. Optional Phase 29 variants can be skipped. |
| Phases 31–33 | Versioned local product and report | Ship a documented scene and recorded trajectory source, two-camera configuration, setup and launch instructions, pinned model retrieval with licenses and checksums, replay tests and benchmark manifest. Demonstrate a clean installation without add-ons. |

**Release test.** Run a fixed 60-second, two-camera replay at a declared sensor rate, then an overload replay. Account for every request as delivered, dropped or failed. Report on-time results separately. Require zero cross-camera associations, stale buffer reuse and unreported failures. Demonstrate history reset after a cut, correct behavior with optional modules disabled and stable memory after warm-up. Report the highest sustainable measured mode. Higher camera counts, live Isaac Sim, cloud deployment and 120 FPS remain extensions. Archive the v1 configuration and reference results before changing defaults.

### Extension points

- **Scene input** through `ISceneSource` supplies scene assets, calibrated poses, world updates and simulation time. **Rendered input** through a separate frame adapter supplies already rendered images. A recorded source must be able to replay both contracts without a live simulator.
- **Reconstruction** through `IReconstructor` exposes required guides, supported dimensions, color convention, history and scratch requirements. Enqueue a read-only frame on a supplied CUDA stream into a distinct output and return a ready event. Reset by camera and configuration generation. Select raw, OptiX or the optional U-Net per camera. Keep the perception engine, context, batch queue and memory budget separate.
- **Outputs** through `ISensorSink` preserve the source IDs and timestamp. A viewer-only effect cannot alter metric depth, instance masks, simulation time or detector input. Log fallback reasons and actual backend. A missing checkpoint must leave the core demo runnable.
- **Development order.** Start a U-Net dataset pilot after Phase 17, validate against OptiX after Phase 22 and integrate with the inference runtime after Phase 25. Keep experiments independently runnable and off the v1 critical path. Each extension gets a config, smoke test, measured baseline and disable switch before promotion.

### Add-on A — Train and deploy our own U-Net

**Question.** At the same camera deadline, can a small in-house network preserve thin geometry and detection recall better than raw or OptiX-denoised frames? Train offline with our renderer. Deploy the frozen checkpoint through TensorRT. This is a new model trained from random initialization, independent of the vendor denoiser. Start with single-frame denoising.

1. **A1 • Generate paired data.** Extend Phase 17 manifests with scene and asset hashes, pose, intrinsics, resolution, frame time, exposure, pixel filter, SPP, bounce limits, lighting, material version and disjoint random streams. Example pair: 1 SPP → 256 SPP, both at 3 bounces. Check reference convergence on difficult crops at 512 SPP before scaling capture. Store linear floating-point RGB and primary guides losslessly. Validate finite values, dimensions, alignment and background conventions. Keep the high-SPP image out of all network inputs.
2. **A2 • Prevent leakage.** Split by scene/layout and trajectory before generating crops. Keep related cameras, adjacent frames, alternate seeds and crops of the same scene together. Reserve unseen lighting and moving objects for stress tests. Freeze a final test set outside model and scheduler tuning. Start with a diffuse box, several object arrangements and distinct warehouse layouts. Record asset permissions. Verify that a tiny model can overfit a handful of aligned patches before an expensive training run.
3. **A3 • Build a baseline.** Implement a compact [U-Net](https://arxiv.org/abs/1505.04597) in PyTorch. Start with RGB only, then 11 channels comprising noisy RGB (3), albedo (3), signed camera normals (3), normalized forward depth (1) and hit mask (1). Use a fixed depth scale and zero invalid guides. Train each input variant separately. Compare three downsampling stages, widths 32/64/128 with a 256-channel bottleneck, 3×3 convolutions and ReLU, bilinear upsampling with skip concatenation and a 1×1 RGB head. Pad to multiples of eight and crop back. Skip connections preserve spatial detail while lower-resolution features provide context.
4. **A4 • Train and evaluate.** Start with 128×128 aligned crops, AdamW and a validation-based checkpoint. Use a fixed positive exposure scale s and transform linear nonnegative RGB with `log1p(RGB / s)`. Minimize mean absolute error in that space, invert with `s * expm1(prediction)` in FP32 and check for nonfinite values. Evaluate highlights in linear HDR too. Record training seeds, learning rate, precision, dataset split hashes and weights. Start without geometric augmentation. Any flip must also transform directional guides. Compare raw, the CUDA filter, OptiX and both U-Nets on the same held-out frames.
5. **A5 • Export and integrate.** Use [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx_export.html). Validate PyTorch → ONNX Runtime → TensorRT FP32 → FP16 on identical saved tensors before measuring speed. Start with a fixed shape and batch one. Then add tested shape profiles. Store weights, model hash, tensor schema, transforms and build environment together. Rebuild engines for the deployment target. Keep Python and training dependencies outside the C++ runtime.
6. **A6 • Write custom CUDA kernels.** Implement `packDenoiserInput` for strided float4 → normalized planar guides and `unpackDenoiserOutput` for inverse HDR mapping and cropping. Compare with the training transforms on an HDR ramp, invalid depth, odd dimensions and padded rows. Test a fused variant against staged kernels. If tiling is required, measure halo size, seam error and added latency. Profile under simultaneous perception, including workspace and queue contention.
7. **A7 • Decide whether to ship.** Compare quality, flicker, small-object recall, p95/p99 latency, on-time detections and peak VRAM with the v1 backend. Publish the checkpoint or reproducible training recipe where licenses permit, model card, failure crops and measurements. A slower or less reliable model can remain a reproducible research result. Retain the baseline as the default until a mode meets the declared acceptance thresholds.

**Separate learning objectives.** After spatial parity, try a temporal U-Net with reprojected previous output, motion validity and reset tests from Phase 23. Train on sequences and evaluate accumulated drift. For learned indirect illumination, capture 0/1-bounce inputs and 8-bounce references under a different task ID. Compare against equal-depth denoising and equal-time tracing. Missing light is ambiguous. Report energy bias and failures under unseen lighting. Never pool these pairs into the ordinary denoising benchmark.

### Add-on B — Super-resolution and novel views

- **Same camera, larger image.** Run Phase 29's bilinear, OptiX joint 2× and pretrained SR comparisons first. Optionally train a separate 2× U-Net head on actual low-resolution noisy renders paired with native high-resolution references at matched field of view and pixel footprints. Compare a two-pass denoise → upscale pipeline with joint reconstruction at equal time. Use CUDA resampling and tile stitching. Inspect text, thin rails, temporal shimmer and missed detections. Viewer output is the first deployment target.
- **New camera position.** For a true novel-view experiment, [AnySplat](https://github.com/InternRobotics/AnySplat) documents a pretrained multi-view to Gaussian pipeline. Start offline with calibrated held-out viewpoints of a static aisle. Align scale and coordinates to the simulation and compare with geometry-rendered views. Measure scene preparation, view synthesis cost, coverage holes and occlusion failures independently. Keep dynamic actors and labels tied to simulation geometry. This remains a distinct renderer experiment.
- **Other comparisons.** Try [published OIDN weights](https://github.com/RenderKit/oidn-weights) through OIDN's supported format, or [Neural Partitioning Pyramids](https://github.com/balintio/nppd) on its reference inputs. [Adobe SBMC](https://github.com/adobe/sbmc) needs sample-level features, so budget a separate capture schema. Verify weight terms, input semantics and reference execution before attempting any conversion. DLSS, neural texture compression and online radiance caching keep their separate prerequisites below.

### Add-on C — Omniverse and Isaac Sim

**First route, recommended.** Export supported OpenUSD assets and recorded time-stamped poses. Convert units, up axis, handedness, camera conventions and material subsets in Phase 31. Our OptiX backend renders the frames and provides exactly the guides used in training. Move to a live Kit/Isaac state adapter only after matching a reference pose, projected landmarks, depth and moving-object timestamps. Compare an offline replay against live playback.

**Second route, external camera frames.** Consume [Isaac Sim camera outputs](https://docs.isaacsim.omniverse.nvidia.com/latest/sensors/isaacsim_sensors_camera.html) through a version-pinned adapter. Inspect available [RTX render outputs](https://docs.omniverse.nvidia.com/rtx/aov.html), exposure, prior filtering, guide spaces, latency and buffer lifetime. Start with recorded frames and explicit copies. Permit GPU interop only after verifying device, ownership and fences. Validate on held-out simulator frames for domain shift. If only tone-mapped or already denoised RGB is available, bypass the HDR network or use a separately validated RGB model. Do not fabricate missing guides or assume access to raw noisy radiance.

**Integration test.** Replay two cameras with known IDs and a moving occluder. Verify capture time versus delivery time, orientation, depth units, reset behavior and absence of double filtering. Return a processed preview or perception result to a separate consumer. Replacing the built-in Omniverse RTX renderer or its internal denoiser is outside this adapter contract.

## 120 FPS viewer benchmark

**Phase 28 defines the controller. Phase 30 profiles it. Phase 33 publishes the result, even if the GPU misses the target.** The required deliverable is a reproducible measurement. Reaching 120 FPS is a stretch goal. The two-camera product can ship independently of the result.

| Workload | Clock | What counts |
|---|---|---|
| Interactive spectator | 120 Hz, 8.333 ms per display slot | A newly rendered and reconstructed view with its own pose and frame ID. Track presentation cadence separately from rendering latency. |
| Robot cameras | 30 or 60 Hz each, 33.333 or 16.667 ms per capture | One time-stamped capture per camera per requested slot. Report per-camera rates and drops even when the aggregate rate looks good. |
| Perception | Explicit maximum age per camera | Time from sensor capture through reconstruction, queueing, preprocessing, inference and postprocessing to usable detection. A late result remains late even if inference alone was fast. |

1. Replay the same 60-second route after warm-up with viewer alone, sensors plus perception alone, then both together. Start at 1920×1080 viewer output and two 720p sensors at 30 Hz. Repeat with 60 Hz and four cameras where feasible. Publish GPU, driver, display refresh, presentation mode, camera settings, seeds and the measured sustainable configuration.
2. For 7,200 scheduled viewer slots, count on-time fresh frames, misses, duplicates and dropped requests. Count at most one success per slot. Measure present intervals and request-to-present latency separately at p50/p95/p99. Report longest miss streak, input/output resolution, quality and model changes. Use one monotonic clock for wall-time deadlines. CUDA events measure GPU stages. If presentation telemetry is unavailable, label the result render throughput only. Report any interpolated display frames separately.
3. Compare fixed quality, adaptive rendering alone, then joint rendering and model selection. Use the same camera trajectory and perception load. A 120 FPS average can hide stutter. Report sustained 120 Hz only for a window with a fresh presentation in every slot, and always disclose sensor misses and detection quality.
4. Under overload protect sensor deadlines first. Reduce viewer cost or skip a viewer update, record the reason and show recovery after load falls. A profiler trace should explain at least one missed deadline. Do not add overlapping stage durations to infer end-to-end latency.

## Further extensions after the viewer benchmark

### Add-on D — Adaptive model selection

Extend the Phase 28 controller without requiring every backend to be installed. A mode is a tested combination of internal resolution, 1/2/4 SPP, bounce limit, spatial or temporal reconstruction, upscaler, model size, precision and batch profile. Keep the target illumination fixed for denoising comparisons. Label any reduced-bounce tradeoff separately.

- **Backend inventory.** Add NVIDIA NRD as a non-neural spatiotemporal baseline alongside OptiX and the optional U-Net. Evaluate AMD FSR and Intel XeSS alongside DLSS and the CUDA resize baseline. Record exact versions, required graphics API, motion/depth/jitter conventions, licensing and interop costs. Run a supported sample first. Mark incompatible backends unavailable and keep OpenGL presentation working.
- **Model ladder.** Start with two measured choices. Add small, medium and large denoisers or upscalers only when distinct weights or engine variants exist. Compare FP32 and FP16, then FP8 only on compatible hardware, operators and validated model exports. Check precision-specific errors, memory and recall. Do not assume that the biggest model is best.
- **Offline profiling.** Record quality, small-object recall, p95/p99 cost, peak VRAM, engine warm-up and switching overhead by camera count and workload. Remove dominated modes. Keep engine identity, active profile, residency and history compatibility in the registry.
- **Runtime decision.** Reject modes outside the VRAM budget, quality floor or sensor freshness limits. Use observed queue delay and mixed-workload timings to predict completion with headroom. Select the best feasible viewer quality. Include switch cost, reset incompatible history, require a minimum dwell time and use hysteresis for upgrades. If none fit, fall back to the cheapest validated mode and report missed work.
- **Exit test.** Replay a burst of sensor arrivals, a camera cut and a model eviction. Compare the joint controller against fixed and render-only policies. Report switch count, cold starts, late results, quality and memory. Keep a simpler controller if it wins.

### Add-on E — GPU inference serving after v1

Build on the Phase 32 local interface. Keep the single-machine demo runnable without external services.

1. **API and workers.** Add gRPC submission and streaming results, optional REST job management, request IDs, deadlines, bounded queues, cancellation, backpressure and retry-safe job state. Start with one GPU worker managing colocated render and inference stages. Measure transfers before splitting workers across processes or hosts.
2. **Registry and residency.** Version scenes, weights, TensorRT build manifests and compatible profiles. Reserve memory before admission, pin in-flight resources until completion events fire and evict only idle entries. Measure load time, hit rate and eviction stalls. Test missing artifacts and worker restart.
3. **Control plane.** Use PostgreSQL for durable metadata, Redis for transient coordination where needed and S3/MinIO for versioned artifacts and asynchronous captures. Keep full-resolution frame buffers on the GPU during local inference. Test service outages without blocking a local camera loop on per-frame database calls.
4. **Operations.** Expose queue depth, on-time goodput, p99 latency, GPU memory, model switches, drops and worker failures through Prometheus/Grafana. Replay overload and recovery. Demonstrate bounded memory, correct result attribution and no duplicate completed jobs after retries.
5. **Shared GPUPlatform extension.** Keep FlashServe's transformer kernels, paged KV cache and token-level continuous batching separate. Later compare isolated execution against a shared admission controller with VRAM reservations for both backends. Measure camera deadlines alongside LLM time-to-first-token and inter-token latency.

## Neural rendering experiments

**Proposed work for Phases 21–33.** Can a reconstructed 1-SPP frame preserve a distant worker, a pallet edge and a moving forklift as reliably as spending the same GPU time on extra rays? Measure the answer separately for the viewer and the detector. Keep the original Phases 1–20 intact. Their captures, timing harness and profiling tools supply the baselines.

### Which renderer output reaches each consumer?

```text
OptiX path tracer → immutable linear HDR + primary guides + geometry IDs
   ├─ raw HDR ───────────────────────────────────┐
   ├─ spatial denoiser ──────────────────────────┤ select one RGB candidate
   └─ temporal denoiser OR joint 2× reconstruction ┘
                       ├─ fixed camera response → model preprocessing → TensorRT perception
                       └─ display transform → optional display-only SR → viewer
geometry IDs + depth → independent visibility and annotation evaluation
matched high-SPP replay → offline image comparison
```

Run comparisons by replaying the same input or by forking a read-only frame during evaluation. In a timed production trial run only the selected path. A second neural pass can add latency and amplify artifacts. Benchmark joint reconstruction and sequential passes as separate alternatives. Preserve raw frame IDs, poses, timestamps and geometry on every branch. Never create a new sensor observation by interpolating viewer frames.

### Backend decisions

| Order | Candidate and role | What would justify keeping it? |
|---|---|---|
| Control | Raw 1/2/4 SPP, native high-SPP and bilinear 2×. Add a small edge-aware CUDA filter as a non-neural baseline. | Quantifies how much improvement comes from additional rays, simple filtering or resampling alone. |
| First, Phase 22 | [OptiX 9.1 HDR denoiser](https://raytracing-docs.nvidia.com/optix9/guide/optix_guide.251118.A4.pdf#page=170). Use the SDK directly on device images. | Compare noisy color alone, color + albedo, then color + albedo + normal. Retain guides that improve detail enough to justify their preparation cost. |
| Second, Phase 23 | OptiX temporal denoising at native resolution. | Beats spatial filtering on stable regions while preserving newly visible edges and meeting per-camera deadlines. |
| Third, Phase 29 | OptiX `UPSCALE2X` and `TEMPORAL_UPSCALE2X` model kinds. Feed low-resolution noisy input directly. | Compare 640×360 → 1280×720 against bilinear, spatial denoise + bilinear and native 1280×720. A quarter of the primary pixels does not imply a fourfold end-to-end speedup. |
| Independent control | [Open Image Denoise RT](https://www.openimagedenoise.org/documentation.html) with HDR, albedo and normals. Start on captured frames, then test CUDA device support and buffer sharing. | Provides an independent spatial comparison. Record backend, staging, synchronization and guide preparation. Exclude CPU runs from GPU-only rankings. |
| Optional TensorRT experiment | [Real-ESRGAN x2plus](https://github.com/xinntao/Real-ESRGAN/blob/master/docs/model_zoo.md) as a candidate for display RGB. | Check weight licensing, input range, color order, export support and operator parity first. Compare the original model, ONNX and TensorRT on fixed crops. Inspect invented lettering, oversharpening, tile seams and flicker. Retire if infeasible. |

The first three OptiX experiments share the [SDK denoiser API and model definitions](https://raytracing-docs.nvidia.com/optix9/api/group__optix__types.html). For version-specific headers and samples, use the [NVIDIA SDK releases](https://github.com/NVIDIA/optix-sdk/releases) and the installed 9.1 guide, chapter 16. Record the installed SDK, driver, model kind and enabled guides. TensorRT perception stays independently selectable. An external SR engine gets its own model hash, workspace budget, context and timings.

### Frame contract and denoiser lifecycle

1. **Phase 21, geometry.** Keep linear RGB radiance separate from alpha, debug colors and presentation. Export first-visible diffuse albedo before lighting, a signed unit shading normal, hit mask, ray distance and instance ID. Preserve the stored Phase 10 normal. Derive a camera-space guide in an adapter using the view rotation and an explicit camera-axis convention. A debug color of 0.5 represents a zero component and cannot be used directly. Test a known plane under camera rotation.
2. **Depth.** For a normalized camera ray, positive forward depth is `hitT * dot(rayDir, cameraForward)`. A front-facing plane should have constant forward depth even where radial distance grows towards the corners. Keep the background mask explicit. Record jitter, sample policy and which primary hit provides the guides, especially at silhouettes.
3. **Memory.** Describe each image by pointer, format, dimensions, pixel stride, row stride, owner and ready event. Query model requirements with `optixDenoiserComputeMemoryResources`, allocate state and scratch, then call `optixDenoiserSetup` outside the steady-state loop. Match the SDK's HDR intensity or average-color settings to the model. Keep HDR values above one. Reconfigure on dimension or model changes. Fence scratch reuse or isolate concurrent invocations.
4. **Photometry.** Keep a single documented exposure, tone curve, transfer function and channel order for all detector comparisons. Match the pretrained model's expected input. For display-only SR use the model's own color convention. Lock exposure across replay to avoid confusing exposure changes with temporal flicker.
5. **Failure handling.** Log the requested and actual backend, failure reason, guide availability and fallback cost. Use spatial filtering on a history reset when necessary, then raw RGB if reconstruction is unavailable. Never silently compare fallback frames as successful neural output.

### Temporal reconstruction under motion and dropped frames

For a rigid moving object, take the current hit in object coordinates and project that same point with each frame's object transform, camera and intrinsics. In homogeneous notation, `p_t = pixel(P_t V_t M_t x_local)`, where `pixel` performs perspective division and viewport mapping. Camera-only motion is insufficient for a moving forklift. Reject invalid projections behind the camera.

At each current pixel store the previous-to-current displacement in pixels for OptiX, `flow = p_now − p_prev`. For a feature that moved from x=100 to x=106, the current pixel stores +6 and a backward lookup reads 106−6=100. Define the image origin and Y sign explicitly. Track jitter separately and apply the selected SDK convention once. Confirm direction with a synthetic translation before enabling moving geometry. See the [OptiX guide on temporal flow and guides](https://raytracing-docs.nvidia.com/optix9/guide/optix_guide.251118.LTR.pdf#page=172).

- Key history by camera, resolution, projection, model and configuration generation. Hold previous output, required internal guides, transforms and frame ID. Ping-pong previous/current buffers and follow the model's first-frame initialization rules, including clearing required internal guides. A recycled buffer is never valid history by itself.
- For the independent CUDA reference, reproject and compare predicted previous depth to sampled previous depth in the same coordinate frame. Reject offscreen samples, mismatched IDs, incompatible normals and depth discontinuities. Use this mask for diagnostics and reference blending. Pass only documented guide inputs to OptiX.
- Reset on cuts, stream restarts, incompatible changes and unsupported gaps. Initially reset after any dropped frame. Later test flow against the last **consumed** frame with matching transforms. Interleave cameras A/B and compare against isolated replay. A reset frame must agree with a fresh first-frame run within declared tolerance.
- Test a stationary camera with fresh random seeds, lateral pan, moving occluder, lighting switch, rapid turn and abrupt cut. Inspect trail length behind moving edges, first-frame recovery and stationary noise. A frozen output can score well on flicker alone.

### Other neural graphics paths

| Option | Integration cost and decision |
|---|---|
| [DLSS Ray Reconstruction](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_RR.md) | Separate viewer prototype. Budget for a supported D3D/Vulkan integration, resource synchronization, camera constants, jitter, motion, depth and material guides. The existing OpenGL presentation path cannot simply call this as an OptiX filter. First demonstrate a supported sample and account for interop copies. |
| [Neural radiance caching](https://research.nvidia.com/labs/rtr/publication/muller2021nrc/) | Estimates indirect light during path tracing. The cited method learns online, which requires training inside the live renderer. Defer to a separate research branch. A useful control is equal-time fixed bounce depth versus cached path termination, measuring bias after lights move. |
| [Neural texture compression](https://github.com/NVIDIA-RTX/RTXNTC) | Relevant once texture residency dominates VRAM. Compare precompressed assets with conventional block compression at matched quality. Measure decode cost, material bandwidth and impact on simultaneous inference. Keep asset fitting outside the runtime. |
| [3D Gaussian splatting](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) | A different scene representation for novel views. Consider a prebuilt static warehouse background only in an isolated experiment. Camera coverage, occlusion against dynamic meshes, metric depth and instance labels require separate validation. |

## Custom CUDA kernel plan

Write the simplest correct version first. Keep optimized variants behind the same test harness. The first three portfolio deliverables are **guide preparation and error reduction**, **temporal reprojection**, and **fused detector input packing**. These exercise geometry, parallel algorithms and inference integration without replacing vendor inference engines. The phase numbers identify integration points. No new prerequisite is added to Phase 11.

| Phase | Candidate kernel and purpose | Correctness baseline and optimization question |
|---|---|---|
| 15–17, optional evaluation work | `accumulateRadiance` updates a per-pixel mean with `mu += (sample − mu) / n`. `reduceError` returns sum of squared RGB errors, maximum error, valid count and nonfinite count. | Check against CPU double precision, identical images and a single changed pixel. Compare in-raygen accumulation with a separate pass. Compare block reductions plus a second pass with CUB. Avoid one global atomic per pixel. |
| 18–21 | `prepareGuides` reads hit flags, normals, ray directions and distances, writes camera normals and forward depth, and optionally packs supported half formats. | CPU transform on a known plane and sphere. Include padded row pitches, misses and unaligned widths. Compare fused versus separate passes and FP32 versus half storage near thin edges. |
| 22 | `filterAtrous` uses a dilated 5×5 stencil. Weight neighbors by position, normal agreement and depth difference, then normalize. | Compare with scalar reference on flat fields and a depth step. Benchmark direct reads versus shared tiles with halos at strides 1/2/4. Larger halos can erase reuse gains. |
| 23–24 | `makeFlow`, `validateHistory`, `reprojectHistory` implement the rigid transform, disocclusion mask and non-neural temporal control above. | Test signed six-pixel translations, invalid UVs, revealing a stationary background, moving objects, cuts and interleaved cameras. Compare point versus bilinear RGB sampling. Keep IDs discrete. |
| 25–26 | `packDetectorInput` writes each selected camera directly to its TensorRT batch slot. Fuse resize, letterbox, color conversion, normalization, channel reorder and precision conversion where equivalent. | Compare staged FP32 and model reference preprocessing at batch 1, 2 and 4. Test portrait, landscape, odd widths, padding and channel impulses. Compare staged, fused and library paths at equal output quality. |
| 25–26, model dependent | `decodeCandidates` and `compactCandidates` threshold and compact detections with ballots/prefix sums. Optionally implement class-aware NMS if required by the model. | Compare with model-native decode/NMS using empty outputs, equal scores, overlapping classes and capacity overflow. Define deterministic tie breaking. Skip NMS when the engine already performs it. |
| 27–28 | `reduceFrameStats` produces per-camera luminance, variance and motion summaries from tiles. Copy only summaries for scheduling. | Compare CPU histograms and CUB reductions. Test hot bins and simultaneous cameras. Count event waits and readback delay before using statistics in the controller. |
| 29–30 | `resizeBilinear` supplies the SR baseline. Optional `stitchTiles` blends overlapping model outputs for large frames. | Validate pixel centers, edges and impulse response. Compare tiled versus whole-frame output, peak scratch size and seam error. Keep tiling only if memory savings justify extra work. |

### Camera RGB to TensorRT

For source dimensions W×H and target U×V, compute the aspect-preserving scale `s = min(U/W, V/H)`. Store the actual rounded resized dimensions, integer left/top padding and effective X/Y scales for each batch slot. For 1280×720 → 640×640 the active image is 640×360, with 140 rows above and below. Padding has to match the model's preprocessing convention.

Assign a thread to each output pixel. For half-pixel sampling use `srcX = (x − left + 0.5) / scaleX − 0.5` inside the active image and likewise for Y. Clamp source taps at borders. Apply nonlinear conversion and interpolation in the same order as the reference. For packed NCHW the element index is `((b*C+c)*V+y)*U+x`. Check the engine's actual tensor format and strides before using that formula. Invert the saved resize and padding on decoded boxes, then attach the camera and frame IDs from slot b.

A 640×640 RGB FP32 intermediate costs 4,915,200 bytes. Removing one full write and reread saves 9,830,400 **logical** bytes per image, or 39,321,600 bytes at batch four. Cache hits, extra taps and register pressure determine the measured gain. Record actual traffic and end-to-end time. Do not infer a speedup from this calculation.

### Kernel verification and performance evidence

- Start with a 2D launch such as 16×16 and compare 32×8. Guard partial tiles. Exercise 1×1, 17×19, 1279×719 and production sizes, independent strides and non-default streams. Keep allocation and synchronization ownership in the renderer/runtime. Use explicit stream and completion-event contracts.
- Require exact IDs, masks and frame associations. Publish tolerances for float outputs using the CPU reference and precision rounding. Count NaNs and infinities as failures. Run [Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html) memcheck and applicable racecheck/synccheck tests before profiling.
- Time warmed batches with CUDA events on the relevant stream, and measure request-to-result latency separately with queueing included. Use Nsight Systems to identify idle gaps, transfers and dependencies. Use Nsight Compute on selected kernels for memory throughput, register spills, occupancy, divergence and shared-memory conflicts. Profile separately from latency runs.
- Report effective bandwidth as logical read + write bytes divided by elapsed seconds. Compare against measured device traffic. See [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) and [TensorRT performance guidance](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html). Benchmark graph replay only for compatible, stable shapes, buffer addresses and execution contexts.
- Deliver a reference test, a straightforward kernel, one optimized variant, a reproducible benchmark command and an annotated trace. Document a slower variant when it explains a bottleneck. Prefer the faster correct library implementation in production if the custom kernel loses.

## Reconstruction and inference benchmark protocol

1. **Freeze the experiment.** Save scene revision, trajectory, camera matrices, object transforms, frame IDs, sample seeds, SPP, bounce limit, lights, output resolution, exposure, driver, model versions and GPU settings. Reuse the same noisy input for paired filter comparisons. Use independent sample streams for references and check convergence by doubling reference SPP on selected frames.
2. **Start small.** Use a diffuse box with a shadow edge and colored walls, then warehouse shelving, narrow pallet gaps, reflective packaging when supported and a moving occluder. Start with a single 720p camera and a fixed detector. Promote two competitive modes to 2/4 cameras at 30/60 Hz where feasible. Measure at equal SPP, then at equal end-to-end time. Keep bounce depth fixed for denoising. Label reduced-depth experiments separately because they change illumination.
3. **Measure image fidelity.** Report linear HDR RGB RMSE, then PSNR and SSIM under one fixed display transform and range. For unit-range display RGB, PSNR is `10 log10(1/MSE)`. Report exact equality separately. Inspect crops of thin edges, text, shadows and small targets. Keep independent evaluation labels at target resolution when testing 2× output.
4. **Measure stability.** On valid reprojected pixels compare the reconstructed frame difference to the reference frame difference using the same warp. Report mean absolute residual, valid coverage and error on newly exposed regions separately. A method cannot improve its score by discarding difficult pixels. Include post-cut recovery and cross-camera isolation tests.
5. **Measure task utility.** Hold detector, confidence settings and preprocessing constant. Compare raw, reconstructed and high-SPP perception against visible geometry annotations mapped to supported classes. Report recall by apparent size, false positives and mAP where labels permit. Otherwise report detection consistency and state the missing ground truth. Include dropped frames in a separate on-time detection rate.
6. **Choose per consumer.** Predeclare acceptable small-object recall loss, deadline miss rate and VRAM ceiling before comparing runs. Reject modes that violate them. Among survivors compare p50/p95/p99 latency, queue wait, quality and memory. Keep a raw sensor path if denoising only improves the viewer. Report cold start separately and publish frame counts, repeat counts and spread across runs.

| Replay / mode | Input → output / SPP | Cameras / Hz | Render / reconstruct / pack / infer ms | End-to-end p95 / p99 | Miss % / peak MiB | HDR RMSE / temporal residual | Small-object recall |
|---|---|---|---|---|---|---|---|
| Fill from measured runs | — | — | — | — | — | — | — |

For Phase 33, publish paired crops and motion clips, the machine-readable run manifest, kernel correctness results, one annotated GPU timeline and a quality-versus-latency plot. Explain which mode the scheduler selected under load and why a rejected mode failed.

## Concrete demo / acceptance criteria

**Demo sequence**
1. Load a warehouse scene and a recorded robot trajectory.
2. Render two synchronized RGB camera streams at configured 30/60 Hz plus depth and object IDs.
3. Turn on pretrained OptiX denoising; toggle raw/denoised and show reference comparisons.
4. Feed frames to TensorRT perception; overlay time-stamped detections and show inference latency.
5. Enable cross-camera dynamic batching; expose queue wait, batch utilization and p95 inference delay.
6. Increase camera count or scene complexity; show the scheduler change rendering quality or drop stale work to protect deadlines.
7. Run the [120 FPS viewer benchmark](#120-fps-viewer-benchmark) and report the achieved frame rate and sensor impact.

**Quantitative report**
- Frame/sensor deadline miss rate, p50/p95 end-to-end sensor-to-perception latency (including queue), jitter, and aggregate FPS across cameras.
- OptiX render ms, denoise ms, preprocessing ms, TensorRT ms, batching wait, GPU memory peak, and GPU utilization.
- SSIM/LPIPS/PSNR against a high-SPP RGB reference on matched poses; perception mAP/recall or task-relevant detection consistency against geometry-derived annotations.
- Ablations: with/without denoising, batch 1/static/dynamic, one/four cameras, fixed/adaptive SPP/resolution, graphs on/off where supported.
- Never claim a 120 FPS or speedup result before it has been measured.

## Implementation boundary: what we are NOT building now

- The v1 runtime has no training dependency. Add-on A owns offline training, export and optional custom inference.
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
