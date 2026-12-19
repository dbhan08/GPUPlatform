# neuralrender — Decision Log

Design decisions that influence code shape, scoped by phase. Each entry: context, options considered, chosen path, why, and when to revisit. Entries are append-only; supersede rather than edit.

Format template:

```
## YYYY-MM-DD — Phase N — <short decision title>

**Context.** What triggered the decision.
**Options.** Short bullet list of what was on the table.
**Chosen.** The option taken.
**Why.** The reason the chosen option won.
**Revisit when.** The future event that will make this worth reopening.
```

---

## 2026-10-05 — Phase 2 — Payload transport: direct-write miss, defer PRD/pack-pointer

**Context.** Phase 2's definition of done is "no geometry, every ray misses, miss writes a gradient." The miss program needs to produce a color per pixel; raygen builds the ray. The question was whether to introduce a `PerRayData` struct + pack-pointer payload now (so raygen owns the final framebuffer write) or let the miss program write to the framebuffer directly.

**Options.**
- **A. Direct-write miss.** Miss reads `optixLaunchParams.frameBuffer` and writes the pixel itself. Raygen's `optixTrace` takes zero payload registers.
- **B. PRD + pack-pointer now.** Miss writes `prd->color`; raygen packs a pointer to a stack-allocated `PerRayData` into two payload registers; raygen writes the framebuffer after `optixTrace` returns.

**Chosen.** A — direct-write miss.

**Why.** Phases are the scoping mechanism; adding Phase 5 (multi-bounce path tracing) machinery into Phase 2 defeats the phased roadmap. Direct-write is the smallest shape that satisfies Phase 2's goal, keeps the data flow legible (`raygen → optixTrace → miss → framebuffer`), and the PRD struct will likely need to grow richer than `{ float3 color; }` by the time we actually need it — so pre-wiring it today does not avoid the eventual rewrite.

**Revisit when.** First phase that needs raygen to receive something back from a trace — i.e. the first closest-hit shader with real shading, or when multi-bounce path tracing lands (Phase 5-ish). At that point introduce `PerRayData` with the fields that phase actually needs, not speculative ones.

---

## 2026-10-05 — Phase 2 — Camera parameters stay inline in raygen, no `Camera` substruct yet

**Context.** Debate on whether to add `Camera { position, U, V, W }` to `LaunchParams` now so Phase 3+ is a host-side swap, vs. leave the camera hard-coded in raygen (origin at `(0,0,0)`, direction `(u*aspect, v, -1)`).

**Options.**
- **A. Hard-code in raygen.** Classic temporary camera; direction built from screen coords inline.
- **B. Add `Camera` substruct to `LaunchParams` now.** Host feeds basis each frame; raygen reads `optixLaunchParams.camera`.

**Chosen.** A — hard-code the temporary camera in raygen.

**Why.** The roadmap already schedules a dedicated camera phase. Pulling `Camera { position, U, V, W }` into `LaunchParams` early just to avoid a struct change later means Phase 2 carries machinery that serves no Phase-2 goal. The temporary origin-at-zero/looking-down-Z camera *is* the correct Phase-2 camera.

**Revisit when.** Camera phase (orbit/FPS controls, FOV from host). That is the moment to design the `Camera` struct against real requirements, not speculative ones.

---

## 2026-10-05 — Phase 2 — Traversable handle stays inline `0`, no field in `LaunchParams` yet

**Context.** `optixTrace` needs an `OptixTraversableHandle`. Phase 2 has no acceleration structure, so the handle is `0` (every ray immediately misses). Choice: leave it inline as `static_cast<OptixTraversableHandle>(0)` in the raygen call, or add `OptixTraversableHandle traversable` to `LaunchParams` now (initialized to `0` host-side) so Phase 3 is a host-only swap.

**Options.**
- **A. Inline `0` in raygen.** `LaunchParams` stays free of OptiX types.
- **B. Add `traversable` field now.** Phase 3 only needs the host side to assign the real handle; the device-side `optixTrace` call never changes.

**Chosen.** A — inline `0`.

**Why.** Marginal call, but adding the field means `launchParams.h` (currently CUDA-only via `cuda_runtime.h`) pulls in `optix.h` early. The Phase-3 edit is a one-liner — `0` → `optixLaunchParams.traversable` — not worth the earlier header surface.

**Revisit when.** Phase 3 (first GAS build). Add the field in the same commit that introduces the acceleration structure.

---

## 2026-10-05 — Phase 2 — Output buffer named `frameBuffer`, no G-buffer siblings yet

**Context.** Future phases add `normalBuffer`, `albedoBuffer`, `depthBuffer`, `motionBuffer` for the denoiser input pipeline. Choice today: rename to `colorBuffer` to set vocabulary, or keep `frameBuffer`.

**Options.**
- **A. Keep `frameBuffer`.** One output today, naming captures intent as "the frame shown on screen."
- **B. Rename to `colorBuffer`.** Signals that siblings are coming; aligns with G-buffer phase vocabulary.

**Chosen.** A — keep `frameBuffer`.

**Why.** Same principle: no need to seed Phase 4 vocabulary into Phase 2 code. When G-buffer channels land, rename and introduce siblings together in one phase-coherent commit.

**Revisit when.** G-buffer phase (Phase 4-ish per the renderer roadmap). Rename + add siblings in that phase's first commit.

---

## 2026-12-08 — Phase 8 — Depth is radial distance; misses store `0`

**Context.** Phase 8 stores `depth = distance(camera, hit_position)` in a separate `float` buffer. Two choices: which distance to store, and what to write when a primary ray misses.

**Options.**
- Distance: radial (`hitT`, since raygen normalizes the ray direction) vs. planar view-space depth (`hitT * dot(dir, forward)`).
- Miss value: `0`, `-1`, a large far value, or `+inf`.

**Chosen.** Radial distance, written as `depthBuffer[pixel] = hitT` in closest-hit. Misses write `0`.

**Why.** The roadmap specifies distance, and `hitT` is exactly that because the primary ray direction is unit length, so no extra math is needed. `0` cannot collide with a real hit because primary rays use `tmin = 0.001`, and it keeps the buffer finite, so later math and display mappings need no `inf` checks. Depth is written before the Normals/Depth early returns, so it's filled in every display mode. Shadow rays have closest-hit disabled and never touch it.

**Verified.** Read back the depth buffer for a 6 × 4 quad at `z = -5`, camera at the origin looking down -Z, 60° vertical FOV, 1280 × 720. Each probe matches the hand-computed `5 * sqrt(1 + (u·aspect·tan30°)² + (v·tan30°)²)`: pixel (640,360) = 5.000, (320,180) = 5.79962, (960,540) = 5.80516. Pixel (0,0) falls outside the quad and reads 0.

**Revisit when.** Phase 17 dataset export. Conventional depth EXRs and denoiser inputs often treat `0` as "at the camera" and use `+inf` or a far value for "no hit". Decide then whether to remap `0` at export time or change the miss value in the shader.

---

## 2026-12-12 — Phase 10 — Sampling the area light in the OptiX shader

**Context.** Each direct-light sample needs two repeatable fractions, one along each panel edge. Adjacent pixels and successive samples have closely related integer indices.

**Options.** Use the host standard library’s integer hash, use a small device-side mixer, or bring forward the full Phase 12 RNG.

**Chosen.** Use Chris Wellons’ 32-bit `lowbias32` mixer as `hashBits()`. Seed it from the pixel and frame indices. Sample `s` hashes the two slots `seed + 2*s` and `seed + 2*s + 1`. Taking the high 24 bits of each result and multiplying by 2⁻²⁴ gives `u, v` in [0, 1). A fixed pixel, frame and sample reproduce the same lamp point without storing RNG state per pixel. [Hash Prospector implementation](https://github.com/skeeto/hash-prospector#two-round-functions) · [Upstream Unlicense](https://github.com/skeeto/hash-prospector/blob/master/UNLICENSE)

**Why.** C++ leaves the integer hash algorithm to the implementation. An identity hash is permitted. With that implementation, inputs 100 and 101 both give zero after our eight-bit right shift. The standard hash requirements do not guarantee the high-bit mixing this sampler uses. Hash Prospector measures how changing one input bit affects the output bits. [C++ hash requirements](https://eel.is/c++draft/hash.requirements) · [cppreference implementation notes](https://en.cppreference.com/w/cpp/utility/hash#Notes)

**Verified.** In two minimal CUDA kernels compiled with CUDA 13.3, MSVC and `nvcc --optix-ir --relocatable-device-code=true`, the compiler rejected `std::hash<unsigned int>{}(x)` as a host-only call. The shader’s `hashBits(x)` compiled successfully. The identity example illustrates a portable sampling concern. The observed MSVC failure was the execution-space restriction. [NVIDIA CUDA execution-space rules](https://docs.nvidia.com/cuda/archive/13.3.0/cuda-programming-guide/05-appendices/cpp-language-extensions.html#execution-space-specifiers)

**Revisit when.** Phase 12 adds random dimensions for camera jitter and bounce directions. Keep the two-coordinate interface to the panel sampler so the RNG can change independently.

---

## 2026-12-12 — Phase 10 — Panel visibility and light samples per hit

**Context.** The Suzanne-and-floor scene needs a finite light source to show the transition from full shadow to full illumination. The camera can observe that transition on the floor even when the fixture itself is invisible.

| Decision | Chosen behavior | Reason and alternative |
|---|---|---|
| Lamp visibility | Use an invisible, one-sided rectangular emitter defined by a corner, two edges and emitted radiance in `LaunchParams`. | Sampling points on the rectangle is sufficient for direct lighting. A camera-visible fixture would also need intersectable geometry and emission on a camera hit. Revisit when a simulated camera needs to see the fixture in RGB and depth. |
| Light samples per hit | Default `lightSamplesPerHit` to 1. Use **L** to toggle between 1 and 16 for preview. | One sample preserves raw sampling noise for later pretrained denoiser evaluation. Averaging 16 light contributions at the same hit makes the soft edge easier to inspect, at higher shadow-tracing cost. A configurable count also permits a headless caller to select the mode. |

**Camera SPP.** Both settings use one center-of-pixel camera ray in Phase 10. The 16-sample preview selects 16 lamp points from that same surface hit. Keep the light sample count fixed and report it separately when comparing camera SPP later.

**Verified 2026-12-15.** Lit shading samples the rectangular emitter. In the interactive Suzanne-and-floor scene, pressing **L** once switched from 1 to 16 samples, holding the key kept that setting, and pressing again restored 1 sample.

A fixed-camera Release run on an RTX 5080 at 1280 × 720 measured the median of 51 calls to `Renderer::render()` per setting after 10 warm-up frames. The timing includes GPU synchronization and excludes framebuffer download and display. Noise is the root-mean-square difference in the linear blue channel between two consecutive frames across the full image.

| Lamp samples per hit | Median render time (ms) | Frame-to-frame noise (RMS) |
|---|---:|---:|
| 1 at startup | 0.130 | 0.07488 |
| 16 after switching | 0.504 | 0.01858 |
| 1 after switching back | 0.125 | 0.07468 |

For this scene and camera, the 16-sample preview reduced measured noise by about 4× and took about 3.9× as long to render.

---

## 2026-12-19 — Phase 10 — Keep the directional light next to the area light; drop ambient

**Context.** The Phase 10 commit (`635f3c3`) replaced the Phase 9 directional light with the area light instead of adding the area light alongside it. `light_direction`, `light_color` and `ambient` stayed in `LaunchParams` and were still set in `Renderer.cpp`, but no shader read them. Shadows were pure black. The roadmap's "Add sampled area lights" does not say whether Phase 9's light stays.

**Options.**
- **A. Area light only.** Delete the three unused fields.
- **B. Both lights.** Bring back the directional light as a second term added to the same pixel sum.

**Chosen.** B. `DirectionalLight sun { direction, irradiance }` replaces the three loose fields. The closest-hit shader adds `albedo/π · E · max(0, N·L) · visible` to the area light result. Setting either light's strength to zero skips its shadow rays, so sun-only, lamp-only and both can be selected from the host. The ambient term is removed.

**Why.**
- *Cheap.* One shadow ray per hit and no random sampling, so it adds no noise.
- *Dataset variety.* Phase 17 export gets hard sun shadows, soft lamp shadows, or both.
- *Noise-free baseline.* With the lamp off, the image is deterministic, so noise can be traced to the area light.
- *Units.* Both lights now use the Lambertian `albedo/π` BRDF, so their contributions add without a hidden factor of π. Phase 9's `light_color = 0.85` left out the 1/π, so `E = 0.85·π ≈ 2.67` reproduces the Phase 9 brightness.

**Default: sun off.** The sun ships with irradiance 0, and the 2.67 line stays commented out in `Renderer.cpp` for switching back. At 2.67 the sun added about 0.51 to the floor where the lamp added about 0.73. That filled in the lamp's penumbra and clipped lit areas above 1.0, so the soft shadows washed out and the sun's hard shadow dominated. A scene that wants sun light sets the irradiance explicitly. The sun stays a pure direction (zero angular size). An angular-radius sun would soften its edge by only about 1–2 pixels at this scene's scale.
- *Ambient.* It stood in for indirect light. Phase 11 computes indirect light directly, and a constant term would count it twice.

The sun's shadow ray starts from the same tangent-plane-corrected origin as the lamp samples. It applies the same nose-crease recheck from the 2026-12-11 bug, because that bug comes from where the ray starts, not from which light it aims at.

**Revisit when.** A scene needs more than one lamp or sun. At that point move to a light array with a count in `LaunchParams` and choose between summing all lights or sampling one per hit. Also revisit at Phase 11: shadows stay black until indirect light lands.
