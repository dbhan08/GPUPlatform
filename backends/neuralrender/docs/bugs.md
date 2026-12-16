# neuralrender — Bug Log

Observed defects, their symptom, the root cause (once known), and the fix. One entry per bug; status moves `open` → `investigating` → `fixed` → `verified`. Append-only; do not edit historical entries, add a follow-up block instead.

Format template:

```
## YYYY-MM-DD — <short title> — status: <open | investigating | fixed | verified>

**Symptom.** What was observed.
**Repro.** Minimum steps that reliably trigger it.
**Suspected cause / root cause.** What's wrong (fill in as it becomes known).
**Fix.** Commit hash or description of the resolution.
**Verified.** How the fix was confirmed (output, screenshot, test).
```

---

## 2026-12-06 — Rendered image is vertically flipped — status: fixed

**Symptom.** With the test triangle in view, pressing `Space` (world-up translation) made the triangle appear to slide *down* on screen, and `LShift` made it slide *up*. The static triangle itself rendered apex-down (▼) instead of apex-up (▲). Yaw and horizontal motion (`A`/`D`) looked correct, so only the vertical axis was wrong.

**Repro.** Build Phase 4, launch `neuralrender.exe`, point camera at the test triangle, press `Space`. Triangle slides down instead of up.

**Root cause.** OpenGL's `glBlitFramebuffer` treats the source framebuffer with origin at the bottom-left — pixel row 0 is drawn at the *bottom* of the window. OptiX's `launch_idx.y` instead counts rows from the *top* of the image. The raygen was computing `v = 1 - 2 * ((y + 0.5) / h)`, so `launch_idx.y = 0` produced `v = +1` (a ray toward the camera's local up). OpenGL then blitted that row to the bottom of the screen, so the entire image was mirrored across the horizontal axis. Input wiring was correct; the keys only looked inverted because the whole image was flipped.

**Fix.** `src/optix/programs.cu` raygen: changed `v = 1.0f - 2.0f * ((launch_idx.y + 0.5f) / h)` to `v = 2.0f * ((launch_idx.y + 0.5f) / h) - 1.0f`. Now `launch_idx.y = 0` produces `v = -1` (a down-ray), which OpenGL places at the bottom of the window. Shipped in commit `47e1cea`.

**Verified.** After rebuild, the test triangle renders apex-up. Pressing `Space` moves the camera up and the triangle visibly descends in the viewport, which is the correct relative motion. `LShift` is symmetric.

**Follow-up (2026-12-08).** The fix shipped in `47e1cea` was incomplete: it dropped the leading `1.0f -` but also omitted the trailing `- 1.0f`, leaving `v = 2.0f * ((launch_idx.y + 0.5f) / h)`. That maps rows to `v ∈ [0, 2]` instead of `[-1, 1]`, so the camera's forward direction lands at the bottom edge of the window and the top row looks up at twice the half-FOV. The flip itself was gone, which is why it read as fixed. Added the `- 1.0f` in `src/optix/programs.cu` raygen. Also note: the display path draws a fullscreen textured triangle in `Window::display`, not `glBlitFramebuffer`; the bottom-left row-0 convention is the same either way.

## 2026-12-07 — Shadow terminator triangles above Suzanne’s eyes — status: verified

**Symptom.** Isolated dark triangles appeared above the outer corners of Suzanne’s eyes. The shadow boundary on the cheeks also followed triangle edges.

**Repro.** Render `assets/suzanne.obj` with smooth vertex normals and the directional light `(0, 0.6, 0.8)`. For the original behavior, start shadow rays at `hitP + 0.001 * Ng` without the tangent-plane offsets. Compare front and three-quarter views. Removing visibility from the Lambert term makes the isolated triangles disappear.

**Root cause.** On some coarse triangles the smooth normal faces the light while the triangle itself faces away. A ray starting just above that triangle can cross it again on the way to the light. A small numerical bias alone cannot reconcile those two surface orientations.

**Fix.** In [programs.cu](../src/optix/programs.cu), `tangentPlaneOffset` computes an outward correction for each vertex tangent plane. The closest-hit shader blends those offsets with the hit’s barycentric weights and retains the geometric-normal bias. Only the shadow origin moves. The original hit position and smooth shading normal are preserved.

**Reference.** Johannes Hanika, [“Hacking the Shadow Terminator”](https://doi.org/10.1007/978-1-4842-7185-8_4), *Ray Tracing Gems II* (2021), chapter 4, §4.3, [Listing 4-1, p. 72](https://jo.dreggn.org/home/2021_terminator.pdf#page=8).

**Verified.** Compared matched 640 × 512 before-and-after renders from two camera angles on an RTX 5080. The isolated brow triangles disappeared in both views. Broad dark regions remain in the eye sockets and under the cheeks, consistent with ambient-only lighting. Narrow dark edges around the eyelids remain unclassified.

## 2026-12-08 — OBJ shapes share one material — status: verified

**Symptom.** All shapes in a loaded OBJ receive the same albedo. This leaves the roadmap’s per-object color requirement open.

**Repro.** Load an OBJ with two visible shapes. Changing the material in `Renderer::createSBT()` recolors both shapes together.

**Root cause.** `loadObj()` appends triangles from every shape to shared buffers and discards shape ownership. The triangle build input declares one GAS SBT record, and the renderer supplies one primary record containing one material.

**Selected fix (Option A).** Assign each nonempty OBJ shape a material and a dense shape index. Supply one shape index per triangle through `sbtIndexOffsetBuffer`. Pack a primary and a shadow hitgroup record for each shape. OptiX selects the material during traversal, so the existing closest-hit program can read it directly. The hitgroup table grows to `shapeCount * RAY_TYPE_COUNT` records, and the GAS offsets and SBT ordering must agree.

**Alternative (Option B).** Keep one hitgroup pair and upload a per-triangle material index plus a material array. The shader reads the index using the primitive ID, then fetches the material. This keeps the SBT small and supports shared materials, at the cost of a dependent lookup in the hit shader. The index could also supply the optional Phase 16 material-ID output.

**Verification pending.** Render two visible shapes with distinct assigned colors in one launch. Read back the albedo buffer at known pixels on each shape and on the sky. Check that shadowed pixels retain the receiving shape’s color and that a single-shape OBJ still renders with its default material.

**Follow-up (2026-12-08) — shipped as one row per (shape, material) pair.** Option A shipped with a finer row granularity than described above. Instead of one row per shape, `loadObj()` assigns one SBT row to each distinct material within a shape. Shapes that switch `usemtl` mid-shape no longer fail to load. Within a shape, faces with the same material reuse its row; rows are never shared across shapes. `MeshData` fields are now `triangleSbtIndices` (one row per triangle) and `sbtMaterials` (one `Material` per row). Faces without a material, or OBJs whose `.mtl` is missing, use the default albedo `(0, 0.5, 1)`; `reader.Warning()` is now printed so a missing `.mtl` is visible. `Renderer::buildAccel(mesh)` validates the row data, uploads it as `sbtIndexOffsetBuffer` with `numSbtRecords = rowCount`, and frees it after the build. `Renderer::createSBT(mesh)` packs `rowCount * RAY_TYPE_COUNT` hitgroup records ordered `[primary, shadow]` per row, matching the `optixTrace()` offset/stride. The hard-coded albedo in `createSBT()` is gone. No device-code changes.

**Checked so far.** A test OBJ with object `Left` (Red) and object `Right` (one Green face, one Red face) loads with 3 material rows. GAS, pipeline, and SBT setup complete without OptiX errors, and the render loop ran for 5 s. An OBJ referencing a missing `.mtl` prints the tinyobj warning and loads with 1 default row. On-screen colors and the albedo-buffer readback above are still unchecked. Move to `verified` once they are.

**Verified (2026-12-08).** Rendered the two-shape test OBJ on an RTX 5080: two red triangles and one green triangle appear in one launch. The red faces come from separate shapes, so each one uses its own SBT row. The Green face shares shape `Right` with a Red face and still renders in its own color, which confirms the per-(shape, material) rows. Checked visually only; the albedo-buffer pixel readback from the plan above was not done.

## 2026-12-08 — Back faces are lit as if they were front faces — status: verified

**Symptom.** Found in code review, not yet seen on screen. When the camera sees the back of a triangle, the Lambert term and the shadow ray both act on the front side. The back of a single-sided quad lights up whenever its front faces the light.

**Repro.** Render a single-sided quad with the directional light `(0, 0.6, 0.8)` on its front side, then move the camera behind it. Expected: ambient only. Before the fix: full direct light. Closed meshes such as Suzanne never show the bug, because rays only reach front faces.

**Root cause.** The closest-hit shader flipped `Ng` to agree with the interpolated vertex normal, but nothing flipped either normal toward the incoming ray. Three things then used the stored side of the surface instead of the side the camera sees: `facing = N·L`, the `bias * Ng` shadow offset, and `tangentPlaneOffset`. The shadow ray started on the far side and did not see its own surface as a blocker.

**Fix.** In [programs.cu](../src/optix/programs.cu), closest-hit computes `side = dot(Ng, rayDir) > 0 ? -1 : 1` and multiplies `Ng` by it. It also multiplies `facing` by `side` and passes `side` to `tangentPlaneOffset`, which then measures from the flipped vertex normals. The normal and albedo buffers and the Normals debug view still show the stored normal. Whether G-buffer normals should face the camera is left open for the denoiser phase. Front-face hits use `side = 1` and are unchanged.

**Verified (2026-12-09).** Readback harness `build/phase9_backface.cpp` (built by `phase9_backface.cmd`, same pattern as the Phase 8 readback) on an RTX 5080, 1280 × 720. It renders `build/phase8_plane.obj` (quad at z = -5, normal +Z, default albedo `(0, 0.5, 1)`) and checks every hit pixel, using the depth buffer to tell hits from misses:
- Front view (camera at origin, yaw -90): all 248,004 hit pixels equal `(0, 0.40, 0.80)` = `albedo * (0.85 * 0.8 + 0.12)`, both before and after the fix.
- Back view (camera at z = -10, yaw 90): before the fix, all 248,004 hit pixels were `(0, 0.40, 0.80)`, fully lit, which reproduces the bug. After the fix, all equal `(0, 0.06, 0.12)` = `albedo * ambient`.
- Suzanne lit frame (camera at z = 3, yaw -90): the framebuffer is byte-identical before and after the fix, so front-face shading is unchanged.

Only flat geometry seen from behind was tested. The flipped `tangentPlaneOffset` on curved back faces was not exercised.

**Curved back faces verified (2026-12-11).** Readback harness `build/phase9_curved.cpp` (built by `phase9_curved.cmd`), RTX 5080, 1280 × 720, camera at origin, yaw -90. Closest-hit aligns `Ng` with the interpolated normal before it picks `side`, so negating every vertex normal turns front-face hits into back-face hits on the same triangles. Every sign flip is exact in floating point, so the two renders must match bit for bit. Each case renders a front-face reference and a back-face version of one coarse UV-sphere patch:
- Convex: sphere r = 1.5 at z = -4 (12 × 24), outward normals vs inward normals. 194,332 hit pixels (2,694 ambient-only, 191,634 partly lit). 0 mismatched pixels, max error 0.
- Concave: far hemisphere (bowl) r = 2 at z = -4 (8 × 24), seen through its opening, inward normals vs outward normals. The rim shadows part of the inside. 301,880 hit pixels (122,794 ambient-only, 179,082 partly lit). 0 mismatched pixels, max error 0.

With the pre-fix shader (`62ca2e4`), the same harness reports 191,638 (convex) and 243,440 (concave) mismatched pixels, max error 1.27, so the test does detect the bug.

## 2026-12-11 — False self-shadow at Suzanne’s upper nose crease — status: verified

**Symptom.** A thin, nearly black line crosses the upper edge of the blue nose in Lit view. A faint crease belongs there: the mesh really blocks some light. The defect was the extra dark pixels on either side of that fold.

![Magnified nose from the front camera, before and after the fix, followed by a map of the 34 dark crease pixels](suzanne-nose-shadow.png)

Left and center show the original and fixed RTX 5080 readbacks at 4× magnification. On the right, yellow marks the 18 false shadows that cleared. Magenta marks the 16 genuine fold shadows that stayed dark. All three panels show the same crop.

**Reproduce one pixel.**

1. Use the pre-fix shader from commit `44d56b0d8e13`. Load `assets/suzanne.obj` and render one 640 × 512 Lit frame. Set the camera position to `(-2.494, 1.08, 7.44)`, yaw to −90°, pitch to 0°, and vertical FOV to 42°. Use the Phase 9 directional light `(0, 0.6, 0.8)`, strength 0.85 and ambient 0.12.
2. Call `downloadFramebuffer`. Inspect `pixels[265 * 640 + 316]`, OptiX pixel `(316, 265)`. In an image viewer whose origin is the top left, look at `(316, 246)`. For the recorded 8-bit RGB values, clamp each linear channel to [0, 1], multiply by 255 and truncate.
3. The original pixel reads `(0, 15, 30)`, exactly the ambient-only blue. The fixed pixel reads `(0, 123, 246)`. Use that same camera and pixel for every trace below.

**How we isolated the cause.** The camera ray hit OBJ face 162, on the triangle with vertex IDs 139, 177 and 165. Both the smooth normal and the flat triangle faced the light (`N·L = 0.9971`, `Ng·L = 0.7307`). That ruled out the cosine term as the reason direct light vanished. We replayed the ray on the CPU against the loader’s triangulation, holding the hit point, light direction and mesh fixed. Only the shadow-ray origin varied.

| Shadow-ray origin | First blocker toward the light |
|---|---|
| True camera hit, excluding only the originating triangle | None. Neighboring triangles were still eligible. |
| Hit plus the existing `0.001 * Ng` bias | None. |
| Production origin, including the blended tangent-plane offset | OBJ face 144, vertices 71, 139 and 198, about 0.000849 scene units from the shifted origin. |

**Root cause.** Picture two parallel rays leaving the nose toward the same light. The ray from the visible surface clears the neighboring face. The tangent-plane correction moves the starting point about 0.0070 scene units at the probe, putting the second ray behind that face. OptiX correctly reports a blocker along the shifted path. The shader then removes the direct light from the original surface point. The two OBJ quads at the bridge each fold by about 62.5° across their triangulation diagonal, which explains why nearby pixels can have genuine self-shadowing as well.

**Experiments and fix.** Disabling the correction wherever `Ng·L > 0` cleared the 18 false nose pixels but introduced dark marks near the eyes. Flipping the two quad diagonals moved the seam and left 35 dark pixels in the measured region. The final shader keeps the existing corrected ray. When that ray is blocked, the triangle faces the light, and the correction actually moved the origin beyond the ordinary bias, it checks visibility once more. It reconstructs the hit from the triangle vertices and barycentric weights, rounds each coordinate one representable float outward along the geometric normal where that component is nonzero, and traces toward the same light. A clear second ray restores direct lighting. [Closest-hit and shadow visibility code](../src/optix/programs.cu)

**Verification.** In the front-view crease region (OptiX x = 282–357, y = 263–270, inclusive), all 18 false shadows cleared and all 16 true shadows remained. Across the front and oblique views, CPU intersection checks confirmed a clear path at all 156 recovered pixels (99 front, 57 oblique). The eye regression did not recur. All 3,104 floor-shadow pixels in the floor scene retained their values, and the convex, concave and flat back-face checks passed. The front view issued 1,717 rechecks for 107,481 initial shadow rays (1.6%).
