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
