# GPUPlatform

A portfolio of GPU runtimes, eventually shareable through one GPU serving platform:

- **`backends/neuralrender/`** — custom OptiX/CUDA renderer evolving into a multi-camera physical-AI simulation and TensorRT perception runtime
- **`backends/flashserve/`** — C++/CUDA LLM inference runtime (paged KV cache, continuous batching, CUDA Graphs)
- **`platform/`** — API gateway, control plane, and GPU scheduler that eventually front both backends

The framing question this system exists to answer:

> How should a GPU runtime schedule heterogeneous AI workloads with different latency, memory, and compute characteristics?

The original renderer Phases 1–20 and platform vision live in [`PLATFORM.md`](./PLATFORM.md). Post-renderer multi-camera simulation, TensorRT perception, batching and scheduling: [`docs/PHYSICAL_AI_ROADMAP.md`](./docs/PHYSICAL_AI_ROADMAP.md).

[The v1 release plan](./docs/PHYSICAL_AI_ROADMAP.md#finishing-v1-and-adding-research-modules) defines a standalone two-camera demo and optional extensions for training a U-Net, neural upscaling, novel views and Omniverse integration.

## Status

**Currently building:** the renderer foundation in `backends/neuralrender/` (Phases 1–20). C++/CUDA/OptiX, window, and camera source files already exist; verify build and milestone status before assuming completion.

**Future product demo:** a robot moving through a warehouse, multiple time-stamped sensor feeds, pretrained OptiX denoising, batched TensorRT perception and a real-time GPU deadline/quality scheduler. This is planned, not implemented. FlashServe and the shared multi-backend platform remain separate.

## Target hardware

NVIDIA RTX 5080 (Blackwell, `sm_120`).

## Repository layout

```
GPUPlatform/
├── PLATFORM.md              # full project plan (source of truth)
├── README.md                # this file
├── .gitignore
├── docs/
│   └── PHYSICAL_AI_ROADMAP.md # post-renderer phases 21–33
├── backends/
│   ├── neuralrender/        # Project B — graphics backend  ← current focus
│   │   └── README.md        # renderer overview and roadmap links
│   └── flashserve/          # Project A — LLM backend       (later)
│       └── README.md
├── platform/                # Project C — integration layer  (later)
│   ├── gateway/             # API gateway
│   ├── control/             # control plane
│   └── scheduler/           # GPU scheduler
├── common/                  # shared C++/CUDA utilities across backends
└── scripts/                 # dev/build/bench scripts
```

Each subproject has its own `README.md`; this one is the umbrella.

## Environment

Detected on this machine (2026-09-28):

| Tool     | Version                        | Status      |
|----------|--------------------------------|-------------|
| CUDA     | 13.3.73                        | OK          |
| CMake    | 4.4.3                          | OK          |
| Driver   | 610.88 (CUDA UMD 13.3)         | OK          |
| GPU      | RTX 5080, 16 GB, `sm_120`      | OK          |
| MSVC     | —                              | **missing** |
| OptiX    | —                              | **missing** |

The environment table above is a historical 2026-09-28 snapshot; verify toolchain availability in the current development shell.

## Working agreement

- The author drives the code. Claude's role is references, scaffolding, review, and cleanup — not full implementations. See `.claude/` project notes for the details.
- No AI attribution on commits or PRs.
