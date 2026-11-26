# Xinference Rust control plane

Development snapshot based on Xinference v4.2.0. The Cargo workspace contains the Rust control plane and the Python adapter for model runtimes.

- M1 covers authentication, the model catalog, and static frontend hosting.
- M2 covers dual-channel IPC, Windows process containment, and Python environment isolation.
- M3 covers multiplexed inference, the core multimodal routes, and download and maintenance workflows.

This branch is a development snapshot. Browser acceptance, GPU acceptance, and outstanding review items remain open. Machine-specific acceptance harnesses and raw operational records are kept in the local workspace.

The source tree and unit-test fixtures use the upstream model catalog at `xinference/model`.
