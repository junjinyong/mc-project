# SNU Multicore Computing final project

This project runs online Phi-tiny-MoE-instruct inference. The course scores priority-weighted request latency, including queue wait. The launcher defaults to four RTX 3090s on one node, with one model replica per GPU.

- [Project rules and current handoff](AGENTS.md)
- [GPU-local batching, scaling and grading latency](docs/gpu-batching.md)
- [Four-GPU worker baseline](docs/request-workers.md)
- [Course specification](docs/2026MC-Fall-Project.pdf)
