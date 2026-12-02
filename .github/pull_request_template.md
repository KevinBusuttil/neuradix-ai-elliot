## Change and reason

Describe the concrete problem, resulting behaviour and affected component.

## Policy impact

Read [Elliot project policy](https://github.com/KevinBusuttil/neuradix-ai-elliot/blob/main/docs/project-policy.md). Identify the applicable
ELP rules and any deliberate policy change. For each item, provide evidence or
mark it not applicable with a short reason.

- [ ] General language/reasoning/programming remains an objective; specialist
      work does not silently replace it (ELP-001, ELP-006).
- [ ] The shared core and optional integrations retain their boundaries; Elliot
      and the Robotics Platform remain independently usable (ELP-002, ELP-003).
- [ ] Resource effects are described against the 8–16 GB initial target:
      whole-process/load/cache/accelerator memory and latency as relevant.
      New SSD or recurrent work includes its I/O/time effects (ELP-004, ELP-005).
- [ ] Capability claims match the evidence, including regressions and remaining
      limitations. Experimental results are identified as such (ELP-006).
- [ ] Model/checkpoint changes preserve or version the mathematical contract and
      include applicable Python/Rust checks; Python-only experiments are labelled
      experimental (ELP-007).
- [ ] Robotics changes document observation/proposal contracts, deadlines,
      platform control boundaries and the validation stage (ELP-008).
- [ ] Documentation and roadmap follow the policy. Any policy revision states
      its reason, version and owner direction (ELP-009, ELP-010).

## Validation

List the checks actually run and material limitations. Documentation-only changes
may use document/link/diff checks; model benchmarks are not required for them.
