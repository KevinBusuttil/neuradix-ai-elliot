# Elliot project policy

**Status:** Active project direction  
**Version:** 1.0  
**Adopted:** 2 December 2026  
**Scope:** Future Elliot implementation, training, evaluation, documentation and integrations.

This is the canonical policy for Elliot's product direction, resource goals and
integration boundaries. Read it before implementation. Roadmaps, application
interfaces and local agent instructions must remain consistent with it. These
are research requirements; they are not claims of achieved capability.

## ELP-001 — General-purpose model and original research

Develop Elliot's own trainable model architecture and weights for broad language,
reasoning, knowledge, context use and software programming. General users are a
primary audience. Specialized applications, including sea and air drones, are
additional uses of the same research foundation.

Existing models may be baselines, research references or explicitly identified
experimental components. Installing or wrapping an existing model does not
complete Elliot's original-architecture objective. A specialist application
must not silently replace the general-purpose objective.

## ELP-002 — Shared core and optional application integrations

Keep a common model architecture and inference runtime independent of application
interfaces. The intended application structure is:

| Component | Responsibility |
| --- | --- |
| Elliot Core | Shared model, trained weights, inference and bounded working state |
| General assistant | Conversation, explanation, writing and document assistance |
| Coding integration | Repository context, editing, compilers, tests and development tools |
| Robotics add-on | Platform integration, development assistance and onboard mission proposals |

These are architectural roles, not a declaration that these products exist.
Reuse a common trained base where evaluation supports it. Different checkpoints,
precisions or specialist adaptations are permitted when their capability and
resource differences are documented. Do not promise identical capability merely
because two deployments share an architecture.

Integration plugins provide data and tools; learned adaptations require training
and evaluation. Loading a plugin does not establish competence. Keep per-user
and per-mission working state separate.

## ELP-003 — Independent Elliot and independent Robotics Platform

Elliot Core must work without the Neuradix Robotics Platform. The Robotics Platform
must remain useful without Elliot or an AI/cloud provider. An optional add-on
connects their versioned interfaces; dependencies required by that integration
belong to the integration, not the general-purpose core.

Support two distinct robotics uses: development assistance on a workstation and
onboard mission reasoning on suitable hardware. Do not equate the platform's
smallest supported microcontrollers with hardware capable of running Elliot.
Record model/checkpoint, schema and runtime compatibility for the add-on.

## ELP-004 — Low-RAM local deployment with minimal extra delay

The initial inference target is an ordinary computer with **8–16 GB system RAM**.
Local SSD storage is allowed. Minimize memory while preserving capability and
allowing only minimal extra delay; do not silently exchange the memory goal for
long reasoning loops, frequent weight swaps or a hosted model doing the work.

Leave resources for the operating system and application. A drone's budget also
includes perception, localization, maps, planning and sensor buffers. No specific
model-size, RAM-saving ratio or absolute response time is established by this
policy. Define and measure deployment-specific limits before claiming a fit.

Training resources are a separate problem. Experiments may use other hardware
when clearly labelled; their results do not prove the target deployment works.
Record any GPU or other accelerator dependency and its memory.

## ELP-005 — Complete resource accounting

Preserve an explicit bounded-state inference contract. Measure resident weights,
state, temporary buffers, runtime overhead, loading peaks, attributable mapped
pages/caches and accelerator memory. Include SSD indexes, retrieval buffers,
bytes read and cold-cache behaviour. Tensor payload is not total process RAM.

Report prompt/first-output/full-response latency and appropriate tail latency.
Onboard decisions additionally need explicit deadlines, stale-output handling
and missed-deadline measurements. Bounded recurrent state does not establish
bounded training memory or complete system resource bounds.

## ELP-006 — Broad capability and honest evidence

The ambition is to preserve the broad capability associated with high-end GPT,
Claude and DeepSeek reference models at much lower memory. Frontier parity,
scientific novelty and performance advantages remain unproved.

Evaluate general language, reasoning, coding, knowledge and context use
separately. Pin model versions, data, tools and compute/time budgets for
comparisons. Report regressions and uncertainty. Specialist success must not
stand in for broad capability, and a smaller variant must earn its own claims.

Small prototypes and matched small baselines are legitimate research stages.
They are not required to demonstrate frontier parity before useful work can
continue. Their claims must remain limited to the evidence produced.

## ELP-007 — One adopted mathematical contract, Python and Rust

Python is the training/experimental reference and Rust is the portable inference
implementation. Adopted model versions must share explicit equations, checkpoint
semantics and numerical parity evidence using the same weights.

Exploratory candidates may begin in Python and be labelled experimental. Update
the versioned model contract and Rust implementation before presenting a changed
candidate as a supported cross-language model. Preserve reproducible baselines.

The policy does not freeze a neuron equation, matrix factorization, rank, window,
halting rule or specialist-adapter method. Test architectural choices against
quality, total memory and latency; introducing familiar adapters alone is not
evidence of an original scientific contribution.

## ELP-008 — Robotics proposals and real-time control

The proposed robotics interface supplies bounded, time-stamped observations and
accepts structured mission proposals with validity limits. Coordinate frames,
units, uncertainty, resource budgets and failure states must be explicit.

Navigation feasibility, command validation, authority and real-time control
remain platform responsibilities. Critical control must continue when Elliot
stalls, produces invalid output or cannot read SSD data. Offline onboard operation
must be evaluated independently of cloud connectivity.

Begin integration with recorded or simulated observations and proposals without
actuation authority. Advance through closed-loop simulation, hardware-in-the-loop
and controlled physical validation as appropriate. A successful text-model test
or one-dimensional fixture is not evidence of full vehicle autonomy.

## ELP-009 — Implementation and review obligations

Every implementation task must identify the affected core/application boundary
and provide proportionate evidence for capability, memory, latency and numerical
compatibility. Use the repository pull-request checklist; mark irrelevant items
with a short reason. Documentation-only changes do not require model benchmarks.

Keep controlled core evaluation as the next foundation. Coding and robotics
interfaces may progress in bounded increments without bypassing the evidence
needed for their claimed capability. No architecture sketch completes a milestone.

Read [AGENTS.md](../AGENTS.md) for development rules. Claude Code instructions
refer to the same policy. This document governs project intent; the versioned
model-format document governs an implemented checkpoint's mathematical semantics.

## ELP-010 — Deliberate policy changes

Explicit current instructions from the project owner take precedence. Changes
to this policy must be identified, versioned and recorded with their reason and
consequences. Do not silently relax the general-purpose, resource or independence
requirements through a roadmap, plugin or specialist implementation.

Routine work consistent with this policy needs no additional policy approval.
Architectural hypotheses may change through measured experiments without
changing the product direction.

## Revision history

| Version | Date | Decision |
| --- | --- | --- |
| 1.0 | 2026-12-02 | Adopt general-purpose low-RAM core, programming use, optional robotics integration, independent platform boundaries and evidence-based development. |
