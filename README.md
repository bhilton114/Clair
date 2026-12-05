# Project Clair

Project Clair is a local-first AI research project by **Blake Hilton**. It asks a practical question: can a system learn a rule from experience, use it after a restart, and recognize when the evidence no longer supports it? Clair’s Epistemic Workspace decides what to admit to memory and which answers the evidence supports. Language models and tools can contribute proposals.

**Research status · December 4, 2026.** In developer-run trials, Clair retained a taught procedure across a restart without retraining model weights. In separate simulated-world trials, Clair revised learned rules after counterexamples and used retained rules to predict unseen outcomes. This repository documents the findings. The active runtime is private.

## Metrics

| Question tested | Observed result |
| --- | --- |
| Could Clair use a learned rule after a cold restart? | Reopened 64 authenticated rule records and made 128/128 correct held-out predictions. |
| Could Clair recognize that a previously learned rule had changed? | Rejected the old rule in 64/64 changed-law cases. |
| Could Clair calculate from retained evidence? | Answered 6/6 supported questions correctly and withheld answers on 6/6 unsupported requests, without a document re-upload. |

### When did prior experience help?

Across 1,536 paired encounters, the learner using history and the fresh learner each made 6,144 correct held-out predictions. The difference was how many probes (tests of a simulated world) each needed.

| Condition | With history, mean probes | Fresh learner, mean probes |
| --- | ---: | ---: |
| Recurring conditions before a change | 5.576 | 6.859 |
| Uniform control | 7.083 | 6.827 |

History reduced the work when conditions recurred. In the uniform control, the fresh learner needed fewer probes. The full report includes the encounters immediately after conditions changed. [Read the December 4 trial report](research/2026-12-04-learning-trials.md).

## Validation still open

The retained-calculation checkpoint passed 73 local checks. A subsequent trial was designed to compare a taught learner with an untaught control through authenticated HTTP after a restart. That trial stopped before server startup because its Python environment lacked `httpx`. Its outcome is pending. Independent replication and transfer beyond the tested task families also remain open.

## Development history

| Stage | Public record |
| --- | --- |
| Early Clair and V3 | Initial reasoning loops, document handling, fallback behavior and memory verification. The early public smoke suite recorded 416 passes and one skip. [V3 snapshot](https://github.com/bhilton114/Clair_v.3) |
| V3.9 | Authority over memory, verification and uncertainty. [V3.9 research documentation](https://github.com/bhilton114/Project-Clair-v3.9) |
| V4 | Private runtime packaging, second-machine deployment and local-network testing. An October regression recorded 20/20 experience-boundary checks passing. [V4 deployment history](V4_PUBLIC_STATUS.md) |
| V5 engineering checkpoint · December 1 | Bounded procedural learning, authenticated execution and cold-restart retention without model-weight retraining. [V5 research supplement](research/papers/2026-12-01/README.md) |
| Learning trials · December 4 | Rule revision, transfer, retained calculations and the measured cost of using encounter history. [Learning trial results](research/2026-12-04-learning-trials.md) |

## Research and documentation

- [Architecture](docs/architecture.md) explains how Clair handles proposals, evidence, memory and final answers.
- [Research and papers](research/README.md) lists working manuscripts, dated supplements and publication status.
- [Development stages](docs/PROJECT_STAGES.md) connects the historical repositories. The [roadmap](ROADMAP.md) records engineering and evaluation priorities.
- [Documentation map](docs/SITE_MAP.md) indexes the public materials. [Security and disclosure](SECURITY.md) covers responsible reporting.
