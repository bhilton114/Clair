# Project Clair

**Clair (Cognitive Learning and Interactive Reasoner)** is a local-first AI research system developed by Blake Hilton. Its purpose is to let an assistant build on experience over time while keeping track of what it knows, where that knowledge came from, and when it should stop relying on it. This repository is the public technical record of the project. The active runtime is private.

Clair’s central design decision is to give one component, the **Epistemic Workspace**, authority over which claims the system accepts, which experiences become durable memory, and which answers it gives. Reasoning modules, documents, tools, and optional language models can all contribute to a decision. Each contribution still needs evidence appropriate to the question.

## System overview

Clair spans a user interface, a local server, a reasoning core, and persistent storage. A browser client can reach the server over a private local network. The server associates a request with its user and conversation, then passes it to the core. The core brings together the question, available evidence, and relevant prior experience. Governing state can stay on the host across client sessions and server restarts.

| Responsibility | Role in the system |
| --- | --- |
| Interpretation and routing | Identify what the user is asking, what information the task requires, and which capabilities are relevant. |
| Planning and simulation | Consider possible next steps, such as consulting a document, applying a procedure, or gathering another observation. |
| Reasoning and resource use | Develop candidate answers from the available material. An optional language model can contribute an interpretation or wording. |
| Verification and uncertainty | Examine the evidence supporting a candidate and surface gaps or contradictions for the Epistemic Workspace. |
| Answer acceptance | Decide whether the evidence supports an answer in this context. Clair can withhold a conclusion when the support is insufficient. |
| Memory and reflection | Keep working context for the immediate task and propose eligible experience for longer-term use. Durable records carry information about their origin and scope. |

Answering and remembering are separate decisions. An observation may justify an answer in the current conversation. Keeping that observation for later use requires a memory decision of its own. When Clair recalls it, the system still has to determine whether it applies to the new question. [Architecture](docs/architecture.md) · [Processing pipeline](docs/pipeline.md) · [Memory](docs/memory-system.md)

## How Clair learns

**Procedural learning** concerns what to do with new inputs. In a bounded teaching trial, a user supplied a procedure that Clair could retain and later apply to an unfamiliar problem in the same family. The learned procedure persisted through process termination and restart. The change was in Clair’s retained experience, with model weights held fixed. [Procedural-learning report](research/papers/2026-12-01/README.md)

**Conceptual learning** concerns what rule accounts for observations. In a simulated switch world, several candidate rules can explain the first few outcomes. Testing another switch setting can expose the difference. The trials evaluated whether Clair could revise a rule after a counterexample, predict outcomes it had never seen, and withhold a rule when the observations still left the answer uncertain. [Learning trials](research/2026-12-04-learning-trials.md)

**Transfer** asks when experience is worth reusing. A rule learned in one world can suggest what to test first in another. A changed relationship can make the same experience misleading. Clair’s transfer trials therefore measured both prediction accuracy and the number of observations required to reach a conclusion. [Transfer results](research/2026-12-04-learning-trials.md#did-prior-experience-reduce-the-work)

## Persistence and recovery

Continuity matters at two levels. At the system level, the project checks that a recovered runtime opens the expected state and that its records retain their integrity. At the behavioral level, a fresh process must answer a new question from what the earlier process learned. The December engineering checkpoint includes source-preservation, database-integrity, authenticated execution, and restart checks. The separate rule trial below measures what Clair could actually predict after restart. [Engineering checkpoint](research/papers/2026-12-01/README.md)

## Metrics

These figures come from developer-run trials through December 4, 2026. Each row describes a separate task with its own test conditions.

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
