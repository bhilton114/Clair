# Clair Roadmap

## Evaluation priorities · December 4, 2026

| Research question | Evidence needed next |
| --- | --- |
| Can the live server reuse an approved observation after a restart? | Complete the authenticated HTTP learner and untaught-control trial. Record baseline abstentions, answers after teaching, answers after restart, and unsupported requests withheld. The December 4 attempt stopped before server startup. |
| When does prior experience help? | Repeat held-out comparisons across recurring and changed conditions. Report accuracy and probes per encounter for both the history and fresh learners. |
| Does procedural learning transfer beyond the tested families? | Compare a taught learner with an untaught control on unfamiliar tasks, including cases with insufficient evidence. |
| Can another evaluator reproduce the results? | Compare independent results against the developer-reported procedure, controls, and metrics. |

The [December 4 trial report](research/2026-12-04-learning-trials.md) records the measured baseline. The [December 1 supplement](research/papers/2026-12-01/README.md) covers the earlier procedural-learning and runtime-continuity checkpoint. The checklist below records the scope and priorities of the earlier V4 deployment effort.


## October 2026 V4 planning record

### Verified

- cleaned V4 package assembled
- Base installation validated on a second physical Windows machine
- runtime startup and authentication validated after transfer
- document reasoning validated after transfer
- multiple document formats validated during development
- bounded local language-model assistance demonstrated
- public documentation updated for the V4 milestone

### Priorities recorded at the V4 checkpoint

1. complete controlled local model integration
2. preserve existing resource and security boundaries
3. validate the Full installation profile
4. expand robustness and malformed-input testing
5. freeze a repeatable clean-start demonstration
6. build a capability matrix
7. resume benchmarking without answer hardcoding
8. prepare for independent technical evaluation

## Deployment Validation

- [x] clean V4 package
- [x] second-machine transfer
- [x] fresh Base install
- [x] server startup
- [x] runtime identity check
- [x] local authentication
- [x] document reasoning after transfer
- [ ] fresh Full-profile install
- [ ] additional environment validation

## Documents

- [x] TXT
- [x] DOCX
- [x] PDF
- [x] CSV
- [x] XLSX
- [x] negative no-source behavior
- [x] conversation isolation
- [ ] broader malformed/unsupported-file robustness testing

## Local Model Assistance

- [x] bounded local-model proof
- [x] non-authoritative output handling demonstrated
- [ ] controlled live-runtime integration
- [ ] broader failure-path testing
- [ ] additional provider evaluation

## Evaluation

- [ ] capability matrix freeze
- [ ] repeatable benchmark harness
- [ ] GAIA re-evaluation without answer hardcoding
- [ ] independent architecture review
- [ ] external evaluator package
- [ ] regression tracking across future capability additions

## Long-Term Research Areas

- transactional continuity for long-lived agents
- governed memory
- recursive inquiry under bounded authority
- simulation and experience learning
- environmental evidence resolution
- post-answer reflection
- anti-drift and long-term stability
- provider-independent cognition
- situated local-first intelligence

## Long-Term Vision

Clair aims to explore AI systems that are local-first, structured, verifiable, memory-governed, provider-independent, and capable of using learned models as resources without being defined by them.

## October 9, 2026 Progress

- [x] Demonstrate local Wi-Fi access from an Android mobile browser to a Windows-hosted Clair tester interface
- [x] Record successful tester health and runtime identity checks
- [x] Pass a targeted 20/20 Experience Engine authority-boundary regression
- [ ] Validate broader Android APK/device behavior and failure cases
- [ ] Complete broader Experience Engine persistence, replay, and robustness verification
- [ ] Expand end-to-end benchmarks and external evaluation
