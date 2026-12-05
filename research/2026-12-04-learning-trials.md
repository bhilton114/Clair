# Learning, retention and transfer in Project Clair

December 4, 2026 · Developer-run trials · Private research prototype

The [December 1 engineering report](papers/2026-12-01/README.md) documented a procedure surviving a cold restart without model-weight retraining. The subsequent trials asked whether Clair could use a retained rule to predict an unseen outcome, withhold a rule when evidence was insufficient, and use prior encounters to choose what to test next.

## Metrics

| Trial | Developer-reported result | What was measured |
| --- | --- | --- |
| Rule revision | 60 two-switch rules replaced, 128 held-out predictions correct, 4 three-switch worlds withheld | Revising an initial rule when a second switch affected the outcome |
| Cold restart | 64 authenticated rule records reopened, 128/128 new predictions correct, 4 unsupported worlds absent | Reusing a rule in a fresh process |
| Active transfer | 256 held-out predictions correct, 64/64 changed laws rejected | Testing whether a previously learned rule still applied |
| Retained calculations (GCA-08I-B) | 6/6 calculations correct, 6/6 unsupported requests withheld | Calculating from retained evidence without re-uploading the document or adding records |

### Did prior experience reduce the work?

A probe is one test of a simulated world. Both arms made 6,144 correct held-out predictions across 1,536 paired encounters in the encounter-history trial. The difference was how many probes they needed to reach an answer.

| Encounter condition | Learner using history, mean probes | Fresh learner, mean probes |
| --- | ---: | ---: |
| Recurring conditions before the shift | 5.576 | 6.859 |
| First eight encounters after the shift | 6.406 | 6.812 |
| Remaining encounters after the shift | 5.403 | 6.769 |
| Uniform control | 7.083 | 6.827 |

History saved probes when conditions recurred and cost probes in the uniform control. These results describe the tested synthetic worlds. Independent replication and transfer to real-world tasks remain open.

## Live candidate status

The December 4 retained-calculation checkpoint passed 73 local checks. The subsequent full authenticated HTTP trial (GCA-08I-F2) stopped during import because its Python environment lacked `httpx`. Its learner and untaught-control outcomes are pending. The earlier cold-restart figures above come from a separate completed rule trial.
