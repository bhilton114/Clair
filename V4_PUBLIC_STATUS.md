# Clair V4 Public Status

**V4 deployment and procedural-learning record · October–November 2026.** Later milestones are documented in the [V5 supplement](research/papers/2026-12-01/README.md) and [December learning trials](research/2026-12-04-learning-trials.md).

This page summarizes what can be stated publicly about Clair V4 without exposing private implementation details.

## Verified Milestones

- V4 release package assembled and cleaned
- fresh Base installation validated on a second physical Windows 11 machine
- runtime identity verification passed after transfer
- new local authentication bootstrap passed
- normal conversation path passed
- document upload and governed DOCX reasoning passed on the second machine
- multiple document formats validated during development
- local language-model assistance demonstrated through Clair's bounded tool layer
- model output preserved as non-authoritative candidate material

## Work open at the October checkpoint

- completing a narrow local-inference network boundary
- integrating local model access into the shared runtime without weakening existing resource controls
- Full-profile installation validation
- broader robustness testing
- repeatable clean-start demonstrations
- capability benchmarking and independent evaluation

## Important Limits

The following are not claimed yet:

- universal OS portability
- production certification
- automatic local-model routing in the live runtime
- Full-profile cross-machine validation
- complete elimination of hallucination

At the October checkpoint, Clair V4 was a working local-first cognitive AI research prototype with cross-machine deployment evidence and governed tool/model integration under active validation.

## October 9, 2026: Local-Network and Experience Checkpoints

- A tester interface was exercised from an Android mobile browser over a private local Wi-Fi network to the Windows-hosted Clair server.
- The recorded tester session completed, with an HTTP 200 health response, verified runtime identity, and no visible UI error.
- A targeted Experience Engine authority-boundary regression reported 20/20 passing checks against rejected, disputed, blocked, conflicting and otherwise excluded evidence paths, with expected fallbacks preserved.

These checkpoints do not establish broad APK compatibility, internet-facing deployment readiness, complete experience learning, or overall system correctness. The APK workflow and expanded validation remain experimental.

## Project Clair — Engineering Milestone: November 29, 2026

Project Clair has successfully demonstrated bounded, persistent end-to-end procedural learning without model-weight retraining.

During controlled live testing, Clair demonstrated the ability to:

- Recognize previously unknown knowledge.
- Acquire and retain a user-supplied procedure.
- Apply acquired knowledge to unfamiliar problems.
- Retrieve knowledge across independent conversations.
- Preserve knowledge through complete process termination and reconstruction.
- Reject unsupported requests involving unknown procedures.

A memory retrieval interference defect was reproduced and addressed in an isolated engineering candidate.

**Verification results:**
- 673 Python source files integrity-verified.
- 35/35 factual authority regression tests passed.
- 3/3 post-restart qualification controls passed.
- Engineering checkpoint and backup integrity verified.

These results establish bounded persistent procedural learning within a defined problem family. Broader learning capabilities, independent replication, extended scalability testing and production qualification remain ongoing research objectives.
