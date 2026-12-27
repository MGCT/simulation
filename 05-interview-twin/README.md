# 05 · Interview-based digital twin: not built

**Status: not built, by design.** This project would interview about five
consenting people with an AI interviewer, have each take a ~100-item survey
battery twice about two weeks apart, and score transcript-conditioned LLM
"twins" against each person's own test-retest consistency (the normalised
accuracy of Park et al. 2024). None of that can be done offline or in a
single session: it needs real participants with written consent, encrypted
storage for interview transcripts, roughly three weeks of elapsed time for
the retest gap, and paid model calls for both the interviewer and the
twins. What exists is scaffolding only: `analysis.py` implements retest
consistency, raw and normalised accuracy (pure functions, no data);
`battery.py` and `interviewer.py` are stubs; `protocol.md` is a draft
10-block interview guide; `consent-template.md` is a starting point for
consent. No participant data is, or should ever be, committed. To build it:
finish the interviewer (Phase 0), populate the item bank by reusing Project
4's GSS items plus the BFI-44 (Phase 1), recruit and run two sittings
(Phase 2), then run three agent arms per person (Phase 3). The design and
its privacy requirements are in [SPEC.md](SPEC.md).
