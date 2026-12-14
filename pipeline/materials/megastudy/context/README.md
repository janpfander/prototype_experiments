# Context texts

How they enter the prompts is set in `prompts/spec.yaml`. Every text is given word for word to
forecasters and personas alike (information parity); only the heading around it differs.

| File | Used at | Content |
|---|---|---|
| `transition.md` | every prompt, both approaches | The two transition texts all participants saw before the stimulus, verbatim from `survey.qsf`. Personas read them as earlier survey pages; forecasters as "Before the text, all participants were told". |
| `purpose.md` | effect information `general` and `outcome_specific` | Purpose and intended direction of the interventions. |
| `findings/_default.md` | effect information `general` | Prior findings: one generic text on typical effect sizes of brief text interventions (see `findings/README.md`). |
| `state_versions.md` | forecast prompts, the extreme-weather intervention | Frame around the four participant-facing versions of the state-adaptive text: which states got which version, the two introductions, the four texts. Personas read only the version for their own state. |
| `findings/_outcome_specific.md` | effect information `outcome_specific` | The same text plus one sentence on how effects differ between kinds of outcomes. |
