# Failure-mode categories

The demo groups validation errors into six diagnostic categories. The labels are rule-based summaries for analysis and are not an additional human annotation layer.

| Code | Category | Description |
|---|---|---|
| E1 | Context-window truncation | The model input omits relevant text, including cited material referenced in a footnote. |
| E2 | DISTINGUISH / DEPART confusion | The model confuses limiting a prior report with rejecting its reasoning. |
| E3 | Cross-domain label shift | A cited report is treated differently across agreement areas or legal contexts. |
| E4 | Scope of rejection | A negative statement concerns a party's argument or evidence rather than the cited precedent. |
| E5 | Footnote or list citation | A bibliographic mention is mistaken for substantive legal reasoning. |
| E6 | RECITE / ADOPT / NEUTRAL boundary | A short assertion makes it difficult to distinguish substantive adoption, description, and neutral mention. |

The library links each model error to its sample, Gold label, prediction, text evidence, and category rationale. It is intended for qualitative diagnosis alongside the quantitative evaluation.
