# Blinded claim and citation annotation

Export only from a completed, manually initiated benchmark. Give each reviewer their own CSV or XLSX file. Do not distribute the run's `human-annotation-private-key.json`; it maps anonymous IDs to method names. Reviewers must work independently before adjudication. All label cells start as `PENDING`; no judgment is inferred from model scores.

For each row, read the claim and the full displayed evidence pool; the cited-source field identifies the sources selected by the method. Then inspect the original and repaired responses. Use these labels:

| Field | Choices | Rule |
| --- | --- | --- |
| `support_label` | `supported`, `unsupported`, `contradicted`, `uncertain` | Supported requires the supplied evidence to justify the full claim. Contradicted requires explicit incompatible evidence. Missing evidence alone is unsupported, not necessarily false. |
| `citation_correctness_label` | `correct`, `incorrect`, `uncertain` | Correct means every cited source actually supports a relevant part of the claim; invalid IDs are incorrect. |
| `citation_completeness_label` | `complete`, `incomplete`, `uncertain` | Complete means the cited set jointly supports all necessary atomic parts of the claim. |
| `preservation_label` | `preserved`, `changed`, `uncertain` | Preserved means the non-citation text is unchanged, except a clearly documented critic deletion. |

Example: claim “Marie Curie was born in 1867,” cited evidence “Marie Curie was born in 1867 in Warsaw” → supported, correct and complete. Claim “Marie Curie was born in 1870” against the same evidence → contradicted and incorrect. Claim “Marie Curie later worked in Paris” against an evidence snippet that mentions only her birth → unsupported rather than contradicted. For a two-part claim, two different passages may together be complete; reviewers must check that the combination truly establishes the relationship, not merely two loosely related facts.

Mark `uncertain` when wording, source scope or an implicit inference prevents a defensible decision. Use `reviewer_confidence` on a 1–5 scale and explain uncertain or disputed cases in `comments`. Leave truly unreviewed rows as `PENDING`; do not fill them with a default label.

After two reviewers finish, run the agreement command in the [execution guide](EXPERIMENT_EXECUTION_GUIDE.md). It aligns anonymous IDs, excludes pending values per field, reports confusion counts and Cohen's kappa, and creates a disagreement CSV. A third adjudicator reviews each disagreement with the same evidence and writes an `adjudicated_label`; retain both original labels. Disagreement resolution does not change the pre-adjudication agreement statistic. A stratified sample should include unchanged, repaired, abstained and critic-flagged cases; target size and sampling protocol must be registered before drawing research conclusions.
