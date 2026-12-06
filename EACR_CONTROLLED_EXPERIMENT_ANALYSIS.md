# EACR controlled FEVER development experiment

This is a **development** experiment on 161 examples derived from 25 authentic FEVER `SUPPORTS` claims. The original support labels and gold sentences are published human annotations. Wrong citations and content corruptions are project-generated, machine-checked examples; they are not human-labeled natural hallucinations. The untouched ASQA final cohort was not run.

The run `controlled-fever-dev-25-v3-run` completed **161/161** examples under frozen dataset, configuration and source hashes in its manifest. Every method saw the same claim and two-document evidence pool. The baseline and established citation methods are unchanged; `EACR_SINGLE_SOURCE_EXPERIMENTAL` is a separately named, development-only edit rule.

| Method | Faithfulness ↑ | UCR ↓ | Citation F1 ↑ |
|---|---:|---:|---:|
| UNCHANGED | 52.17% | 47.83% | 34.29% |
| SCCR | 52.17% | 47.83% | 68.57% |
| CECR | 52.17% | 47.83% | 68.57% |
| MEGCR | 52.17% | 47.83% | 68.57% |
| EACR_CITATION | 52.17% | 47.83% | 68.57% |
| EACR_CRITIC_REMOVE | 52.17% | 47.83% | 68.57% |
| EACR_CRITIC_REPAIR | 52.17% | 47.83% | 68.57% |
| EACR_FULL | 52.17% | 47.83% | 68.57% |
| EACR_SINGLE_SOURCE_EXPERIMENTAL | 63.35% | 36.65% | 77.57% |

These are pooled automated MiniLM judgments, not human-rated answer quality. The single-source arm accepted 20 bounded corrections, each exactly restoring the FEVER-supported original claim, with zero removals and zero changes to 125 uncorrupted correct-claim conditions. It abstained on 141 examples. No claim was deleted, so the experiment does **not** establish safe removal. Its measured faithfulness rose 11.18 percentage points over UNCHANGED, but the same source evidence and an imperfect independent MiniLM evaluator were used for measurement; the exact-restoration diagnostic provides a separate controlled-ground-truth check. The conservative EACR edit arms made zero corrections because the two-source corroboration gate found no qualifying pair in the fixed two-document pool. Their citation-only gain does not reduce unsupported content.

The development-fitted FEVER repair-NLI calibration used 5,988 dev and 5,816 page-disjoint test examples: raw accuracy 88.31% dev, 87.14% test. Its 86-knot support map improved dev Brier score from 0.07156 to 0.05975 and 10-bin ECE from 0.06308 to 0.01042. The controlled run did not use this map; it is not calibrated safe-removal probability. Independent MiniLM validation on the same authentic FEVER gold-sentence protocol yielded 83.13% dev and 82.36% test accuracy. See the included JSON reports for all confusion cells and provenance.

RAGTruth **train-only development** validation used 40 source-disjoint cases (10 each clean, unsupported, contradicted and `implicit_true`). Case detection precision was 76.32%, recall 96.67%, F1 85.29%. Word/character overlap are project proxies, not official span-level detector scores. `implicit_true` is not a false-fact or safe-removal label. These results are not a final RAGTruth test evaluation.

The versioned focused-span independent-evaluator replay used the ten stored EACR development answers without generating new ASQA answers. It finds direct support for the Minnehaha location and Túpac capture/execution claims. It also falsely treats evidence that Carter wins as support for a claim that the film ends with Permian's championship victory. This contextual error and the FEVER accuracy below 100% limit the validity of automated natural-answer metrics. Historical evaluator results remain untouched; the replay is a separate protocol.

OneDrive produced a transient atomic-checkpoint replacement error after 132 examples. The same run resumed under its hash-verified manifest and completed 161/161; no identity checks were bypassed. Synthetic regression suite: **132 passed, 0 failed**. The GPU CSV has 347 samples for the selected RTX 4050 UUID; sampled peak was 2,946 MiB, 99% utilization and 58 °C. Two physically implausible power readings above the 140 W manufacturer rating are telemetry artifacts; maximum remaining sampled power was 74.84 W. Sampling may miss short peaks. The inference configuration was not tuned in this run.

Remaining research limits: no controlled removal, limited correction coverage, machine-generated corruption distribution, possible evidence-specific evaluator bias, contextual movie-plot false positive, no authentic human safe-edit labels, and no untouched final evaluation. Development findings do not establish EACR effectiveness on natural ASQA or RAGTruth.
