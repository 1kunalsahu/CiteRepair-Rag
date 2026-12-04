# Experimental protocol

Automatic research execution is limited to a persistent budget of at most ten distinct ASQA smoke IDs. Pilot, full ASQA, ELI5, RAGTruth, corruption studies, ablations, tuning, cross-model and statistical research analysis require explicit manual commands. The runner records source/data/model/configuration hashes, question IDs, raw answers, atoms, evidence, decisions, metrics, telemetry and atomic checkpoints. Resume rejects changed identity or result checksums.

For a credible comparison, reserve disjoint development/calibration/held-out IDs; freeze prompts, thresholds, evidence pool and metrics; pair methods on identical drafts; collect two blinded human reviews and adjudicate disagreements; resample at question level; report failures and undefined denominators. The current smoke does not establish effectiveness. See the [manual guide](../experiments/EXPERIMENT_EXECUTION_GUIDE.md).
