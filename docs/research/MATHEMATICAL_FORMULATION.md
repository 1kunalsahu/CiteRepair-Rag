# Mathematical formulation

For sentence c, let A(c) be atomic propositions, D the displayed evidence pool, and C0(c) the original citations. An edge from atom a to document d has semantic similarity s(a,d), entailment e(a,d), contradiction x(a,d), neutral probability, evidence span and conservative factual-mismatch cue m(a,d). The operational support gate accepts e at least tau-e, x at most tau-x, and no explicit anchored factual conflict.

CECR scores an edge by alpha times entailment plus beta times similarity minus gamma times contradiction minus delta times mismatch. Its hard negative is the highest-similarity non-entailing candidate for the same atom. A positive edge must exceed that negative by a fixed margin. A claim-perturbation margin is applied only to validated functional-year alternatives.

MEGCR selects a bounded citation set S covering every atom and minimizes the number of citations plus lambda times estimated risk. Risk is the mean over atoms of the lowest selected-edge value of one minus entailment plus contradiction plus mismatch. Multiple selected documents receive a combined-premise NLI check against the original sentence; this remains a proxy for compositional reasoning.

SCCR confidence is the minimum across atoms of the maximum selected-edge entailment times one minus contradiction. A held-out isotonic mapping may calibrate it after manual labels. Repair proceeds only above the selective threshold; otherwise the method abstains. The current default is uncalibrated.
