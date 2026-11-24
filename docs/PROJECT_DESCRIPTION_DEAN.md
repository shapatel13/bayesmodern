PRIORI-X: Cost-Aware Bayesian & Causal Decision Support for Diagnosis and Treatment Selection

[Name], MD
[Title], Cooper Medical School of Rowan University
[Division / Department], Cooper University Health Care

[Name]
[Title]
[Center / Institute], Cooper University Health Care

[Name]
[M2 / Engineering Student], [School]

Diagnosis is a decision made under uncertainty, and much of its cost and harm
comes not from the final answer but from the path taken to reach it. Clinicians
order tests sequentially, often without an explicit account of how much a given
test will change the diagnosis, what it costs, or what it risks. Existing tools
address this only partially: guidelines are static, and machine-learning risk
scores produce a number without an explanation. More fundamentally, a predictive
model learns what correlates with an outcome, not what would happen if the
clinician acted differently — a model can correctly predict that patients placed
on a therapy do worse while that therapy is in fact beneficial, because the
sickest patients receive it. Separating those two claims is a causal problem, and
it is where most clinical AI quietly fails.

We have developed a research workbench, PRIORI-X, that treats diagnosis as explicit
probabilistic inference. It accepts a clinical note and returns a ranked
differential with posterior probabilities, the evidence for and against each
hypothesis with its provenance, and a ranked list of next-best tests scored by
likelihood ratio, expected information gain, cost, and procedural risk. A
parallel mechanism layer models latent physiologic states rather than named
diseases, so mixed physiology can be represented instead of forced into a single
label. A second component answers the interventional question directly, using a
formal causal-inference pipeline over observational critical-care data that
estimates each effect four independent ways and refuses to report a result when
the patient groups do not overlap enough to support a fair comparison. Every
recommendation is inspectable, and the system is deliberately non-autonomous: it
proposes and critiques; the clinician concludes.

The system improves itself offline. Cases it handles poorly become de-identified
reviewed cases, which are mixed with public medical benchmark data and used to
search for better reasoning policies using Microsoft Agent Lightning. A candidate
is promoted only after clearing held-out validation and safety gates. Learning
from live patient traffic is disabled by design.

Substantial engineering work remains before prospective evaluation. Students will
have the opportunity to contribute to the probabilistic engine and its
calibration, the cost and value-of-information models driving test selection, the
causal estimation and sensitivity-analysis pipeline, the offline optimization and
evaluation harness, and the clinician-facing interface. Near-term goals are to
expand the evidence catalogs from institution-approved sources, benchmark
diagnostic accuracy and calibration against published datasets and
clinician-reviewed cases from our own institution, and establish the safety and
evaluation framework required before any prospective clinical study.
