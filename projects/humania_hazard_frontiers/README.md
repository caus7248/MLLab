# Humania | Hazard–frontier pairs

**Research prospectus · December 2026**

When AI removes a constraint, do practitioners describe both a new possibility and a risk arising from that same change? Can a model recognize the connection in an unfamiliar interview?

The idea began with three examples. Each is a conjecture to test. None is a survey finding.

| Field | Constraint relaxed | Frontier | Hazard |
| --- | --- | --- | --- |
| Software | Implementation time | Small teams can attempt projects they once shelved | Junior developers may lose the practice that builds judgment |
| Mathematics | Cost of exploring variants | Researchers can revisit dormant conjectures and numerical methods | Results may accumulate faster than researchers can verify them |
| Education | Instructor availability | A student watching a recorded lecture can ask follow-up questions at midnight | Instant answers may bypass the struggle that builds independence |

## First lab — can two people see the same connection?

Use [Anthropic Interviewer](https://huggingface.co/datasets/Anthropic/AnthropicInterviewer), a collection of 1,250 professional interviews from the general workforce (1,000), creatives (125) and scientists (125). These are recruitment groups. A participant's profession must be established separately from their account.

1. Record the dataset revision and attribution (Anthropic, CC BY). Keep source text local. Sort transcript IDs within each group, then sample ten per group without replacement using seed 42. Save the sample manifest and software versions locally.
2. Read the first two interviews per group together to refine the definitions. Freeze the rubric. Two readers independently review the remaining 24, including interviews where no pair appears. Use interview prompts only for context. Flag connections suggested by the interviewer.
3. Record one row per candidate pair with transcript ID, field, change in capability, frontier and hazard turn numbers, link judgment, observed or anticipated consequences, prompt flag and reviewer. Retain an explicit empty row when neither side appears. Keep identifiers and excerpts out of published reports.
4. Report a cross-tabulation of each reader's interview-level decision (at least one linked pair or none), raw agreement and Cohen's kappa when defined. Check whether positive decisions actually refer to the same change and evidence. Document disagreements before adjudication.

**Link rule.** Both consequences must be attributable to the same specific change in the participant's account. Evidence may span turns. Mark ambiguous links uncertain and preserve one-sided accounts. Never supply a missing consequence from the analyst's own expectations.

For practice, compare two invented accounts.

- **Linked.** “The tutor gives my students hints whenever they get stuck. Now they can study after my office hours, but some ask for a hint before trying.”
- **Unlinked.** “My students can get tutoring after hours. I also worry about the energy used to generate promotional videos.” Both sentiments occur, but the speaker describes different uses.

**First deliverable.** A short agreement report with counts of linked, unlinked, uncertain and one-sided accounts, plus a disagreement analysis. If readers cannot consistently locate the same change, revise the rubric and repeat on fresh interviews. If positives are scarce, report that result before investing in a classifier.

## From reading to machine learning

Expand the annotated set before training. Reserve whole interviews for testing before extracting passages. Keep all turns from each interview together, fit vocabulary only on training data and exclude IDs, cohort labels and interviewer text from features.

1. **Learn the features.** Use TF–IDF and logistic regression to predict manually coded fields where support permits. Compare macro-F1 against a majority baseline. Inspect high-weight terms for prompt leakage.
2. **Find the evidence.** Train separate binary classifiers for hazards and frontiers so one passage can express both. Report precision, recall and F1 for each.
3. **Explore recurring changes.** Cluster training passages and inspect representative examples with practitioners. Compare TF–IDF with sentence embeddings. Treat cluster names as interpretations.
4. **Test the link.** Pair candidate passages within each interview. Compare a rule that links every co-occurrence with a classifier using passage similarity and shared task terms. Include unrelated pairs from the same field. Report held-out precision, recall and false links, first with human-selected passages and then with predicted passages. Bootstrap by interview for uncertainty. Try a PyTorch model only after establishing the baseline.

A model that detects enthusiasm and worry but cannot beat co-occurrence on linked pairs has missed the central question. Reliable links would establish how participants describe change. They would leave actual causal effects and population prevalence open.

## Follow-up interviews

Ask practitioners what used to be impractical, what they can now attempt and what difficulties they have encountered. Ask which changes, if any, connect those experiences. Revisit consenting participants over time to distinguish anticipated outcomes from lived ones.
