# IEEE conference paper draft

`main.tex` is an IEEE conference paper (IEEEtran, `conference` option) describing the v3 matched-pair study and the MedPsy-4B reliability layer. Its title is the project title. `main.pdf` is the compiled two-column version (6 pages, abstract 215 words) and `main.docx` is an editable single-column Word version of the same text (it runs to 7 pages because it is single-column). The 9-page version before the cut is in git history (commit 8d3daf7 and later).

## Build

```bash
python3 paper/scripts/make_figures.py
```

```bash
cd paper/figures && pdflatex architecture && pdftoppm -png -r 300 -singlefile architecture.pdf architecture
```

```bash
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

```bash
cd paper && bash scripts/build_docx.sh
```

The first command draws the four data figures (PDF for LaTeX, PNG for Word); the 6-page paper uses two of them (budget sweep and reliability layer), and the MedQA bar chart and ROC curves are kept for slides or a longer version and refits the reliability layer exactly as `apply_reliability_test.py` does. The second draws the architecture figure (Fig. 1) from `figures/architecture.tex`. The last one needs pandoc and python-docx, and must run after the LaTeX build because it reads figure, table, and section numbers from `main.aux`. `scripts/docx/ieee.csl` is the IEEE style from the Citation Style Language project (CC BY-SA 3.0).

## Check the numbers

Every number in the paper can be recomputed from the committed outputs:

```bash
python3 paper/scripts/paper_numbers.py
```

The reliability-layer numbers (Section IV-F, Table VI, Fig. 5) are recomputed by `apply_reliability_test.py` and `paper/scripts/make_figures.py`; the per-dataset validation rates (18/200 MedQA, 5/200 PubMedQA, 0/60 controls) come from the same out-of-fold scores.

There are three exceptions. The MedPsy-4B MedQA retrieval run (C2) has no committed per-question file, so its values come from `outputs/analysis/pair_b_equal_budget.md` and `outputs/analysis/medpsy_rag.md`. The same applies to MedPsy-4B's closed-book recovered accuracy (87.6%) and mean generated tokens (563 → 758, from `docs/tables/table3_efficiency.md`). MedPsy-4B's closed-book strict accuracy (83.2%) is recomputed from `outputs/sc_test/medpsy-4b/.../medqa.jsonl`.

## How the paper differs from `docs/paper/` and `docs/tables/`

These changes remove claims that were wrong or could mislead a reviewer.

1. **PubMedQA + abstract (C3) is left out.** In the v3 runs the abstract never reached the prompt. Median prompt length is only about 43 tokens longer than the question-only prompt; a real abstract adds about 400. Qwen3-1.7B's reasoning says "the abstract is not provided" in 119 of 500 answers. The C3 numbers in `docs/tables/` (for example MedGemma 57.0% vs. Gemma 53.0%) are therefore not "oracle abstract" results. To report this condition, fix the question file used on Kaggle so that it has the `context` field, then rerun C3. The paper does not mention this condition at all, so its conditions are renumbered: paper C3/C4 (unanswerable without/with retrieval) are the `C4`/`C5` folders in `outputs/` and `docs/tables/`.
2. **Unanswerable set: confidence, not abstention.** The v3 prompts gave no way to abstain, so "0 abstentions" and "strict accuracy 28.6%" (which is just 40 controls out of 140) say nothing about abstention. The paper reports AUROC of confidence instead.
3. **Pair B is presented as a budget result.** Qwen3-4B-Thinking-2507 hit the 1,024-token cap on 498 of 500 questions. The paper does not claim that MedPsy-4B is "82.8 points better at medicine". It reports the recovered-accuracy gap (+20.8) and the validation budget sweep.
4. **One medical-vs-general comparison per pair.** `docs/tables/table_matched_pairs_rq1.md` and `table_group_cmh_interaction.md` compare MedPsy (thinking) with non-thinking Qwen3 runs whose raw files are not in the repo. That mixes domain adaptation with reasoning mode, so the paper does not use them.
5. **Corrected method details.** The old drafts were wrong in several places. The dense index is exact (`IndexFlatIP`), not IVF-PQ. Qwen and MedPsy ran in float16, not bfloat16. MedPsy is built on Qwen3, not Qwen2.5. The conditions are C1 closed-book, C2 retrieval, C3 abstract, C4/C5 unanswerable without/with retrieval, not "C3 PubMedQA baseline".
6. **Architecture figure.** Fig. 1 redraws the five-stage project diagram with these corrections: no C3 condition; Pair A's general model is Qwen3-1.7B in thinking mode and Pair B's is Qwen3-4B-Thinking-2507; the budget is 1,024 tokens for reasoning models and 16/40 for direct models; Holm correction covers 6 primary tests, not 15; Recall@5 = 30% and "reranker +7.6 pts" are dropped (they used a loose string match and cannot be recomputed from committed files); "NLI citation support" is dropped (the labels in `outputs/analysis_nli/` come from an LLM judge, not from people, and cover only 50 rows); the reliability layer is shown as applying to MedPsy-4B, its two "insufficient information" features never fired, and its threshold is described as a validation threshold, because the 5% false-abstention target was not met on test (8.6%).
7. **Citations.** References that could not be confirmed were removed, including "EIS 2026 Proceedings" and arXiv 2605.21807 from `docs/tables/table_literature_comparison.md`.

## Before submission

- For double-blind review, make the author block anonymous. The paper has no code-availability statement, at the authors' request; add one only if the venue requires it.
- Check these references by hand. The session that drafted the paper could not reach arXiv, the ACL Anthology, or Hugging Face, so they were written from the authors' own citation blocks or from memory:
  - `gemma3` (arXiv:2503.19786) and `sellergren2025medgemma` (arXiv:2507.05201): confirm the IDs and the author list.
  - `jeong2024medadapt`: confirm the EMNLP 2024 venue and add page numbers.
  - `chen2024overthinking` (arXiv:2412.21187): confirm the author list.
  - `pal2023medhalt`: confirm the CoNLL 2023 pages (314–334).
  - `medpsycard`: confirm that the MedPsy models are post-trained from Qwen3 checkpoints of the same size, as the paper states.
  - Published versions entered from memory: `liu2024lost` (TACL 12), `shi2023distracted` (ICML 2023), `lewis2020rag`, `wei2022cot`, `geifman2017selective`, `guo2017calibration`, `rajpurkar2018squad2`.
- The paper is exactly six pages including references.
- At the authors' request the paper has no separate Limitations section. The final paragraph of Section V is a short scope statement. Caveats needed to read a result correctly stay next to that result: the Pair B upper bound, the forced-choice prompts on the unanswerable set, the test false-abstention rate, and the clinical-use disclaimer.
- Amrita Vishwa Vidyapeetham, Bengaluru references (end of `refs.bib`): the affiliations and details of `nair2024bloomz`, `deyar2025kashmiri`, and `kumar2022dementia` were checked on PubMed. `peri2024chatbot`, `ramani2026hallucination`, and `wagh2023clinical` were checked on Crossref (title, venue, pages or article number), with the Bengaluru campus confirmed by Crossref or amrita.edu. `wagh2023clinical` still lacks its LNCS volume number, which Crossref does not give.
