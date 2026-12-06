# Open problems — address AFTER the data-gathering work

## Blockers (training is wasted effort until these land)
1. **Wire brain.py to render_state.** `categorize_with_laya(request)` still passes
   only the raw request. All training rows are state-conditioned
   (GOAL: / DONE: / NEXT:). Train on one format, infer on another → the fine-tune
   transfers nothing, and nothing looks broken. Must be done before any training run.
2. **Add file_explorer_node to graph.py.** The `categorize` conditional edge has
   4 destinations; there is no file route. Adding the 5th key to
   CATEGORY_CRITERIA *alone* makes things worse — the router returns a category
   the graph cannot route. Both changes land together. The new node also needs
   logic to pick among the 11 file tools.
   - Criteria text already written: `FILE_EXPLORER_CRITERIA` in
     research/dataset/eval_baseline.py — move it into brain.py only after the
     as_shipped baseline number is recorded, so that measurement stays honest.

## Required after training
3. **Calibration.** The Laya checkpoint ships invalid temperatures (runtime warning
   on load), so the 0.72 gate is not a meaningful threshold today. Run
   `fit_temperature_map` + `fit_abstention_thresholds`. MIN_TYPE_N=10 is reachable;
   MIN_BUCKET_N=2000 is not.
4. **Report macro-F1, not accuracy.** cat6 majority class (goal_complete) is 34-42%.
5. **Use BTA-style paired metrics for termination/abstention**
   (½·TCR + ½·(1−OCR)). A model that always says "continue" or always "stop" can
   top a single-sided metric — on BFCL the 100%-irrelevance models rank 105th and
   108th overall. Report pair accuracy for the DIR minimal pairs for the same reason.

## Data gaps still open
6. **No abstention rows in the dataset.** Source identified (CLINC-OOS,
   clinc/clinc_oos, CC BY 3.0, 1,200 verified OOS utterances) but not integrated.
7. **External held-out set not built.** HWU64 identified and verified
   (github.com/xliuhw/NLU-Evaluation-Data, CC BY 4.0, 25,716 utts, 697 crowdworkers,
   mean 376 wordings/intent). Nothing downloaded into the project or mapped yet.
   Until then the "phrasings are all mine" caveat stands.
8. **3 of 5 categories have no external validation and no dataset exists**
   — file_explorer, application launching, mouse/keyboard. Verified absent from
   every public NLU intent corpus. Searching will not fix this; state it plainly
   in the write-up instead.

## To verify
9. **nodes.py:460** appears to call `select_tool_with_laya(target, "application")`
   with the category hardcoded. If so, tool selection there ignores routing
   entirely. Needs checking.

## Framing (settled, from the prior-art search)
10. Do NOT claim state-conditioned routing as the contribution — it is pre-empted
    by Agentic Abstention (arXiv:2606.28733, NeurIPS 2026; POMDP, {ANSWER, ABSTAIN,
    ACT}, π(a_t|h_t)), StateAlign (arXiv:2611.16304), and NIOCIS
    (arXiv:2610.25985, architecturally near-identical). Claim instead the artifact
    and the measurement: a Windows-desktop, closed-inventory router scoring
    selection / termination / abstention as three separate decisions, with
    call-level vs goal-level success reported side by side.
    - Termination ("goal complete → stop") ≠ abstention ("goal infeasible → don't
      act"). Nobody scores both alongside selection. Sharpest remaining edge.
    - BFCL removed irrelevance from multi-turn: all 1,124 irrelevance items are
      stateless. That seam is genuinely unstudied.
    - Reference point: NIOCIS gets 32.2% next-hop match. Per-node candidate
      restriction worth +3.5 pts over a flat catalog.