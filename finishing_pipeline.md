# Finishing & Clearing the Pipeline

This checklist covers everything needed to **fix, calibrate, and finish the pipeline that is already built**, with objective **Done When (Metrics & Checks)** criteria for every item.

---

## 1. Code Bugs & Incomplete Core Paths (CPU Fixes)

- [ ] **Fix `EvidenceArbitrationGate.arbitrate()` penalizing `UNCERTAIN` verdicts**
  - **File:** `src/pipeline/arbitration/gate.py` (lines 618–644, 738–771)
  - **Problem:** `_score_candidate_with_evidence()` downgrades anchor-consistency, cursive-glyph, and inconclusive-crop cases to `UNCERTAIN` ("Benefit of Doubt"), and the docstring (lines 641–644) says `UNCERTAIN` removes the error from deductions (*"never penalise on doubt"*). However, lines 738–740 execute `if GENUINE in verdicts or UNCERTAIN in verdicts: confirmed.append(err); continue`, keeping every `UNCERTAIN` error in `confirmed` and making the `UNCERTAIN` clearing block (lines 761–771) dead code.
  - **Fix:** Change line 738 to `if GENUINE in verdicts:` (or gate behind an explicit config flag, default `false`), and add a regression test in `tests/test_arbitration_gate_mock.py`.
  - **Done When:**
    - `pytest tests/test_arbitration_gate_mock.py` passes with `0` `UNCERTAIN`-only errors in `confirmed`.
    - `UNCERTAIN` verdicts are logged in `cleared` (lines 761–771 reachable and tested).

- [ ] **Fix single-segment script bypass in `ScriptCheckingPipeline.extract_script()`**
  - **File:** `src/pipeline/orchestrator.py` (line 1014 vs. 1161)
  - **Problem:** `if aligned_answers and len(aligned_answers) > 1:` routes any script with `len(aligned_answers) == 1` into the unsegmented fallback (`else:`), skipping Mode A exclusion, `is_obj` filtering, >350-word chunking, `ans.errors` population, and `e.question_no` assignment.
  - **Fix:** Change condition to `if aligned_answers:` (fallback only when `not aligned_answers`) and add a 1-answer unit test.
  - **Done When:**
    - Unit test confirms a 1-segment script runs chunking (>350 words), Mode A skipping, `ans.errors`, and `e.question_no` cleanly.

- [ ] **Fix `Stage4Evaluator` `monolithic` mode for English 6–10 rubrics**
  - **Files:** `src/pipeline/stage4_evaluator.py` (`Stage4Evaluator.run()`, lines 599–694), `src/prompts/stage4_rubric.py` (`build_stage4_prompt()`, lines 72–139)
  - **Problem:** Monolithic mode reads `rubric_data.get("criteria", [])` and `rubric_data.get("penalties", {})`, which **do not exist** in `configs/rubrics/english_class6.yaml`..`10_ssc.yaml`. It also uses `total_marks: 100` on Class 8 (wrongly counting Q14 `Class_Test`) and returns `question_evaluations=[]`, so `scripts/benchmark_evaluation.py` outputs `0` rows.
  - **Fix:** When `rubric_is_mode_based(rubric_data)` is true, include the paper's `question_map` (excluding `Class_Test` Q14), Mode A/B/C specifications, and answer key in the monolithic prompt, parse per-question results via `score_mode_a`/`b`/`c` into `question_evaluations`, and add `_generate_json` retry + sufficient `max_new_tokens`.
  - **Done When:**
    - `scripts/evaluate_scripts.py --eval-mode monolithic` succeeds on Classes 6, 7, 8, and 10 with `total_max_marks == 90.0` (Classes 6, 7, 8) and `100.0` (Class 10).
    - `question_evaluations` contains every non-class-test question and `scripts/benchmark_evaluation.py` scores `n_scored_with_gt > 0` across all 4 classes with `unscored` ≤ **2%** and **100%** greedy repeatability.

- [ ] **Preserve Stage 2 vs. Stage 2b transcripts separately in checkpoints & transcription scorer**
  - **Files:** `src/pipeline/orchestrator.py` (lines 655–679), `src/core/schemas.py`, `scripts/evaluate_transcription.py` (lines 91–96)
  - **Problem:** Stage 2b overwrites `stage2_result.verified_transcript = rec.transcript` in `page_<n>.json`, leaving pre-2b Stage 2 text only in `page_<n>.reconcile.json["before"]`. `evaluate_transcription.py` labels `verified_transcript` as `"stage1+2"` even when Stage 2b ran.
  - **Fix:** Store Stage 2-only and Stage 2b-reconciled transcripts separately in `page_<n>.json` and report `stage1`, `stage1+2`, and `stage1+2+2b` in `evaluate_transcription.py`.
  - **Done When:**
    - `page_<n>.json` preserves both Stage 2-only and Stage 2b transcripts (matching `page_<n>.reconcile.json["before"]` byte-for-byte for Stage 2-only).
    - `scripts/evaluate_transcription.py` prints separate rows for `stage1`, `stage1+2`, and `stage1+2+2b`.

- [ ] **Fix `get_sub_question_prompt_and_marks()` passage leak on `SE_08_Q1` Q4**
  - **File:** `src/pipeline/stage4_evaluator.py` (lines 69–72)
  - **Problem:** The regex stops at `\n\s*[0-9]{1,2}\.`, so `SE_08_Q1` Q4's `OFFICIAL QUESTION` prompt leaks the `"Read the text and answer the questions 5, 6 & 7 : Lord Byron..."` passage (which belongs to Q5–Q7, not Q4).
  - **Fix:** Stop before `\n\s*Read\s+the\s+(?:text|passage)\b` and respect `passages:` declarations from the answer key.
  - **Done When:**
    - `"Lord Byron"` does not appear in `get_sub_question_prompt_and_marks("4", load_question_for_script("SE_08_Q1", "english"))`.
    - Audit across all sub-questions of `SE_06_Q1`, `SE_07_Q1`, `SE_08_Q1`, `SE_10_Q1` confirms `0` cross-question passage leaks.

- [ ] **Fix `Stage 4` JSON parse failures (`unscored` questions)**
  - **Files:** `src/pipeline/stage4_evaluator.py`, `src/pipeline/stage2_verifier.py` (`_extract_json_from_text`)
  - **Problem:** 2 questions in `outputs/final/pipeline` (`SE_07_Q1_0009` Q6, `SE_08_Q1_0016` Q10) hit `unscored` due to unparseable JSON output.
  - **Fix:** Inspect the full raw outputs/logs for those two runs (truncation vs. unescaped quotes/braces) and harden `_extract_json_from_text` / retry prompt or `stage4_max_new_tokens`.
  - **Done When:**
    - Re-evaluating `SE_07_Q1_0009` and `SE_08_Q1_0016` yields `scoring_status == "scored"` (`n_unscored == 0` across all `outputs/final/pipeline` dev + test scripts).

- [ ] **Fix `LocalAPIEngine` (`vLLM`) thinking-mode override & batch usage sum**
  - **File:** `src/engine/local_api_engine.py` (lines 82–84, 243–244)
  - **Problem:** `exact_inputs` hardcodes `"enable_thinking": False` even when `thinking_mode=True`, and `generate_multimodal_batch()` overwrites `self.last_usage` with the last item instead of summing.
  - **Fix:** Set `"enable_thinking": bool(thinking_mode)` and sum token counts across batch results.
  - **Done When:**
    - Unit test in `tests/test_local_api_engine.py` verifies `"enable_thinking": True` when `thinking_mode=True` and `last_usage["total_tokens"] == sum(batch_tokens)`.

- [ ] **Fix broken CLI scripts & `config.py` default drift**
  - **Files:** `scripts/extract_scripts.py` (line 91), `scripts/run_pipeline.py` (line 141), `src/core/config.py`
  - **Done When:**
    - `extract_scripts.py` interactive wizard selects paper subfolders without `NameError: paper_choice`.
    - `run_pipeline.py --mock --image <sample>` completes without `TypeError: image_input`.
    - All defaults in `src/core/config.py` (`line_reconciliation`, `stage4_thinking_mode`, `ArbitrationWeights`) match `configs/pipeline_config.yaml` (`0` mismatches).
    - Full test suite `pytest tests` passes (`0` failures).

---

## 2. Answer Keys, Rubrics & Question Papers (Classes 6–8 & 10)

- [ ] **Complete and teacher-verify the 6 missing Mode B answer keys**
  - **Files:** `configs/answer_keys/drafts/mode_b_drafts.yaml` → `configs/answer_keys/SE_07_Q1.yaml`, `SE_08_Q1.yaml`, `SE_10_Q1.yaml`
  - **Problem:** `SE_07_Q1` Q2 & Q10, `SE_08_Q1` Q2 & Q10, and `SE_10_Q1` Q8 & Q9 have no active `mode_b` keys (graded blind against the question/passage only). `mode_b_drafts.yaml` is unread by the pipeline and still has `TODO` items (with `SE_08_Q1` Q10 completely `TODO`).
  - **Done When:**
    - **0** `TODO` entries remain; all 6 Mode B keys are teacher-verified and placed in `configs/answer_keys/SE_*_Q1.yaml`.
    - `scripts/lint_rubrics.py` reports **0** `"Mode B with no reference answers in the key"` warnings.
    - Dev-split Mode B MAE improves on `SE_08_Q1` Q10 (currently `2.875` pipeline) and `SE_07_Q1` Q10 (currently `1.500`).

- [ ] **Fix `SE_07_Q1` Q8 (`Sentence_Making` vs. `Sentence_Matching` defect)**
  - **Files:** `configs/answer_keys/SE_07_Q1.yaml`, `configs/rubrics/english_class7.yaml`, `data/questions/english/SE_07_Q1.txt`
  - **Problem:** Parsed paper prints full target sentences as cues, rubric says `Sentence_Making` while key says `Sentence_Matching`, and `SE_07_Q1.yaml` accepts broken direct-question word order (`"where is the post office"`, `"do you know where is..."`), causing MAE `1.167` (dev) / `2.400` (test).
  - **Done When:**
    - `scripts/lint_rubrics.py` reports **0** `"task type differs"` warnings for `SE_07_Q1` Q8.
    - Broken direct-question inversions are removed from `accepted:` (or Q8 is aligned with the printed task and teacher convention), reducing dev MAE from **`1.167` to ≤ `0.60`**.

- [ ] **Fix `SE_06_Q1` Q5 Table Completion strictness**
  - **File:** `configs/answer_keys/SE_06_Q1.yaml` (lines 67–81)
  - **Problem:** Rejects valid orderings (`"Math . Bangla and English"`), full-sentence cells (`"8 in Bangla, 9 in English and 10 in Mathematics"`), and `"6 marks each"`, causing MAE `1.400` / `2.000` (bias `−1.400` / `−2.000`).
  - **Done When:**
    - Dev-split `SE_06_Q1` Q5 MAE drops from **`1.400` to ≤ `0.50`** and bias is within **`±0.30`** (tuned on dev only).

- [ ] **Add `passages:` declarations to Classes 6–8 keys & clean up linter warnings**
  - **Files:** `configs/answer_keys/SE_06_Q1.yaml`, `SE_07_Q1.yaml`, `SE_08_Q1.yaml`, `SE_10_Q1.yaml`; `configs/rubrics/english_class6.yaml`, `english_class7.yaml`
  - **Done When:**
    - `SE_06_Q1.yaml`, `SE_07_Q1.yaml`, `SE_08_Q1.yaml`, and `SE_10_Q1.yaml` all have `passages:` mappings and `verified: true` (`SE_10_Q1.yaml` also has `question_id: SE_10_Q1`).
    - `short_length_below_50_words` name vs. `threshold_words: 40` mismatch in `english_class6.yaml` and `english_class7.yaml` is resolved.
    - `scripts/lint_rubrics.py` produces **0 errors** and **0 key/cap/task-type warnings**.

---

## 3. Human Checks, Stage 3/3b Calibration & Full Extraction

- [ ] **Resolve `team_check` duplicate answers & swapped-label rule**
  - **Files:** `outputs/team_check/final_review.csv`, `final_pipeline.csv`, `final_opus_text.csv`
  - **Done When:**
    - **100%** of rows in `outputs/team_check/final_*.csv` have `chosen_copy` (`1` or `2`).
    - Re-running `scripts/benchmark_evaluation.py --team-check ...` shows **`n_team_check_open == 0`**.
    - Team policy recorded for swapped-header scripts (e.g., `SE_10_Q1_0020` Q10/Q11).

- [ ] **Label Stage 3b arbitration candidates & fit fusion weights**
  - **Files:** `data/labels/arbitration_labels.csv`, `configs/pipeline_config.yaml`, `scripts/evaluate_arbitration.py`
  - **Problem:** `data/labels/arbitration_labels.csv` does not exist; `configs/pipeline_config.yaml` uses provisional unfitted weights (`bias: -0.3, phonetic: 0.6, writer: 1.2, consensus: 2.0, forced_choice: 2.4`).
  - **Done When:**
    - ≥ **150–200** candidates labeled (`G` / `A` / `U`) across ≥ **15** dev scripts spanning Classes 6, 7, 8, and 10 via `scripts/label_arbitration_candidates.py`.
    - `scripts/evaluate_arbitration.py --labels data/labels/arbitration_labels.csv --fit --write-config` meets **leave-one-script-out** targets:
      - `AMBIGUITY` precision ≥ **0.85** and `GENUINE` precision ≥ **0.85**
      - **`ambiguity_penalised` (`A -> GENUINE`) ≤ 10%**
      - **ECE ≤ 0.10**
    - Fitted weights written to `configs/pipeline_config.yaml`.

- [ ] **Run full extraction (Stages 0–3b) across all Classes 6, 7, 8, and 10 scripts**
  - **Problem:** Currently all 92 extracted scripts in `outputs/extracted/english/se_{06,07,08}_q1/` have `0` Stage 3 errors and `0` `stage3b_arbitration.json` files, `se_10_q1` has `30/33` extracted, and all `outputs/final/` evaluations ran with `stage3_nonzero == 0` (telling Mode C `"No confirmed linguistic errors."` and applying `0` Mode B penalties).
  - **Done When:**
    - **124 / 124** non-excluded scripts (`21` C6 + `34` C7 + `36` C8 + `33` C10) have complete `extraction_result.json` with Stage 3 errors populated and `stage3b_arbitration.json` saved.
    - Re-running Stage 4 produces non-zero `stage3_errors` and `linguistic_penalty > 0` where confirmed Mode B errors exist, and real error lists in Mode C prompts.

- [ ] **Close remaining extraction, segmentation & engine items**
  - **Prompt vocab decision:** Lock `pipeline.prompt_question_vocab` (`true` vs `false`) using the dev/silver benchmarks in `docs/RESULTS_2026-11-04.md`.
  - **Segmentation misses (`scripts/audit_segmentation.py`):** Inspect the remaining `16` missing + `3` header-only OCR cases with teacher marks > 0 (plus `6` on digitized) and fix any generic header/content-evidence gaps found on dev.
  - **vLLM parity (if using vLLM):** Run Stage 4 on ≥ 10 dev scripts via `LocalAPIEngine` (`vLLM`) vs. `GemmaCudaEngine`.
  - **Mode C expert calibration check:** Obtain expert checks on the largest writing-gap scripts (Class 10 Q10/Q11 bias `+2.26 / +2.96`, Class 6–8 summaries `r = -0.22..0.17`) to confirm whether rubric wording or teacher scale compression is responsible.
  - **Done When:**
    - `prompt_question_vocab` setting finalized in `configs/pipeline_config.yaml`.
    - `audit_segmentation.py` OCR missing-with-teacher-marks drops from **`16 + 3` to ≤ 5**.
    - If vLLM is enabled: Stage 4 dev check shows **≤ 0.05 MAE diff** and **≥ 95% exact mark match** vs. `GemmaCudaEngine`.
    - Mode C expert review completed and any needed rubric clarifications (non-overfitted) locked.

---

## 4. Pipeline Completion Gate (All Green Summary)

The built pipeline is finished when **every row below passes on the dev split** (before touching the frozen test split for final evaluation):

| Check / Metric | Current Baseline | Required to Declare Pipeline Finished |
|---|---|---|
| Unit tests (`pytest tests`) | 367 pass, 0 fail | **All pass (`0` fail)** incl. new tests for `gate.py`, `orchestrator.py`, `monolithic`, `LocalAPIEngine` |
| Rubric & key linter (`lint_rubrics.py`) | 0 errors, 19 warnings | **0 errors**, **0 missing-Mode-B / task-mismatch / cap-name warnings** |
| Stage 3 & 3b coverage | 0/92 (C6–C8), 30/33 (C10) | **124 / 124** non-excluded scripts (`21` C6, `34` C7, `36` C8, `33` C10) |
| Stage 3b calibration (`evaluate_arbitration.py`) | Unfitted defaults (no labels) | **LOSO `A->GENUINE` ≤ 10%, ECE ≤ 0.10, `GENUINE`/`AMBIGUITY` P ≥ 0.85** |
| Team check (`outputs/team_check/final_*.csv`) | 9–13 open | **0 open (`chosen_copy` 100% filled)** |
| Unscored Stage 4 questions | 2 (`pipeline`) | **0** on dev (≤ **0.2%** overall) |
| Missing segments w/ teacher > 0 (`audit_segmentation.py`) | 22 (16 OCR + 3 header-only) | **≤ 5** across OCR scripts |
| Stage 2 vs. 2b checkpoint tracking | Overwritten (`stage2b` overwrites `stage2`) | **Both saved & scored independently** in `evaluate_transcription.py` |
| Monolithic Mode (`eval_mode="monolithic"`) | Broken (`question_evaluations=[]`) | **Full per-question & total scoring (`total_max_marks` 90/90/90/100), `unscored` ≤ 2%** |
| Mode A MAE on `pipeline` text (dev) | 0.703 (`SE_06` 0.809, `SE_07` 0.855) | **≤ 0.50 overall** (`SE_06` Q5 ≤ 0.50, `SE_07` Q8 ≤ 0.60) |
| Greedy repeatability (10 scripts) | 100% (110/110 modular) | **100% on both `modular` and `monolithic`** |

---

## 5. Recommended Work Order

1. **Fix CPU code bugs & tests (Section 1):** `gate.py`, `orchestrator.py`, `monolithic` mode, Stage 2/2b checkpoint split, `SE_08_Q1` Q4 passage leak, JSON parse handling, `LocalAPIEngine`, CLI scripts, and `config.py`.
2. **Fix keys & rubrics + human `team_check` (Sections 2 & 3.1):** Finish `mode_b_drafts.yaml`, fix `SE_07_Q1` Q8 & `SE_06_Q1` Q5, add `passages:` and `verified: true`, fill `chosen_copy`, and verify `lint_rubrics.py`.
3. **Label & fit Stage 3b, then run full C6–C8 extraction + re-evaluation (Section 3):** Generate Stage 3/3b candidates on dev, label `data/labels/arbitration_labels.csv`, fit weights, run Stage 1–3b on all 124 scripts, re-run Stage 4, and verify every row of the **Section 4 Completion Gate**.
