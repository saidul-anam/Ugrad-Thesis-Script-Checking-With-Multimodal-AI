# Step-by-Step Pipeline Completion Plan & Verification Metrics

**Current status snapshot (2026-12-04):**
- **`pytest tests -q`:** **`378 passed in 5.16s`** *(up from `367`)*
- **`scripts/lint_rubrics.py`:** **`0 errors, 17 warnings`** *(all 17 remaining warnings are deferred teacher/domain items; `0` cap-name warnings)*
- **`scripts/audit_segmentation.py` (245 scripts total):**
  - **OCR (`Missing + Header-only` w/ teacher > 0):** **`7` (`6 + 1`)** *(down from `20` post-Step 2.4 / `19` initial baseline; `SE_08_Q1` OCR: `0`; dev split has `0` segmenter misses remaining, only 1 VLM body omission `SE_07_Q1_0001 Q1`)*
  - **Digitized:** **`7` (`5 + 2`)** *(down from `9` post-Step 2.4 / `8` initial baseline)*
  - **`Foreign header inside`:** `12` | **`Empty pages`:** `0` | **`Errors`:** `0`
- **Remaining GPU / Labeling Work:** Stage 0–3b extraction & arbitration labeling (`data/labels/arbitration_labels.csv` does not exist yet), full 124-script re-extraction (`0/92` Classes 6–8 populated, `30/33` Class 10), and Stage 4 re-evaluation (`modular` & `monolithic`).
- **Deferred Non-Technical / Domain Work:** Mode B keys (Step 2.1), `SE_07_Q1` Q8 key/rubric convention (Step 2.2), and `team_check` / Mode C / `prompt_question_vocab` policy lock (Step 2.5; `final_review.csv`: `9`, `final_pipeline.csv`: `13`, `final_opus_text.csv`: `9`, `final_repeat.csv`: `0`).

> **Discipline Rule:** Do all tuning, key adjustments, segmentation fixes, and Stage 3b weight fitting on the **dev split** (`configs/splits/eval_split.csv`, 86 scripts) and **never** inspect or tune on the frozen **test split** (37 scripts).

---

## Part 1 — Completed (`[DONE]`, All Offline / CPU Technical Work)

### [x] Step 1.1 — Fix `EvidenceArbitrationGate.arbitrate()` penalizing `UNCERTAIN`
- **Targets:** `src/pipeline/arbitration/gate.py` (line 738), `tests/test_arbitration_gate_mock.py`
- **Completed:** Changed `if GENUINE in verdicts or UNCERTAIN in verdicts:` → `if GENUINE in verdicts:` so `UNCERTAIN` errors route to `cleared` without deducting marks; added regression test `test_arbitrate_clears_uncertain_without_penalizing`.

### [x] Step 1.2 — Fix single-segment script bypass in `ScriptCheckingPipeline.extract_script()`
- **Targets:** `src/pipeline/orchestrator.py` (line 1014), `tests/test_pipeline_mock.py`
- **Completed:** Changed `if aligned_answers and len(aligned_answers) > 1:` → `if aligned_answers:`; added `test_single_segment_script_runs_per_question_stage3` covering >350-word chunking, Mode A skipping, `ans.errors`, and `e.question_no`.

### [x] Step 1.3 — Preserve Stage 2 vs. Stage 2b transcripts separately
- **Targets:** `src/core/schemas.py` (`Stage2VerificationResult`), `src/pipeline/orchestrator.py`, `scripts/evaluate_transcription.py`, `tests/test_pipeline_mock.py`
- **Completed:** Added `stage2_only_transcript` and `stage2b_reconciled_transcript` to `Stage2VerificationResult` and updated `scripts/evaluate_transcription.py` to emit independent `stage1`, `stage1+2`, and `stage1+2+2b` rows.

### [x] Step 1.4 — Fix `get_sub_question_prompt_and_marks()` passage & section-header leak
- **Targets:** `src/pipeline/stage4_evaluator.py`, `tests/test_stage4_modes.py`
- **Completed:** Stopped sub-question slicing before `Read the [following] text/passage/poem/extract` and `Part/Section [A-Z]:`, stripped declared-passage overlaps, and verified `0` cross-question passage leaks across `SE_06_Q1`–`SE_10_Q1` (`test_no_cross_question_passage_leaks`).

### [x] Step 1.5 — Fix `Stage4Evaluator` `monolithic` mode for mode-based English rubrics
- **Targets:** `src/prompts/stage4_rubric.py`, `src/pipeline/stage4_evaluator.py`, `src/pipeline/orchestrator.py`, `src/engine/mock_engine.py`, `tests/test_stage4_modes.py`
- **Completed:** Added `rubric_is_mode_based(rubric_data)` routing, `_build_mode_based_monolithic_prompt()`, `_run_mode_based_monolithic()`, and shared `_score_parsed_mode_item()` excluding `Class_Test`. Verified `--mock --eval-mode monolithic` + `benchmark_evaluation.py`: `total_max_marks == 90.0 / 90.0 / 90.0 / 100.0`, `50/50` questions scored.
- *(GPU verification of real `monolithic` scores & repeatability remains in Phase 4 Step 4.2.)*

### [x] Step 1.6 — Harden Stage 4 JSON extraction (`unscored` questions)
- **Targets:** `src/pipeline/stage2_verifier.py` (`_extract_json_from_text`, `sanitize_latex_json`), `src/pipeline/stage4_evaluator.py`, `tests/test_extraction_accuracy_fixes.py`
- **Completed:** Generalized invalid JSON backslash escaping, added `_repair_unescaped_quotes()`, LIFO `_close_truncated_json()`, and `JSONDecoder().raw_decode()` fallback; added `test_extract_json_hardened_cases` covering `SE_07_Q1_0009` Q6 and `SE_08_Q1_0016` Q10 patterns.

### [x] Step 1.7 — Fix `LocalAPIEngine`, broken CLI scripts, config drift, and arbitration globbing
- **Targets:** `src/engine/local_api_engine.py`, `tests/test_local_api_engine.py`, `scripts/extract_scripts.py`, `scripts/run_pipeline.py`, `src/core/config.py`, `scripts/label_arbitration_candidates.py`, `scripts/evaluate_arbitration.py`
- **Completed:** Fixed `enable_thinking`, summed batch `last_usage` without double-counting `usage_totals`, fixed `paper_choice` prompt and `input_source=img_path`, synced `src/core/config.py` defaults to `configs/pipeline_config.yaml` (`0` mismatches), and switched arbitration scripts to `rglob`.

### [x] Step 2.3 (Technical) — General `Table_Completion` matching (`SE_06_Q1` Q5 & all classes)
- **Targets:** `src/pipeline/stage4_modes.py` (`_norm()`, `_clean_cand_text()`, `_table_tokens_match()`, `_matches_accepted()`), `tests/test_stage4_modes.py`
- **Completed:** Added Latin diacritic folding in `_norm()`, preserved circled digits / bare numbers (`6 marks`, `8 in Bangla`) in `_clean_cand_text()`, lowered multi-word containment threshold (`len >= 6`), and added order-/conjunction-insensitive `_table_tokens_match()` with numeric-contradiction and partial-list guards. Verified on stored dev outputs (`SE_06_Q1` Q5 MAE `1.600 → 0.333` on `pipeline`, `1.400 → 0.200` on `review`, plus gains on `SE_07` Q5, `SE_08` Q5, `SE_10` Q4).

### [x] Step 2.4 (Mechanical) — Add `passages:`, `question_id`, and fix cap naming
- **Targets:** `configs/answer_keys/SE_06_Q1.yaml`, `SE_07_Q1.yaml`, `SE_08_Q1.yaml`, `SE_10_Q1.yaml`; `configs/rubrics/english_class6.yaml`, `english_class7.yaml`
- **Completed:** Added verbatim `passages:` declarations to `SE_06_Q1.yaml`–`SE_08_Q1.yaml`, added `question_id: SE_10_Q1` to `SE_10_Q1.yaml`, and renamed `short_length_below_50_words` → `short_length_below_40_words` (`0` errors, `0` cap-name linter warnings).

### [x] Step 3.1 — Audit & reduce OCR segmentation misses (CPU, Dev-Split Tuned)
- **Targets:** `src/pipeline/answer_segmenter.py`, `tests/test_dynamic_segmenter.py`
- **Completed:**
  1. Added header-context normalization for circled question numbers (`①..⑳` standalone, `③ A.`, `⑥ @`), `As Answer` prefixes, and `1ono`/`1o` OCR typos before `no`/`q`/`ques`, without touching circled sub-items (`⑥ Ans:`, `①(a + v)`, `⑥False`).
  2. Expanded `_UNNUMBERED_HEADER_RE` (`Ans to the ans no. ()`, `QNO QIAI`), added structural fingerprints (`True_False`, `Vocabulary`, `MCQ`, and `Sentence_Matching` tolerance after unnumbered headers), and deferred tied passage-shared keyword titles to structural/content checks.
  3. Added struck-wrapped header recovery (`_recover_inner_headers`, pulling trailing continuations along) and item-list `(a)` / `[unclear: ...]` split candidates + `ctx.content_keeps` passage tie-breaking in `_fill_gaps_by_content`.
- **Verified:** `pytest tests -q` → **`378 passed in 5.16s`**; `scripts/audit_segmentation.py` OCR (`Missing + Header-only` w/ teacher > 0) dropped **`20 → 7`** (`SE_08_Q1` OCR: `6 → 0`; dev split: `0` segmenter misses remaining, only 1 VLM omission `SE_07_Q1_0001 Q1`; digitized improved **`9 → 7`**).

---

## Part 2 — What's Left

### Group A — Teacher / Domain Decisions (`[DEFERRED — Do Before Final Phase 4 Evaluation]`)

#### [ ] Step 2.1 — Complete and teacher-verify the 6 missing Mode B answer keys
- **Targets:** `configs/answer_keys/drafts/mode_b_drafts.yaml` → `configs/answer_keys/SE_07_Q1.yaml`, `SE_08_Q1.yaml`, `SE_10_Q1.yaml`
- **Work:** Complete all `TODO` items (`SE_07_Q1` Q10 a/d/e, `SE_08_Q1` Q10, `SE_10_Q1` Q8 & Q9), get teacher verification on all 6 keys (`SE_07` Q2/Q10, `SE_08` Q2/Q10, `SE_10` Q8/Q9), and mark `verified: true` (including `SE_10_Q1.yaml` metadata from Step 2.4).
- **Done When:** **`0`** `TODO` entries; `scripts/lint_rubrics.py` reports **`0`** `"Mode B with no reference answers in the key"` warnings; Mode B dev MAE improves from `2.875` (`SE_08` Q10) and `1.500` (`SE_07` Q10).

#### [ ] Step 2.2 — Fix `SE_07_Q1` Q8 (`Sentence_Making` vs. `Sentence_Matching`)
- **Targets:** `configs/answer_keys/SE_07_Q1.yaml`, `configs/rubrics/english_class7.yaml`, `data/questions/english/SE_07_Q1.txt`
- **Work:** Align `task_type` across rubric and key, align `SE_07_Q1.txt` if needed, and verify `accepted:` entries per teacher convention.
- **Done When:** `scripts/lint_rubrics.py` reports **`0`** `"task type differs"` warnings for `SE_07_Q1` Q8; `SE_07_Q1` Q8 dev MAE drops from `1.167` (`pipeline`) / `1.333` (`review`) to ≤ **`0.60`**.

#### [ ] Step 2.5 — Resolve `team_check` duplicates & lock policy/ablation decisions
- **Targets:** `outputs/team_check/final_review.csv`, `final_pipeline.csv`, `final_opus_text.csv`; `configs/pipeline_config.yaml`; *(optional)* `SE_06_Q1.yaml` Q5 teacher phrasing check (`"6 marks each"`) from Step 2.3
- **Work:**
  1. Fill `chosen_copy` (`1` or `2`) for every row in `outputs/team_check/final_*.csv` and document policy for swapped-header scripts (e.g., `SE_10_Q1_0020` Q10/Q11).
  2. Lock `pipeline.prompt_question_vocab` (`true` vs `false`) in `configs/pipeline_config.yaml` based on `docs/RESULTS_2026-11-04.md`.
  3. Complete expert review of Mode C writing discrepancies (Class 10 Q10/Q11 bias `+2.262 / +2.957`; Class 6–8 summaries `r = -0.22..0.17`).
- **Done When:** **100%** `chosen_copy` filled (`n_team_check_open == 0` in `benchmark_evaluation.py`); `prompt_question_vocab` and Mode C rubric review locked.

---

### Group B — GPU Calibration & Optional vLLM Parity (Dev Split Only)

#### [ ] Step 3.2 — Generate Stage 3/3b candidates on dev & label for arbitration fitting (`GPU → Human → CPU`)
- **Targets:** `data/labels/arbitration_labels.csv`, `configs/pipeline_config.yaml`, `scripts/label_arbitration_candidates.py`, `scripts/evaluate_arbitration.py`
- **Work:**
  1. Run Stage 0–3b extraction on ≥ **15 dev scripts** spanning Classes 6, 7, 8, and 10 (`se_10_q1` already has 30 scripts with `stage3b_arbitration.json`).
  2. Generate the labeling sheet:
     ```bash
     ./script_checking/bin/python scripts/label_arbitration_candidates.py --lang english --per-script 20
     ```
  3. Human-label ≥ **150–200** candidates (`G` / `A` / `U`) across ≥ **15** dev scripts using contact sheets in `data/labels/contact_sheets/`.
  4. Fit weights and verify leave-one-script-out (LOSO) calibration:
     ```bash
     ./script_checking/bin/python scripts/evaluate_arbitration.py --labels data/labels/arbitration_labels.csv --fit --write-config
     ```
- **Done When:** ≥ 150–200 labeled candidates across ≥ 15 dev scripts; LOSO `AMBIGUITY` P ≥ **0.85**, `GENUINE` P ≥ **0.85**, `ambiguity_penalised` (`A -> GENUINE`) ≤ **10%**, **ECE ≤ 0.10**; fitted weights written to `configs/pipeline_config.yaml`.

#### [ ] Step 3.3 — Verify vLLM Stage 4 parity *(Only if switching Stage 4 to vLLM; GPU)*
- **Work:** Run Stage 4 (`modular`) on ≥ **10 dev scripts** using `LocalAPIEngine` (`vLLM`) and compare against `GemmaCudaEngine`.
- **Done When:** Mean absolute mark difference ≤ **0.05** and exact mark agreement ≥ **95%**.

---

### Group C — Full GPU Re-Extraction & Re-Evaluation

#### [ ] Step 4.1 — Run full Stages 0–3b extraction on all 124 non-excluded scripts (`GPU`)
- **Work:** Re-run extraction (with fitted Stage 3b weights and Stage 2 vs. Stage 2b transcript fields) across all **124** non-excluded scripts: `21` Class 6 + `34` Class 7 + `36` Class 8 + `33` Class 10 (completing `SE_10_Q1_0031`–`0033` and populating Stage 3/3b for Classes 6–8).
- **Done When:** **`124 / 124`** scripts have `extraction_result.json` with non-empty Stage 3 / `stage3b_arbitration.json` and separate Stage 2 vs. Stage 2b fields in `page_<n>.json`; `scripts/evaluate_transcription.py` prints `stage1`, `stage1+2`, and `stage1+2+2b`.

#### [ ] Step 4.2 — Re-run Stage 4 (`modular` and `monolithic`) & repeatability check (`GPU`)
- **Work:**
  1. Re-run `scripts/evaluate_scripts.py` in `modular` mode on all 124 extracted scripts.
  2. Re-run `scripts/evaluate_scripts.py --eval-mode monolithic` across Classes 6, 7, 8, and 10.
  3. Re-run 10 scripts twice under greedy decoding (`temperature=0.0`) for both `modular` and `monolithic`.
  4. Resolve any fresh `team_check` rows, then score dev first via `scripts/benchmark_evaluation.py`.
- **Done When:** Non-zero `stage3_errors` and `linguistic_penalty > 0` appear on Mode B questions with confirmed errors; Modular & Monolithic `unscored` == **0** on dev (≤ **0.2%** overall modular; ≤ **2%** monolithic); Monolithic `total_max_marks` == **90 / 90 / 90 / 100**; greedy repeatability = **100%**.

---

### Group D — Final Completion Gate (Dev First, Then Frozen Test Split)

Run all checks on `--split dev` and confirm every row passes **before** running the final report once on `--split test`:

| Gate Check | Target Metric | Verification Command |
|---|---|---|
| Unit & regression tests | **100% pass (`0` fail)** | `./script_checking/bin/pytest tests -q` |
| Rubric & key linter | **`0` errors, `0` key/task/cap warnings** | `./script_checking/bin/python scripts/lint_rubrics.py` |
| Config parity | **`0` mismatches** (`config.py` vs `pipeline_config.yaml`) | One-line `PipelineConfig` diff check |
| Stage 2 vs. 2b tracking | **3 independent rows** (`stage1`, `stage1+2`, `stage1+2+2b`) | `./script_checking/bin/python scripts/evaluate_transcription.py ...` |
| OCR segmentation misses | **≤ `5`** *(currently `7` overall, `0` segmenter misses on dev)* | `./script_checking/bin/python scripts/audit_segmentation.py` |
| Stage 3 & 3b coverage | **`124 / 124`** non-excluded scripts (`21+34+36+33`) | Inspect `outputs/extracted/english/` |
| Stage 3b calibration (LOSO) | `A->GENUINE` **≤ 10%**, ECE **≤ 0.10**, P **≥ 0.85** | `./script_checking/bin/python scripts/evaluate_arbitration.py --labels data/labels/arbitration_labels.csv` |
| Team check resolution | **`0` open** (`chosen_copy` 100% filled) | `./script_checking/bin/python scripts/benchmark_evaluation.py --split dev --team-check ...` |
| Unscored Stage 4 questions | **`0` on dev** (≤ **0.2%** overall) | `benchmark_evaluation.py --split dev` |
| Mode A MAE on `pipeline` (dev) | **≤ `0.50` overall** (`SE_06` Q5 **≤ `0.50`**, `SE_07` Q8 **≤ `0.60`**) | `benchmark_evaluation.py --split dev` |
| Monolithic mode | **`total_max_marks` 90/90/90/100**, `n_scored_with_gt > 0`, `unscored` **≤ 2%** | `benchmark_evaluation.py --eval-dir ... --split dev` |
| Greedy repeatability (10 scripts) | **100%** on both `modular` and `monolithic` | `benchmark_evaluation.py --compare ...` |
| vLLM Stage 4 parity *(if used)* | **≤ `0.05` MAE diff**, **≥ 95% exact match** vs CUDA | Compare ≥ 10 dev scripts |
| **Final Held-Out Test Report** | Run **once** after all dev gates above pass | `./script_checking/bin/python scripts/benchmark_evaluation.py --split test --team-check ...` |
