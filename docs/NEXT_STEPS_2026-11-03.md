# Pipeline review: the GPU steps, unattended (2026-11-03)

**Done 2026-11-04 21:13.** All steps 1–7 finished. The results are in `docs/RESULTS_2026-11-04.md`; its section 8 lists what is left for you and the team.

This replaces `docs/NEXT_STEPS_2026-10-25.md` as the place to restart from. That file still has the results of
2026-10-25 and the reasons for each step.

**The GPU is back (2026-11-03).** Your rule: finish up to step 7 with no human step. The team's decisions (which
copy counts for a question answered twice), the expert marks and other human checks come later, in about two weeks.

---

## 1. What is running

Four tmux sessions, all on the tmux server that has run since 2026-10-19. They run under your user's own process
manager (`user@1000.service`), not inside a Claude session. They keep running if a Claude session ends or you are
logged out of Claude. Don't touch the session `phase3`: it isn't ours.

| tmux session | Script (`outputs/review_2026_10/`) | What it does |
|---|---|---|
| `scans` | `run_remaining.sh` | Step 1: class 8 (28 scripts left: reading, then grading), then the word-list and joiner benchmarks. Started 15:43. |
| `stop_before_grading` | `stop_before_grading.sh` | Creates the STOP file once the last benchmark (`silver_final_no_vocab`) starts, so `run_remaining.sh` ends before its four grading jobs. These now run after the merge, with the final code (your decision). |
| `final` | `run_final.sh` | Waits for `run_remaining.sh` to end, then does steps 2–7 (section 2). Started 16:16. |
| `after_final` | `after_final.sh` | After `run_final.sh` logs `final: done`: reading accuracy vs the Opus text, classes 6/7/8/10, dev / test / all. |
| `vllm_retry` | `run_vllm_retry.sh` | Added 2026-11-04 (section 3). The vLLM speed test, second try, after `after_final.sh`. About 1.5 h. |

**Expected times (rough, from earlier runs):**

| Part | Done by about |
|---|---|
| Class 8 read (~5 h) and graded (~1.5 h) | Tue 3 Nov, 22:30 |
| Benchmarks (~3 h), then `run_remaining.sh` stops | Wed 4 Nov, 01:30 |
| Merge, retrain, tests (minutes), `run_followups.sh` (~6 h) | Wed 4 Nov, 08:00 |
| Every grade set again with the merged code (~12.5 h) | Wed 4 Nov, 20:30 |
| Test pages read and scored (~45 min), CPU scoring | Wed 4 Nov, 21:30 |

If someone else uses the GPU, a job waits until 26 GB is free (vLLM: 30.5 GB). Nothing ever stops other
people's processes.

### Checking progress

From the repo root:

```bash
tail -20 outputs/benchmarks/pages/queue.log     # every job start and end; "final: ..." lines are run_final.sh
tmux ls                                          # scans, stop_before_grading, final, after_final should be listed
nvidia-smi                                       # our jobs show as script_checking/bin/python
```

- `rc=0` on an `end` line means the job finished normally.
- `final: STOPPED: <reason>` means `run_final.sh` stopped itself; the reason says why (section 4).

**Stop after the running job:** `touch outputs/review_2026_10/STOP`. **Stop now:** `tmux kill-session -t final`
(or `-t scans`).

---

## 2. What `run_final.sh` does

1. **Waits** for `run_remaining.sh` to end. It checks that it ended before `eval_se_10`, as planned.
2. **Step 2, merge (CPU):**
   - merges `review-followups` into `gemma` (rehearsed in a scratch copy: no conflicts);
   - retrains the two segmenter models (`scripts/train_header_model.py`, `scripts/train_content_model.py`), so they
     also learn from the class-8 pipeline text;
   - runs all tests (367 pass in the rehearsal);
   - commits the two model files in `configs/segmenter/` (no push).

   It stops if the merge fails, a test fails, or the commit fails.
3. **Step 2, `run_followups.sh` (GPU, ~6 h):**
   - class 8 graded again with the new Q9 key, on the Gemini text and on the scans;
   - the batched Stage 2b line-read benchmark (`batch8`);
   - the vLLM speed test (`vllm_b1`, `vllm_b16`). You allowed `/home/ubuntu/venvs/vllm` and the QAT checkpoint
     on 2026-11-03.

   Its two class-8 re-grades now write into `outputs/final/` (the old file: `run_followups.sh.bak_20261103`).
4. **Steps 3–5 (GPU, ~12.5 h):** every grade set graded again in full with the merged code, into new folders.
   - **Why in full:** re-grading only the changed questions would have saved about 2 GPU hours. This way every
     final grade comes from one code version, and no older grade is overwritten.
   - **What it covers:**
     - the questions answered twice (each copy graded on its own; step 3);
     - the questions whose splitting changed (step 5);
     - the Opus text (step 4).

   | Folder (`outputs/final/<text>/english/se_XX_q1`) | Text that Gemma grades | Classes |
   |---|---|---|
   | `review` | Gemini text (6/7/8); hand-checked + Opus text (10) | 6, 7, 8, 10 |
   | `pipeline` | the pipeline's own reading: the scans (6/7/8), the Oct-13 pipeline text (10, dev scripts) | 6, 7, 8, 10 |
   | `opus_text` | Opus text (step 4) | 6, 7, 8 |
   | `repeat` | same as `review`, 10 scripts graded a second time (repeatability) | 10 |

   These replace the four jobs that were at the end of `run_remaining.sh`:

   | Old job | Now |
   |---|---|
   | `eval_se_10` | `final_review_se_10` |
   | `eval_repeat` | `final_repeat_se_10` |
   | `eval_se_07_map` | `final_review_se_07` |
   | `eval_pipeline_text` | `final_pipe_se_10` |
5. **Step 7:**
   - reads the held-out class-10 test pages once (`bench_pages.py --tag final_test`; scripts 0032 and 0033 are
     read in full for the first time);
   - then scores on the CPU, into `outputs/final/scores/`:

   | Command | Output |
   |---|---|
   | `team_check.py` per folder | `outputs/team_check/final_<text>.csv`: `chosen_copy` is empty until the team decides |
   | `benchmark_evaluation.py`, dev split, then test split | `review` vs the Oct-12 grades; `pipeline` vs `review`; `opus_text` vs `review`; `repeat` vs `review` |
   | `after_final.sh` | `outputs/final/scores/cer/cer_vs_opus.md` |

Questions answered twice are left out of every number until the team fills in `chosen_copy`. Then re-run the
`benchmark_evaluation.py` commands with `--team-check outputs/team_check/final_<text>.csv` (CPU, minutes, no new
grading).

**Left for later (human):**
- the team's choice of copy;
- the expert check of writing answers: you and your teammates decide the rule;
- a hand-check of the Opus text: skipped for now, so reading accuracy for classes 6/7/8 is reported "vs the Opus
  reference".

The written results (the last part of step 7) need a Claude session. If my session has ended, start a new one and
say "write up the step 7 results from docs/NEXT_STEPS_2026-11-03.md". All the numbers are on disk by then.

---

## 3. Decisions and changes on 2026-11-03

- **The vLLM speed test stays in step 2.** You allowed `/home/ubuntu/venvs/vllm` and
  `/mnt/models/google/gemma-4-31B-it-qat-w4a16-ct`.
- **The four grading jobs moved after the merge** (section 2, step 4).
- **Stricter rewrite check: committed on `review-followups` as `b3718c8`** (you approved the diff).
  - A header on a new page for the question just before it now starts a new copy, so a rewrite straight after
    the first copy goes to the team check too.
  - Over the Opus, pipeline and Gemini texts of all four classes, the flags go from 23 to 36:

    | New flags | Count | Cases |
    |---|---|---|
    | real rewrites | 3 | SE_07_Q1_0013 Q10, SE_08_Q1_0020 Q4, SE_08_Q1_0027 Q7 |
    | look real, not checked on the scan | 3 | Gemini SE_06_Q1_0008 Q10, pipeline SE_07_Q1_0028 Q5, pipeline SE_10_Q1_0004 Q4 |
    | false alarms | 7 | mostly a continuation with the header written again, or a wrong number |

  - A false alarm loses no marks: until the team decides, the question is left out of the numbers and the
    script's total is a range. The joined answer text is unchanged.
- **The segmenter fix and the team check** come in with the merge, as approved on 2026-10-25.
- **Hand-check of Opus pages:** skipped.
- **Expert marks for writing:** you and your teammates decide the rule later. Claude defines no rule and builds no
  list.
- **Word list:** both benchmark numbers are reported. Nothing is read again (that would take about 27 h), so the
  choice only affects future runs.
- **vLLM speed test, first try failed (2026-11-04 06:43):**
  - At start-up, vLLM's FlashInfer sampler compiles a CUDA kernel, and this PC has no `nvcc`. `/usr/local/cuda` points to
    `/mnt/models/script_checking/cuda-toolkit/`, which no longer exists. That link is system-wide, so I left it alone.
  - `run_followups.sh` went on as designed, and the grading started at 07:02.
  - Second try: `run_vllm_retry.sh` (tmux `vllm_retry`) sets `VLLM_USE_FLASHINFER_SAMPLER=0`, so vLLM uses its own
    PyTorch sampler, which needs no compile step. Attention already runs on Triton. No repo code changes. It starts
    only after the `after_final:` line, so it never shares the GPU with the grading. It has not been tried on the
    GPU yet; if it fails, the reason is in `outputs/benchmarks/pages/vllm_server_retry.log`.
- **Test split seen once early:** a check of the CER script on 2026-11-03 printed the test-split rows (CER vs Opus
  as on 2026-10-25: class-10 test pages Stage 1+2 6.32% micro). Nothing was tuned or decided on them.

---

## 4. If something goes wrong

| What you see in `queue.log` | What to do |
|---|---|
| `final: STOPPED: run_remaining.sh did not end before eval_se_10 as planned` | Look at the last `scans` lines. If class 8 or the benchmarks failed, re-run `run_remaining.sh` in tmux `scans` (finished parts are skipped), then start `run_final.sh` again. |
| `final: STOPPED: merge failed` / `tests fail` / `commit ... failed` | Logs: `outputs/benchmarks/pages/final_merge.log`, `final_pytest.log`, `final_train_*.log`. Fix, then start `run_final.sh` again. |
| `end <job> rc=1` | That job failed; the runner goes on with the next one. Its log is `outputs/benchmarks/pages/<job>.log`. Run `run_final.sh` again after fixing: graded scripts are skipped. |
| a `tmux` session is gone with no `done` line | The PC restarted or the session was killed. Start `tmux new -d -s final outputs/review_2026_10/run_final.sh` again: the merge and `run_followups.sh` have markers (`outputs/review_2026_10/final_*_done`), and graded scripts are skipped. |

**Restart commands (from the repo root):**

```bash
tmux new -d -s final outputs/review_2026_10/run_final.sh
tmux new -d -s after_final outputs/review_2026_10/after_final.sh
tmux new -d -s vllm_retry outputs/review_2026_10/run_vllm_retry.sh
```
