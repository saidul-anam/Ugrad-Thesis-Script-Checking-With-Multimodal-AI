# How the pipeline works: a complete walkthrough

*Written on 2026-11-30 from the code at commit `8871ed9` (branch `gemma`). The results quoted here come from
`docs/RESULTS_2026-11-04.md`. If the code changes, the parts most likely to go out of date are section G.1 (the switches)
and section F.5 (the results).*

This guide explains the whole system in plain language, from a scanned PDF to a marked report. It is long on purpose.
You don't have to read it in one go:

- **If you have 10 minutes:** read Part A (the big picture).
- **If you want to run something:** Part E has the commands.
- **If a mark looks wrong:** section G.3 says where to look.
- **If you need the details of one stage:** Parts C and D go through every stage in order, with real examples.

---

## Contents

- [A. The big picture](#a-the-big-picture)
- [B. The inputs and where everything lives](#b-the-inputs-and-where-everything-lives)
- [C. Part 1: reading a script (extraction)](#c-part-1-reading-a-script-extraction)
- [D. Part 2: grading (Stage 4)](#d-part-2-grading-stage-4)
- [E. How to run it](#e-how-to-run-it)
- [F. How it is measured, where it stands, what is left](#f-how-it-is-measured-where-it-stands-what-is-left)
- [G. Reference: switches, file map, troubleshooting, older docs](#g-reference)

---

## A. The big picture

### A.1 In one paragraph

A student writes an English exam on paper. A teacher marks it with a red pen. The booklet is scanned into a PDF. The
pipeline then does four things:

1. it **reads** the handwriting and turns it into text;
2. it **cuts** that text into one answer per question;
3. it **grades** each answer against the question paper, the rubric and the answer key;
4. it **writes a report** with the marks and the reasons.

The teacher's marks are never shown to the AI. They are used only at the end, to compare the AI's marks with the
teacher's.

The AI that reads and grades is **Gemma 4 31B IT**. It is a *vision-language model*: it can look at an image and write
text about it. It runs on the lab PC's GPU (an RTX 5090 with 32 GB of memory), compressed to 4 bits so that it fits.

### A.2 The whole system in one picture

```
 Question paper PDF ────────────► scripts/extract_questions.py ──► outputs/questions/english/SE_10_Q1.json
                                                                          │ (question numbers, texts, marks)
 Student script PDF                                                       │
 data/raw_pdfs/english/se_10_q1/SE_10_Q1_0001.pdf                         │
        │                                                                 │
        ▼                                                                 ▼
 ┌──────────────────── PART 1: READING  (scripts/extract_scripts.py) ────────────────────────┐
 │ Step 0     clean_pdf.py removes the red ink and the ink soaked through from the back      │
 │ For every page:                                                                           │
 │   Stage 0.5  OpenCV looks for cross-out strokes (no AI; gives hints)                      │
 │   Stage 1    Gemma reads the page word for word, mistakes included    ──► raw text        │
 │   Stage 2    Gemma checks its own reading against the image; small patches ──► fixed text │
 │   Stage 2b   Gemma re-reads every line on its own; fixes what is crossed out              │
 │   ...the page is saved as a checkpoint (a stopped run resumes here)                       │
 │ For the whole script:                                                                     │
 │   Segmenter  cuts the text into one answer per question                                   │
 │   Stage 3/3b (optional, off in the 2026 runs) lists language errors                       │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
        │   outputs/extracted/english/se_10_q1/SE_10_Q1_0001/
        ▼
 ┌──────────────────── PART 2: GRADING  (scripts/evaluate_scripts.py) ───────────────────────┐
 │   Segmenter again (so a segmenter fix never needs the pages read again)                   │
 │   For every question, the rubric picks a mode:                                            │
 │     Mode A  objective items  (Gemma copies out the answers; code checks the answer key)   │
 │     Mode B  short answers    (Gemma marks each part on a fixed scale; code adds up)       │
 │     Mode C  writing          (Gemma marks each criterion; code adds up, caps, bands)      │
 │   Total, report, and a comparison with the teacher's marks                                │
 └───────────────────────────────────────────────────────────────────────────────────────────┘
        │   outputs/evaluated/english/se_10_q1/SE_10_Q1_0001/evaluation_report.md
        ▼
   scripts/benchmark_evaluation.py compares many scripts with the teachers (MAE per mode, dev/test)
```

Reading is slow: about 41 seconds per page, so roughly 14 minutes for a 20-page booklet. Grading is fast, about 3
minutes per script. That is why they are two separate commands: you read once and can grade many times.

### A.3 The ideas behind the design

These ideas explain most of the choices you will see in the code.

1. **Keep the student's mistakes.** The reading must copy exactly what the student wrote, spelling mistakes included.
   AI models like to "fix" text without saying so (this is called *silent autocorrection*). If the reading turns
   "becaus" into "because", the student is graded on something they didn't write. Much of Stages 1, 2 and 2b exists
   to stop this.
2. **The model judges; the code scores.** During grading Gemma only answers small questions such as "what did the
   student write for item (c)?" or "how many marks out of 4 for organisation?". Python code checks the answer key,
   adds the marks, rounds to half marks and applies the caps. So totals always add up, and the same text always gets
   the same mark.
3. **Learned or measured signals, not hand-written rules.** For example, the segmenter's header reader and content
   model are trained on transcripts, not written as word lists. The hand-set "calibration gates" from the rubric guide
   are switched off by default. Old text-pattern rules that rewrote transcripts are kept only as switches for
   ablations, because they made reading worse.
4. **Teacher marks stay out of the AI's input.** They are only compared with the AI's marks afterwards.
5. **Test data is used once.** The test scripts are never used to make decisions; they are scored at the end.

### A.4 Words you will see

| Word | What it means here |
|---|---|
| **Script** | One student's answer booklet, i.e. one PDF. Its ID looks like `SE_10_Q1_0001`: `SE` = English (`SB` = Bangla), `10` = class 10, `Q1` = question paper 1, `0001` = the student's number. |
| **Paper** | The question paper. Its ID is the script ID without the student number: `SE_10_Q1`. |
| **Transcript** | The text the pipeline reads from the handwriting. Pages are joined with a line `--- Page Break ---`. |
| **Markup tags** | Special marks inside a transcript: `[struck: text]` = the student crossed this out; `[unclear: a \| b]` = it could be read either way; `[illegible]` = unreadable; `word[truncated]` = cut off at the edge of the scan. |
| **Gemma, VLM, engine** | Gemma is the AI model. *Engine* is the code that runs it: on the GPU directly, through a server (vLLM / LM Studio), or a fake "mock" engine for tests. |
| **Prompt** | The instructions and text sent to Gemma for one call. Prompts live in `src/prompts/` and in `src/pipeline/stage4_modes.py`. |
| **Greedy decoding** | Temperature 0: the model always picks its most likely next word, so the same input gives the same output. |
| **Checkpoint** | A saved file per page (`checkpoints/page_N.json`). A stopped run loads these instead of reading the page again. |
| **Segment, aligned answer** | One question's answer, cut out of the whole transcript by the segmenter. |
| **Rubric** | A YAML file per class (`configs/rubrics/`) that says, for each question, its type, its marks and how to mark it. |
| **Answer key** | A YAML file per paper (`configs/answer_keys/`) with the correct or accepted answers. |
| **Mode A / B / C** | The three ways of grading a question (section D.3–D.5): objective items / short answers / writing. |
| **Teacher marks** | The marks the classroom teacher gave, typed into a CSV per paper. Also called *GT* (ground truth) in older code and reports, although for writing they are not treated as the truth (section F.3). |
| **Dev / test** | Scripts used while building and tuning (dev) and scripts kept aside for the final honest score (test). |
| **CER / WER** | Character / word error rate: how far the pipeline's text is from a checked reference text (section F.1). |
| **MAE** | Mean absolute error: the average difference in marks between the AI and the teacher, per question (section F.2). |
| **Opus text, Gemini text** | Transcripts made outside the pipeline by other AI models (Claude Opus 5.5, Gemini). Used as references and for comparisons. |

---

## B. The inputs and where everything lives

### B.1 Folders

| Folder | What is in it | In git? |
|---|---|---|
| `src/` | All pipeline code: `engine/` (running Gemma), `pipeline/` (the stages), `prompts/` (prompt texts), `utils/` (helpers), `core/` (config and data shapes). | yes |
| `scripts/` | Command-line tools: reading, grading, benchmarks, training the segmenter models, data set-up. | yes |
| `configs/` | `pipeline_config.yaml` (the switches), `rubrics/`, `answer_keys/`, `penalties/`, `segmenter/` (the two learned models), `splits/eval_split.csv`. | yes |
| `tests/` | Unit tests (`pytest`; 367 pass as of 2026-11-04). | yes |
| `docs/` | Results, reviews, guides. How-to guides are in `docs/guides/`. | yes |
| `clean_pdf.py` | The PDF cleaner (step 0). It must stay in the repo root: the pipeline calls it by this name. | yes |
| `data/` | Scans, cleaned PDFs, page images, question papers, teacher marks, reference transcripts. | **no** |
| `data_without_pipeline/` | Transcripts made outside the pipeline, stored in the pipeline's own folder format so they can be graded. | **no** |
| `outputs/` | Everything the pipeline writes: readings, grades, benchmarks, final results. | **no** |
| `archive/` | Old files kept instead of deleted (see `archive/README.md`). | partly |

Because `data/` and `outputs/` are not in git, a fresh clone has the code but none of the scans or results.

### B.2 The question paper

- **Where:** `data/questions/english/SE_10_Q1.pdf`. Some papers only have a text copy, for example
  `data/questions/english/SE_07_Q1.txt`.
- **Turned into JSON by:** `scripts/extract_questions.py`. A digital PDF is read directly (no AI); a scanned one needs
  `--vlm`, which makes Gemma read it. The result is `outputs/questions/english/SE_10_Q1.json` plus a readable `.md`.
  Not every JSON came from this script: `SE_08_Q1.json` names the `.txt` copy as its source, and `SE_06_Q1.json` and
  `SE_07_Q1.json` name no source. Keep these files; they are not in git.
- **What the JSON holds:** the paper's full text, the total marks (100 for class 10), and one entry per question:

  ```json
  {"q_no": "1", "title": "MCQ (Reading Comprehension)", "marks": 7.0, "task_type": "MCQ",
   "instructions": "Choose the best answer from the given alternatives (a to g)."}
  ```

- **What it is used for:**
  - *reading:* the paper's words (up to 250 in Stage 1, 200 in Stage 2) are given to Gemma as a reading aid, and the
    question list helps it read question numbers in headers;
  - *cutting into answers:* the list of valid question numbers, in order;
  - *grading:* the question text that goes into every grading prompt, and each question's maximum mark.
- **Matching:** automatic from the script ID (`SE_10_Q1_0001` → `SE_10_Q1`). You can override it with `--question`.

### B.3 The student scripts

- **Where:** one folder per paper, `data/raw_pdfs/english/<paper>/<script>.pdf`, for example
  `data/raw_pdfs/english/se_10_q1/SE_10_Q1_0001.pdf`. The class 6/7/8 folders are written in capitals
  (`data/raw_pdfs/english/SE_06_Q1/`); both work.
- **Download:** `scripts/download_drive_pdfs.py` fetches from the Google Drive folder in `.env` and skips files that are
  already on disk. Reading never contacts Google Drive unless you add `--sync-drive`.
- **What is on the PC now:**

  | Paper | Class | Scripts | Pages |
  |---|---|---|---|
  | `SE_06_Q1` | 6 | 22 (0004 is a 2nd Paper scan and is left out) | 303 |
  | `SE_07_Q1` | 7 | 35 (+ 0000, which has no text) | 518 |
  | `SE_08_Q1` | 8 | 36 | 579 |
  | `SE_10_Q1` | 10 | 33 | 596 |
  | `SE_11_Q1` | 11 | a few (the very first development set) | — |

### B.4 Teacher marks

- **Where:** `data/ground_truth/transcripts/teacher_marks/SE_10_Q1_teacher_marks.csv`, one row per student and one
  column per question:

  ```
  student_id,Q1,Q2,Q3,Q4,Q5,Q6,Q7,Q8,Q9,Q10,Q11,total_marks
  SE_10_Q1_0001,7,10,4,5,7,5,8,9,9,7.5,8,79.5
  ```

- **Used for:** comparison only. Grading loads them after the AI has given its marks, to fill the "Teacher" column of
  the report and to compute the MAE. They never go into a prompt.
- Older code calls this file "ground truth" (GT), and there is also a stage (0b) that can read marks from the red ink.
  The CSVs are what is used now (section C.6).

### B.5 Rubric, answer key and penalty profile

Each paper has three files, and Stage 4 finds them by itself from the paper ID (`src/utils/rubric_resolver.py`):

| File | Example | What it says |
|---|---|---|
| Rubric (one per class) | `configs/rubrics/english_class10_ssc.yaml` | For each question: task type, mode (A/B/C), marks and breakdown ("1 x 7 = 7"). Mode B: the marking scale. Mode C: the criteria and their ceilings, the bands, the hard caps. General marking rules. |
| Answer key (one per paper) | `configs/answer_keys/SE_10_Q1.yaml` | Mode A: the accepted answers for every item; for a rearrangement task, the right order and how to score it. Mode B: reference answers. |
| Penalty profile (one per class) | `configs/penalties/english_class10.yaml` | Deductions per language error (spelling 0.25, grammar 0.5, …) and a cap per question type. Only used for Mode B, and only when Stage 3 errors exist. |

**Example: how the class-10 rubric sorts the questions**

| Mode | Questions | Task types |
|---|---|---|
| A (items, right/wrong) | 1, 3, 4, 6, 7 | MCQ, gap filling, table completion, sentence matching, rearrangement |
| B (points on a scale) | 2, 8, 9 | comprehension questions, poem questions, story questions |
| C (writing, bands) | 5, 10, 11 | summary, story, dialogue |

**Example: one item of the class-10 answer key** (Q3, gap filling, item a):

```yaml
- label: a
  accepted: ["dreamt", "dreamed", "wanted", "wished", "desired", "struggled for"]
  canonical: "dreamt"
```

**Two safety checks:**

- `scripts/lint_rubrics.py` checks that the paper, rubric, key and penalty profile agree (marks add up, every Mode A
  question has a key, band tables have no gaps, …). Run it after editing any of them.
- Stage 4 refuses to grade if the rubric doesn't fit the paper. It stops with an error instead of grading with the
  wrong rubric.

### B.6 The dev/test split

`configs/splits/eval_split.csv` puts each script into `dev`, `test` or `excluded`, per paper, with a fixed random seed
(`scripts/make_eval_split.py`). A student is never split across both.

| Paper | Dev | Test |
|---|---|---|
| SE_06_Q1 | 15 | 6 (+1 excluded) |
| SE_07_Q1 | 24 | 10 |
| SE_08_Q1 | 25 | 11 |
| SE_10_Q1 | 23 | 10 |
| SE_11_Q1 | 3 | 1 |

There is a second, separate test set for **reading accuracy**: 20 hand-checked pages from class-10 scripts 0029–0033.
They are not the same scripts as the grading test set (class 10: 0005–0009, 0011–0013, 0017, 0024).

### B.7 Reference transcripts (for measuring the reading)

| Folder (under `data/ground_truth/transcripts/`) | What |
|---|---|
| `english_se_10_q1/` | 56 hand-checked class-10 dev pages (one `page_N.txt` per page) |
| `english_se_10_q1_test/` | 20 hand-checked class-10 test pages (scripts 0029–0033) |
| `english_SE_11_Q1/` | the class-11 pages from the first development round (frozen) |
| `SE_0X_Q1_extraction_opus_5.5/` | Opus 5.5 transcripts of whole scripts (classes 6, 7, 8, 10). For class 10, the hand-checked pages were pasted in. Not hand-checked otherwise, so numbers against them are "vs the Opus reference". |

`data_without_pipeline/english/se_XX_q1/` holds outside transcripts turned into the pipeline's folder format by
`scripts/setup_data_without_pipeline.py`: Gemini text for classes 6/7/8, and the Opus + hand-checked text for class 10.
Stage 4 can grade these exactly like the pipeline's own readings. That is how the reading's effect on grades was
measured (section F.4).

---

## C. Part 1: reading a script (extraction)

**Command:** `scripts/extract_scripts.py`. **Main code:** `ScriptCheckingPipeline.extract_script` in
`src/pipeline/orchestrator.py`.

The reading works one page at a time (steps C.0–C.7), then on the whole script (C.8–C.11). Each step below explains
what it does, why it is there, and what it saves.

### C.0 Opening and cleaning the PDF (`clean_pdf.py`)

**What happens:** the orchestrator first looks for a cleaned copy, `data/cleaned_pdfs/english/SE_10_Q1_0001.pdf`. If
there is none, it runs `clean_pdf.py` on the raw PDF to make one. Then it turns every page into an image at 200 dpi,
saved as `data/samples/SE_10_Q1_0001/SE_10_Q1_0001_page_01.png`, and so on.

**What the cleaner does** (no AI, only image processing):

1. **Red ink.** It measures the teacher's pen colour for each PDF (crimson, pink, orange…; blue is never treated as
   red), finds red pixels, and paints them over with the surrounding paper colour. Faint pink, which is red soaked
   through from the back of the sheet, is set to paper colour too.
2. **Ink soaked through from the back.** Pages next to each other are the front and back of one sheet. The cleaner
   lines each page up with the mirror image of its neighbour, finds where the back's writing shows through, and
   lightens only the light marks in that area. Dark ink, blue ink and ruled lines are kept.
3. Everything outside those masks is left untouched. The page is saved with the scan's own JPEG settings, so quality
   and file size stay the same.

**Why:** red ticks and numbers over the writing confuse the reading (a tick can come out as "ed t."), and show-through
from the back adds ghost words.

**Consequence:** when the cleaned PDF is used, there is no red ink left, so Stage 0 (red-ink detection) and Stage 0b
(reading the teacher's marks) are skipped automatically. Every 2026 run used cleaned PDFs.

You can also run the cleaner by hand: `python clean_pdf.py input.pdf -o out.pdf` (add `--qa folder/` to get
before/after pictures).

### C.1 Stage 0: red-ink detector (only for an uncleaned PDF)

**Code:** `src/pipeline/stage0_red_ink_detector.py`. No AI.

It counts red pixels (by colour), separately for the left 18% of the page (the margin, where teachers write marks) and
the rest (the body, where they put ticks). With 800 or more red pixels in the margin, the page "may have marks", and
Stage 0b reads them. It can also paint over ticks in the body (inpainting), but that is off by default. Since the PDFs
are cleaned first, this stage is normally skipped.

### C.2 Stage 0.5: finding cross-out strokes

**Code:** `src/pipeline/stage0_strikethrough_detector.py`. No AI, about 15 ms per page.

**What it does:** it looks for straight pen strokes, horizontal or slanted, that run through the writing. It ignores the
notebook's printed lines (lines longer than about 82% of the page width) and underlines. It reports:

- *regions*: one stroke through a word or a few words;
- *blocks*: several lines crossed out together, or a big X.

**What the result is used for:** it is only a hint.

- Stage 1's prompt gets lines like "multi-line crossed-out block at vertical ~40%–55%".
- It is one of the things that make Stage 2 check a page.
- Stage 2b uses it as a tie-breaker (C.5).

It never changes the text by itself.

### C.3 Stage 1: reading the page word for word

**Code:** `src/pipeline/stage1_transcriber.py`, `src/pipeline/band_tiler.py`; prompt in `src/prompts/stage1_verbatim.py`.

**What Gemma is told:** copy exactly what is written, character by character; never correct spelling or grammar; never
add missing words; tag cross-outs as `[struck: ...]`, doubtful words as `[unclear: a | b]`, unreadable words as
`[illegible]`, and words cut at the edge as `[truncated]`; ignore red teacher marks and faint ink from the back of the
page; keep the student's line breaks; output only the text, with no comments. The prompt also includes:

- the question paper's words and numbers, as a reading aid (switch `prompt_question_vocab`, section F.5);
- the list of questions with their titles, to help read question numbers in headers;
- the cross-out hints from Stage 0.5 (only the confident ones).

**Bands:** a page rendered at 200 dpi is about 2,340 pixels tall. Shrinking it to fit the model would blur thin pen
strokes. So any page taller than 1,350 pixels is cut into 2–4 horizontal strips (*bands*) of about 950 pixels, each
overlapping the next by about a quarter. Each band is read separately at full resolution. A normal page gives 3 bands,
so 3 model calls.

**Stitching the bands back together** (`stitch_band_transcripts`): the overlap is read twice, once at the bottom of one
band and once at the top of the next, and the line at a band's edge is usually cut in half. The stitcher joins two
bands at the **longest run of identical words** in the overlap. The text before that run comes from the upper band and
the text after it from the lower band, so the half-cut lines fall away. If no shared run is found, it drops edge lines
that hold only `[truncated]` and joins the bands by line similarity. This "hybrid" stitcher lowered Stage 1 CER on the
dev pages from 6.07% to 5.20%.

**Clean-up** (`sanitize_and_normalize_stage1_output`): models sometimes misbehave in predictable ways, and this step
removes:

- HTML tags and LaTeX arrows;
- remarks such as "The image provided is too faint…";
- the same line repeated over and over (a known failure on ruled pages);
- long runs of `[illegible]` (at most 15 per page);
- empty `[struck: ]` tags, and nested ones like `[struck: [struck: x]]`.

**Saves:** the page's raw transcript and counts (words, illegible, unclear, struck), plus each band's own text so the
stitching can be checked offline.

**Real example** (SE_08_Q1_0001, page 1, after all reading stages). The student first wrote "iii." and crossed it out:

```
Answer to the question number-01
ⓐ iv. the practice of keeping ourselves clean
ⓑ ii. next to godliness
...
ⓖ [struck: iii.] iv. wash our hands
```

### C.4 Stage 2: checking the reading with small patches

**Code:** `src/pipeline/stage2_verifier.py`; prompt in `src/prompts/stage2_verification.py`.

**Step 1, no AI (pre-analysis).** The code scans the Stage 1 text for things worth a second look:

- words not in the dictionary or the question paper;
- likely reading glitches (odd letter joins);
- strokes Stage 0.5 saw where Stage 1 has no `[struck:]` tag;
- words split in two ("be cause");
- `[unclear:]` and `[illegible]` tags.

These go into the prompt as "anomalies to inspect". (A page with none of them could skip Stage 2, but handwritten pages
always have some, so in practice every page is checked.)

**Step 2, Gemma.** Gemma sees the page image and the Stage 1 text. It does **not** write the page again. It returns a
short list of **patches** in JSON:

```json
{"patch_type": "strikethrough", "stage1_target": "the the", "replacement": "[struck: the] the",
 "reason": "first 'the' is crossed out", "context_anchor": "and the the river"}
```

It is told to work in three directions:

- **A. Undo silent autocorrection:** if Stage 1 "fixed" a real student misspelling, put the misspelling back.
- **B. Fix reading glitches:** wrongly joined letters, misread digits, missing `[struck:]` tags, words cut at the edge.
- **C. Never touch real student errors.**

**Step 3, the code applies the patches.** At most 20 patches per page. A patch is used only if its `stage1_target` is
really in the text, and it is applied at the place its `context_anchor` points to. Each patch changes only its own
words of the Stage 1 text, so the page as a whole can't drift. `[struck:]` tags that Stage 1 found are never lost.

**Hand-written patch filters were switched off.** An older version had many (protect common words, at most 3 new
cross-outs per page, keyword checks on the reason, …). On the dev pages they blocked good and bad patches equally
often and raised the error rate. They are still in the code behind `legacy_text_rules` for ablations.

**How much it helps:** on the hand-checked dev pages Stage 2's edits help 57% of the time and hurt 36% of the time.
Against the Opus reference it lowers CER in every class (for example class 6: 8.84% → 7.75%). On the 20 class-10
test pages it didn't help (6.96% → 7.11%).

### C.5 Stage 2b: re-checking crossed-out words line by line

**Code:** `src/pipeline/line_reconciler.py`; prompts in `src/prompts/line_reconciliation.py`.

**Why it exists:** a whole-page reading often misses a thin line through a word. A crop of a single line shows the
strokes larger, but has no context, so it garbles names and loses words at the edges. The two readings make different
mistakes, so comparing them catches errors.

**How it works:**

1. It finds the text lines on the page by looking at which pixel rows have ink (a *projection profile*).
2. Gemma reads each line crop on its own (one call per line; `line_read_batch_size` can send 8 at a time).
3. It matches the page reading's lines to the crop readings (an alignment by text similarity).
4. It looks for places where the two readings have **the same words but disagree on whether they are crossed out**.
   It does not take the crop's spelling: the letters stay as in the page reading.
5. For each disagreement it shows Gemma the line crop and both versions of the line and asks which one matches the
   ink, **twice, with the order of the two versions swapped**.
6. The crop's version is used only if **both answers choose it**, or if one does and Stage 0.5 saw a stroke on that
   line.

Asking twice in swapped order removes the model's habit of preferring whichever option comes first. No rule here knows
any particular word or letter.

**Saves:** `checkpoints/page_N.reconcile.json` (the text before and after, the line boxes, the crop readings and every
decision).

**How much it helps:** 84% of its changes are right on the hand-checked pages (68% against the Opus reference). It
costs about 11.6 s per page; batches of 8 cut that to 8 s with the same text.

`--fast` skips both Stage 2 and Stage 2b.

### C.6 Stage 0b: teacher marks from the red ink (not used in the 2026 runs)

**Code:** `src/pipeline/stage0b_teacher_marks.py`.

On an uncleaned page with red ink in the margin, Gemma reads the numbers the teacher wrote. They are matched to
questions by where they sit on the page, and duplicates are merged across pages
(`stage0b_teacher_marks.json`). This never affects grading. In the 2026 runs it was off: the PDFs were cleaned, and
`--no-teacher-marks` was passed. The teacher marks come from the CSV files instead (B.4).
`scripts/extract_teacher_marks.py` can run this stage on its own.

### C.7 The page checkpoint

After the stages above, the page is written to `checkpoints/page_N.json`: the Stage 1 text, the Stage 2/2b text, the
patches, token counts and time per stage.

- **If a run stops** (power cut, out of memory, you stopped it): run the same command again. Pages with a checkpoint
  are loaded in a moment; only the missing pages are read.
- **To read a page again** (for example after changing a reading stage): add `--force-extract`.
- Scripts that already have a finished `extraction_result.json` are skipped by default.

### C.8 Joining the pages

Once every page is done, the page texts are joined with `--- Page Break ---`.

The **writer profile** (`src/pipeline/allograph_calibrator.py`, saved as `writer_profile.json`) notes which letter
pairs this writer seems to confuse, learned from their own script. It is only a hint for Stage 3b. It never changes the
text: the project calls this rule *surface immutability* ("the text, once read, is not rewritten by later stages").

### C.9 The segmenter: one answer per question

**Code:** `src/pipeline/answer_segmenter.py`, with two learned models in `src/pipeline/header_model.py` and
`src/pipeline/content_model.py` (stored in `configs/segmenter/*.json`).

This is the most important step after reading: if an answer is filed under the wrong question, it gets graded against
the wrong question.

**Why it's hard.** Students write question headers in many ways:

- "Ans to the Q No. 5", "5 NO.Q.Ans", "Answer to the question number-01", "(8)", "Ans. to the quies no: 8", a circled ⑥;
- headers the reading got slightly wrong ("QS NO 3" read as "QS.NO 9");
- answers that run over several pages, answers out of order, and questions answered twice.

**What it does, step by step** (`_segment_pages`):

1. **Normalise header spellings.** A list of patterns rewrites the common forms to one standard form: "2 NO.Q.Ans"
   becomes "Ans to the Q No. 2".
2. **Learned header reader** (`header_model.py`). Some headers have forms the patterns don't know. A small trained
   model reads each line that contains a question number and decides whether it is a header. It looks at two things:
   - the line's *shape*: its letters, length and where the number sits;
   - its *place*: whether the number is the next question, what came before the line, and so on.

   It only adds headers, and only for questions that have no header anywhere else in the script.
3. **Split each page at the header lines** into sections.
4. **Reading-order pass** (`_assign_sections`). Going through the pages in order:
   - a section with a header goes to the question the header names;
   - a section without a header continues the question before it.
5. **Content check** (`content_model.py`). For each question, a model learned from other students' answers to the
   same paper knows what that answer usually contains (words, numbers, symbols like `+` in matching tasks). If a
   section's content clearly belongs to a different question than its header says, and the situation makes a wrong
   header likely, the section is filed under the question its content fits (event `header_remap` or
   `content_switch`). The model's numbers are fitted on data, not set by hand.
6. **Delayed headers.** Lines that come before a header on a page, and belong to the previous answer, are moved there.
7. **Inner headers.** If a question is missing but its header sits inside another answer, that part is split out.
8. **Gap filling.** If a question is still missing, it takes the piece of text that fits it clearly better than the
   question it is filed under. The evidence comes from the answer key's items, the paper's words and the layout. A
   question is never emptied this way.
9. **Questions answered twice.** If a question shows up in two separate places, each opened by its own header (for
   example, a first try crossed out with one big stroke the reading missed, and a rewrite), the copies are kept apart.
   Stage 4 grades each copy, and the team decides which one counts (D.6).

**What it saves:**

- the list of answers, in `extraction_result.json` → `metadata.aligned_answers` (question number, text, pages,
  copies);
- `segmentation.json`: every part with its *source* (why it was filed there), every event (remaps, gap fills, …),
  the missing questions and the repeated ones.

**Real example** (part of `segmentation.json` for SE_08_Q1_0001):

```json
{"q": "2", "page": 2, "source": "explicit",     "words": 6,  "head": "Ans to the Q No. 02"},
{"q": "2", "page": 2, "source": "continuation", "words": 11, "head": "(a)\nThe word hygine means..."},
{"q": "2", "page": 3, "source": "continuation", "words": 27, "head": "(d)\n\nHyglne is thought next..."},
{"q": "3", "page": 4, "source": "explicit",     "words": 16, "head": "Ans to the Q No. 3\n\n(a) quilt..."}
```

*explicit* = the student's header named the question; *continuation* = no header, so it continues the previous
question.

**The two learned models** are trained with `scripts/train_header_model.py` and `scripts/train_content_model.py`. They
use only dev scripts of classes 6, 7, 8 and 10 (Opus, pipeline and Gemini text), never test scripts. They were last
retrained on 2026-11-04 (commit `913e01f`). Retrain them after big changes to the segmenter or after adding a new
class.

**No AI here by default.** The switch `segmentation_llm_recovery` (off) would let Gemma place boundaries too. With it
off, cutting the same transcript always gives the same answers.

**Known weak spot:** a misread question number in a header (3 read as 9, 12 read as "R") can still file an answer in
the wrong place. The number of questions where no answer was found but the teacher gave marks is in section F.5.

### C.10 Stage 3: language errors (optional; switched off in the 2026 runs)

**Code:** `src/pipeline/stage3_error_analyzer.py`; prompt in `src/prompts/stage3_errors.py`.

For each answer, a text-only Gemma call lists spelling, grammar and syntax errors with a suggested correction.

- Punctuation is never counted.
- Mode A (objective) questions and answers under 3 words are skipped.
- Answers over 350 words are checked in pieces of about 300 words.
- For objective-type answers only spelling errors are kept.
- A filter drops "errors" that aren't really in the text.

The errors are used in two places: the Mode C prompt (as "confirmed linguistic errors" for the language criterion)
and the Mode B penalties.

**Important:** since 2026-10-17 the evaluation runs did not use Stage 3. The reading of the scans ran through
`outputs/review_2026_10/scratchpad_backup/extract_noS3.py`, which makes Stage 3 return nothing, and the imported
Gemini/Opus texts have no errors either. So every grade set differs only in the text, which makes comparisons fair.
Stage 3's effect on the marks has never been measured. See F.6 for a side effect.

*Repeatability:* a September note said Stage 3 gives different lists on different runs. With the current settings
(temperature 0, thinking off) a re-run on 5 class-10 dev scripts on 2026-10-17 gave identical errors on 29 of 29
questions (`docs/PIPELINE_REVIEW_2026-10.md`, "Post-reading stages").

### C.11 Stage 3b: benefit of the doubt for handwriting (optional; off in the 2026 runs)

**Code:** `src/pipeline/arbitration/` (`gate.py` and helpers).

For each Stage 3 error that differs from the right word by at most 2 letters, it asks: did the student really make
this mistake, or does their handwriting just make the letters look that way (an uncrossed `t` that looks like `l`)? It
collects four signals:

- how plausible the error is phonetically;
- this writer's own confusions (the writer profile);
- a re-read of the line crop;
- a forced choice ("which of these two words is written here?").

The signals are combined into a score from 0 to 1:

- 0.65 or more: *handwriting ambiguity*, no deduction;
- 0.35 or less: *genuine error*;
- in between: *uncertain*, listed for a person to check.

The weights in `configs/pipeline_config.yaml` are **provisional**. They are meant to be fitted on labelled examples
(`scripts/label_arbitration_candidates.py`, then `scripts/evaluate_arbitration.py --fit`), which hasn't been done yet.
Stage 3b never changes the text; it only removes deductions. It saves `stage3b_arbitration.json` and the line crops.
The scans in 2026 were read with it off (`arbitration.mode: off`).

### C.12 What the reading writes

Everything goes into `outputs/extracted/english/<paper>/<script>/`, for example
`outputs/extracted/english/se_10_q1/SE_10_Q1_0001/`:

| File | What it is |
|---|---|
| `checkpoints/page_N.json` | Everything about page N (Stage 1 text, Stage 2/2b text, patches, tokens, timing) |
| `checkpoints/page_N.reconcile.json` | Stage 2b's record for page N |
| `stage1_raw_transcript.txt` | The whole script after Stage 1 |
| `stage2_verified_transcript.txt` | The whole script after Stages 2 and 2b: **the text that gets graded** |
| `stage1_transcription.json`, `stage2_verification.json` | The same with counts and the list of patches |
| `segmentation.json` | How the text was cut into answers (C.9) |
| `stage3_errors.json` / `.csv` | Language errors (empty when Stage 3 is off) |
| `stage0b_teacher_marks.json` | Marks read from red ink (empty when Stage 0b is off) |
| `writer_profile.json` | The writer profile (C.8) |
| `extraction_result.json` | Everything above in one file; this is what grading loads |
| `extraction_summary.md` | A readable summary, answer by answer |
| `raw_tier_records.csv` | One row per page for a research dataset (also added to `raw_tier_dataset.csv` in the paper folder) |

### C.13 Time and memory

Measured on the 56 dev pages (2026-10-17 and 2026-11-04):

| Stage | Seconds per page |
|---|---|
| Stage 1 (≈3 band calls) | 11.9 |
| Stage 2 (1 call) | 17.6 |
| Stage 2b (1 call per line + 2 per disagreement) | 11.6 (8.0 with batches of 8) |
| **Total** | **41.3** (37.5 with batches of 8) |

Through a vLLM server the same pages take 20.7 s each (section E.11). Gemma 4-bit uses about 21 GB of GPU memory while
reading. The runner scripts wait until about 26 GB are free before starting a job.

---

## D. Part 2: grading (Stage 4)

**Command:** `scripts/evaluate_scripts.py`. **Main code:** `evaluate_extracted_script` in `orchestrator.py`,
`src/pipeline/stage4_evaluator.py` (the loop over questions) and `src/pipeline/stage4_modes.py` (prompts and scoring
for Modes A/B/C).

### D.1 What goes in, and what doesn't

**In:**

- the page transcripts (the Stage 2/2b text);
- the question paper JSON;
- the rubric, answer key and penalty profile for the paper;
- the Stage 3 errors, if there are any.

**Not in:**

- the teacher's marks;
- the page images. Grading works on text only; Gemma doesn't look at the scan again.

Crossed-out text is removed before grading (`clean_rubric_answer`): `[struck: ...]` words are never graded.

### D.2 The steps

1. **Load** `extraction_result.json`.
2. **Pick the rubric** by class (or take `--rubric`) and **check that it fits the paper**. If it doesn't, stop.
3. **Cut into answers again**, with the current segmenter (if that finds nothing, it falls back to the answers saved
   at reading time). This is why a segmenter fix only needs a re-grade, never a re-read.
4. **For each answer, in paper order:**
   - empty answer: 0 marks, status `blank_answer`, no model call;
   - otherwise, the rubric gives the mode, and the matching prompt goes to Gemma. Gemma replies in JSON, and the code
     scores it (D.3–D.5). If the JSON is broken, it asks once more with a reminder.
5. **Questions with no answer found** (in the rubric, or in the teacher's CSV, but not in the segmentation) get 0
   marks and status `missing_no_segment`.
6. **Questions answered twice:** each copy is graded on its own. Same mark: graded as usual. Different marks: status
   `team_check`, and the total becomes a range (D.6).
7. **Add up the total**, compare it with the teacher's marks, and **write the reports** (D.8).

### D.3 Mode A: objective items

**For:** MCQ, gap filling, table completion, sentence matching, true/false, synonyms/antonyms, rearrangement.

**What Gemma does:** only copies out the answers. For every item label it reports what the student wrote, without
judging it:

```json
{"items": [{"item_label": "a", "candidate_answer": "dreamt"}, {"item_label": "b", "candidate_answer": "free"}]}
```

For gap filling it is told that students often copy out the whole passage with the gaps filled, and asked to find the
word at each gap.

**What the code does:**

- It compares each answer with the key's `accepted` list. The option letter, the roman numeral or the option's words
  all count. If an MCQ answer picks two different options, the item gets 0.
- Marks = number correct × marks per item, rounded to half marks, never above the question's maximum.
- **Rearrangement** (put sentences in order): Gemma reports the student's sequence of letters, and the code scores it
  in the way the key's `scoring` field says:
  - `positional`: a mark for each letter in its exact place;
  - `relative`: the longest run of letters in the right order;
  - `max`: the better of the two.
- No language deductions in Mode A.

### D.4 Mode B: short answers

**For:** comprehension questions, poem and story questions.

**What Gemma does:** it gives each part a mark on the rubric's scale, with a short reason. For class-10 Q9 the scale
is 2 / 1.5 / 1 / 0, each step with a description. It compares the answer with the key's reference answers, or with the
passage if the key has none.

**What the code does:**

- it rounds each part's mark to the nearest step of the scale and keeps it within the part's marks;
- for "answer any 5" questions, only the first 5 parts the student attempted count;
- it adds up and rounds to half marks.

**Language deductions:** only Mode B has them. They come from the Stage 3 errors and the penalty profile (spelling 0.25,
grammar 0.5, at most 1 mark off a 10-mark question for class 10). With Stage 3 off, as in the 2026 runs, there are no
deductions.

### D.5 Mode C: writing

**For:** summary, story, dialogue, paragraph, letter.

**What Gemma does:** it gives a mark for each criterion, each with a one-sentence reason and a short exact quote from
the answer as evidence. It also writes strengths, weaknesses, feedback for the student, and a short *structural audit*
(was it attempted? is it off-topic?). For a class-10 story, for example, the criteria and their ceilings are:

| Criterion | Ceiling |
|---|---|
| content (`context_content_data`) | 5 |
| organisation (`organization_cohesion`) | 4 |
| language (`language_mechanics`) | 4 |
| originality (`originality_comparisons_paraphrase`) | 2 |
| **total** | **15** |

It is told not to state a total or a band; the software does that.

**What the code does:**

1. It keeps each criterion between 0 and its ceiling, in half marks, and adds them up.
2. It applies the **hard caps**, measured by the code itself, not taken from the model's opinion. For class 10:
   - a story or dialogue under 50 words gets at most 4;
   - an answer the model flags as off-topic gets at most 2.

   (A summary copying cap exists among the calibration gates, which are off.)
3. It assigns the **band** from the final mark, using the rubric's band table for that maximum mark. For 15 marks:
   12–15 Excellent, 9–11.5 Good, 6–8.5 Satisfactory, 3–5.5 Limited, 0–2.5 Poor.
4. It checks that the evidence quotes really appear in the answer, and adds a note if they don't.

There are no extra language deductions: language is judged inside the language criterion.

**If something goes wrong:**

- If the reply has no criterion marks, the question is `unscored`. The code never invents a mark.
- If an answer of 25 words or more gets 0 from the criteria themselves, it is flagged as `unscored_anomaly`.

**Real example** (SE_10_Q1_0018, Q11 dialogue; from the gap list made on 2026-11-04):

```
context_content_data: 5.0 / 5
  why: The student comprehensively covers multiple benefits of early rising, including mental clarity,
       physical health, academic performance, and discipline.
  evidence: "early rising allows me to start my day with a cool brain... keep you fit as well..."
organization_cohesion: 4.0 / 4  ...
→ AI 14.5, teacher 8.5 (writing: teachers are not the reference, see F.3)
```

### D.6 The status of each question

| Status | Meaning | Counted in MAE? |
|---|---|---|
| `scored` | Graded normally | yes |
| `blank_answer` | The answer section exists but is empty: 0 marks | only in "MAE including missing" |
| `missing_no_segment` | No answer found for this question: 0 marks | only in "MAE including missing" |
| `unscored` | The model's reply couldn't be used: 0 marks, needs a look | no |
| `unscored_anomaly` | A real piece of writing got 0: needs a look | no |
| `team_check` | Answered twice and the copies got different marks: both marks shown, total is a range | no (until the team decides) |

**Team check.** `scripts/team_check.py` lists all `team_check` questions in a CSV. The thesis team opens the pages,
writes which copy counts in the `chosen_copy` column, and the scores are recomputed with `--team-check` (E.7). There
is deliberately no rule like "take the higher mark".

### D.7 The total

The total is the sum of the awarded marks. The paper's maximum comes from the question JSON, minus any class-test
marks that aren't on the script (SE_08: 100 − 10 = 90). In the report, `final_score` is the total, and
`final_score_max` is the total using the higher copy of every `team_check` question.

### D.8 What grading writes

Into `outputs/evaluated/english/<paper>/<script>/` (or the folder given with `--output-dir`):

| File | What it is |
|---|---|
| `evaluation_report.md` | **The report to read.** A summary, a scorecard (one row per question: mode, max, AI mark, teacher mark, difference, status), then every question with the student's answer and the marking details. |
| `stage4_evaluation.json` | Every question's marks, items, criteria, caps, notes and status |
| `complete_report.json` | Everything (reading + grading) in one file |
| `mistakes_report.md` | The language errors (empty when Stage 3 is off) |
| `segmentation.json` | How the text was cut at grading time |

A real scorecard row (SE_08_Q1_0001, read from the scan):

```
| Q7 | Q7: Summary Writing (Lord Byron) | C_BAND | 10.0 | 7.5 | 75.0% | 8.0 | -0.5 | Scored |
```

### D.9 Grading settings

- Thinking mode is off.
- At most 2,048 output tokens per question, and a 180-second time limit per call.
- Greedy decoding. Ten class-10 scripts graded twice got the same mark on all 110 questions.

These are in `configs/pipeline_config.yaml` (section G.1).

### D.10 Monolithic mode (for comparison only)

`--eval-mode monolithic` grades the whole script in one prompt, with no modes and no answer key. It is kept as a
baseline for the thesis. Use the default, `modular`, for real grading.

---

## E. How to run it

### E.0 Before you start (shared lab PC)

- **Check that the GPU is free enough:** `nvidia-smi`. Reading or grading on the GPU needs about 21 GB; start only
  when about 26 GB are free. Other people's jobs may be running. Never stop, kill or slow down anyone's process; if
  there isn't room, wait.
- **Run long jobs in `tmux`**, so they survive when you log out or VS Code disconnects:
  `tmux new -s read`, run the command, detach with `Ctrl-b d`, come back later with `tmux attach -t read`.
- A stopped reading resumes from its checkpoints when you run the same command again.

### E.1 Set-up (every new terminal)

```bash
cd /mnt/models/script_checking/Ugrad-Thesis-Script-Checking-With-Multimodal-AI
source ./script_checking/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=.
```

If the environment is missing: `python3 -m pip install -e ".[dev]"`.

All commands below take `-y` (no questions asked). Without `-y` they start an interactive set-up wizard.

### E.2 Prepare a new question paper (once per paper)

```bash
# put the PDF in data/questions/english/ (e.g. SE_09_Q1.pdf), then:
python scripts/extract_questions.py --lang english --pdf data/questions/english/SE_09_Q1.pdf --question-id SE_09_Q1
# scanned (not digital) PDF: add --vlm
```

A new class also needs a rubric (`configs/rubrics/english_class9.yaml`), an answer key
(`configs/answer_keys/SE_09_Q1.yaml`), a penalty profile, and a teacher-marks CSV if you want comparisons. Check them
with `python scripts/lint_rubrics.py`. If there is no class-specific rubric or penalty profile, the resolver falls back
to the nearest class (classes 9–10 use the class-10 files). The answer key has no fallback: every paper needs its own.

### E.3 Read scripts (Part 1)

```bash
# one script (it is found in any paper folder by its ID)
python scripts/extract_scripts.py --lang english --script-name SE_10_Q1_0001 --no-teacher-marks -y

# a whole paper folder (scripts already read are skipped)
python scripts/extract_scripts.py --lang english --pdf-dir data/raw_pdfs/english/se_10_q1 --no-teacher-marks -y

# only the first 3 scripts of the folder
python scripts/extract_scripts.py --lang english --pdf-dir data/raw_pdfs/english/se_10_q1 --top 3 --no-teacher-marks -y
```

Useful flags:

| Flag | Effect |
|---|---|
| `--force-extract` | Read again even if checkpoints exist |
| `--fast` | Skip Stages 2 and 2b (much faster, less accurate) |
| `--output-dir DIR` | Write somewhere else (default `outputs/extracted/english/<paper>/`) |
| `--config FILE` | Use another config (e.g. a copy with a switch changed) |
| `--api --api-url URL` | Use a model server instead of loading Gemma (E.11) |
| `--mock` | Fake engine on the CPU, to try commands (E.12) |

To read **exactly as the 2026 runs did** (Stage 3 off, Stage 3b off), use the wrapper and config from the review:

```bash
B=outputs/review_2026_10/scratchpad_backup
python -u $B/extract_noS3.py --lang english --pdf-dir data/raw_pdfs/english/SE_08_Q1 \
    --output-dir outputs/extracted/english/se_08_q1 --config $B/config_scans.yaml --no-teacher-marks -y --local-only
```

### E.4 Grade scripts (Part 2)

```bash
# one script
python scripts/evaluate_scripts.py --extraction-dir outputs/extracted/english/se_10_q1 --paper SE_10_Q1 \
    --output-dir outputs/evaluated/english/se_10_q1 --script-name SE_10_Q1_0001 -y

# every read script of a paper (scripts already graded are skipped)
python scripts/evaluate_scripts.py --extraction-dir outputs/extracted/english/se_10_q1 --paper SE_10_Q1 \
    --output-dir outputs/evaluated/english/se_10_q1 -y
```

Useful flags: `--force-evaluate` (grade again even if a report exists), `--top N`, `--rubric FILE`,
`--eval-mode monolithic`, `--calibration-gates` (ablation: turn the rubric's hand-set gates on), `--thinking`
(ablation).

Then open `outputs/evaluated/english/se_10_q1/SE_10_Q1_0001/evaluation_report.md`.

### E.5 After changing the segmenter

```bash
python scripts/audit_segmentation.py                         # CPU: missing questions, header-only answers, page jumps
python scripts/resegment_extraction.py --lang english        # refresh the stored answers in extraction_result.json
# then grade again with --force-evaluate (Stage 4 cuts the text again by itself anyway)
python scripts/train_header_model.py && python scripts/train_content_model.py   # if the change needs retraining
```

### E.6 Grade text that comes from outside the pipeline

```bash
# .txt transcripts, one per script, pages separated by "--- PAGE N ---"  ->  data_without_pipeline/english/se_10_q1/
python scripts/setup_data_without_pipeline.py --input-dir data/ground_truth/transcripts/SE_10_Q1_extraction_opus_5.5 \
    --paper SE_10_Q1 --lang english
python scripts/evaluate_scripts.py --extraction-dir data_without_pipeline/english/se_10_q1 --paper SE_10_Q1 \
    --output-dir outputs/evaluated_review/english/se_10_q1 -y
```

Check the folder it creates before grading. The existing `data_without_pipeline/` folders were made this way in
October; re-running the set-up overwrites them.

### E.7 The team check

```bash
python scripts/team_check.py --eval-dir outputs/final/review/english --out outputs/team_check/final_review.csv
# fill in chosen_copy (1 or 2) in the CSV, then score with it:
python scripts/benchmark_evaluation.py --eval-dir outputs/final/review/english --split dev \
    --team-check outputs/team_check/final_review.csv --out-dir outputs/final/scores --tag review_dev_team
```

The full re-scoring recipe for every grade set is in `docs/RESULTS_2026-11-04.md`, section 4.

### E.8 Compare grades with the teachers

```bash
# one grade set, dev scripts only
python scripts/benchmark_evaluation.py --eval-dir outputs/final/review/english --split dev --out-dir outputs/benchmarks --tag mytag
# two grade sets side by side, on the questions both scored
python scripts/benchmark_evaluation.py --eval-dir outputs/final/pipeline/english --compare outputs/final/review/english --split dev
```

It writes a `.md` and a `.json` with MAE per mode, per question and per script, the baseline, and the missing or
unscored questions. Look at **test** numbers only for the final write-up.

### E.9 Measure the reading

```bash
python scripts/evaluate_transcription.py --lang english                 # CER/WER/silent corrections vs the hand-checked pages
python scripts/bench_pages.py --tag mytag                                # re-read only the hand-checked dev pages, with timing and CER
python scripts/attribute_transcription_errors.py --gt-dir data/ground_truth/transcripts/english_se_10_q1 \
    --extracted-dir outputs/extracted/english/se_10_q1                    # what kind of mistakes make up the CER
python scripts/report_stage_timing.py outputs/extracted/english/se_10_q1 # where the reading time goes
```

To make new hand-checked pages: `scripts/make_transcription_gt.py`, following `docs/guides/human_transcribe.md`.
Score the class-10 test pages only once, at the end.

### E.10 Tests

```bash
python -m pytest -q
```

367 pass as of 2026-11-04. Some tests need the data folders; without them, 4 data tests fail.

### E.11 Faster reading through vLLM (not the default yet)

```bash
tmux new -d -s vllm "VLLM_USE_FLASHINFER_SAMPLER=0 scripts/serve_vllm.sh"
curl -s localhost:8020/health && echo up                                  # wait until this answers
python scripts/extract_scripts.py ... --api --api-url http://localhost:8020/v1
```

- **Why the extra variable:** `VLLM_USE_FLASHINFER_SAMPLER=0` is needed on this PC, because it has no `nvcc` compiler.
- **Speed and accuracy:** vLLM reads 2.0–2.2× faster. The CER difference is within noise on 56 pages.
- **Memory:** the server takes about 30 GB, so nothing else big can run on the GPU at the same time.
- **Different weights:** it uses Google's QAT 4-bit checkpoint, not the weights the local engine compresses.
- **Grading not checked yet:** grading through vLLM hasn't been tested.

`--api` without a URL talks to LM Studio on `http://localhost:1234/v1`.

### E.12 Trying commands without a GPU

Add `--mock` to `extract_scripts.py` or `evaluate_scripts.py`. A fake engine returns canned answers in milliseconds.
This is good for checking paths and flags, but the text and marks it produces are meaningless. Use `--output-dir`
pointing to a scratch folder so it doesn't mix with real results.

### E.13 The runners used for the big 2026 runs

`outputs/review_2026_10/run_remaining.sh`, `run_followups.sh` and `run_final.sh` are bash scripts that ran everything
unattended in `tmux`. They wait for free GPU memory, log to `outputs/benchmarks/pages/queue.log`, skip finished work
on restart, and stop before the next job if the file `outputs/review_2026_10/STOP` exists. They are the best record of
the exact commands behind the final numbers.

---

## F. How it is measured, where it stands, what is left

### F.1 Measuring the reading

- **CER (character error rate):** take the pipeline's text and the hand-checked text of the same page. Count the
  fewest single-letter changes (replace, insert, delete) that turn one into the other, and divide by the length of
  the hand-checked text. A CER of 3.64% means about 1 wrong character in 27. *Micro* adds up all pages first; *macro*
  averages the per-page rates.
- **WER (word error rate):** the same, counted in words.
- **Silent-correction rate:** of the student's own misspelt words, the share that the reading did **not** keep as
  written. Lower is better. This is the "keep the student's mistakes" goal from A.3.
- **References:** hand-checked pages (gold) and Opus transcripts (silver, not hand-checked). Silver numbers are always
  reported as "vs the Opus reference".

### F.2 Measuring the grading

- **MAE:** the average of |AI mark − teacher mark| per question, in marks.
- **Bias:** the average of (AI − teacher). Negative means the AI gives less.
- **Within 1 mark:** the share of questions where the two are at most 1 mark apart.
- **Pearson r, quadratic weighted kappa:** how well the two sets of marks rise and fall together (1 = perfectly).
- **Baseline:** give every student the median teacher mark of the *other* students on that question. A useful system
  must beat this.
- **95% intervals:** made by resampling scripts (*bootstrap*). If an interval for a difference doesn't include 0, the
  difference is real, not luck.
- **Fair comparisons:** two grade sets are compared only on the questions both of them scored.

### F.3 Who is right?

This was agreed early (2026-09-15, confirmed 2026-10-22):

- **Objective questions (Mode A):** the teachers are almost always right, so their marks are the reference, and a low
  MAE is the goal.
- **Writing (Mode C) and short answers (Mode B):** teachers marking many scripts often get these wrong. Agreement with
  them only *describes* the AI; it is not the target. An **expert examiner** will mark a sample, and the expert's
  marks are the reference there. The thesis claim is "the AI is closer to the expert than the teachers are", and "the
  AI as a second marker catches unacceptable teacher marks". The rule for which answers go to the expert is for the
  team to decide.
- **Questions answered twice:** the thesis team decides which copy counts.

### F.4 The grade sets

The same grading code was run on different texts, to separate "reading errors" from "grading errors":

| Set (in `outputs/final/<set>/english/`) | Text Gemma grades | Classes |
|---|---|---|
| `review` | Gemini text (6/7/8); hand-checked + Opus text (10) | 6, 7, 8, 10 |
| `pipeline` | Gemma's own reading. Classes 6/7/8: the scans, read from Oct 17 to Nov 3. Class 10: the reading of Oct 13, scripts 0001–0028 only, made with the older reading code from before the review | 6, 7, 8, 10 |
| `opus_text` | Opus text | 6, 7, 8 |
| `repeat` | same as `review`, class-10 scripts 0001–0010 graded a second time | 10 |
| `outputs/evaluated/english` | the grades from before the October review (Oct 12), for comparison | 6, 7, 8, 10 |

All of them were graded with the same code (`913e01f`), and none had Stage 3 errors (C.10).

**Why the headline numbers use the `review` set.** The October-12 grades were made on the imported text in
`data_without_pipeline/`, because the class 6/7/8 scans only arrived on 2026-10-17. To see whether the grading changes
helped, the text has to be the same before and after, so that comparison uses the review text (F.5.1). The `pipeline`
set answers a different question: does Gemma's own reading cost marks? (F.5.2).

### F.5 Results as of 2026-11-04 (details: `docs/RESULTS_2026-11-04.md`)

Every number below compares the AI with the teachers unless it says otherwise. Dev and test are always shown apart;
the test scripts were never used for decisions (B.6). Questions answered twice with different marks are left out
until the team decides (D.6). The full tables are in `outputs/final/scores/` (`evaluation_english_*.md` per
comparison, `grade_pairs.md` for the paired tables).

#### F.5.1 Grading: final code vs the October-12 grades (`review` text)

Both sets graded the same text, on the same questions, so this shows what the grading changes did:

| | Dev: final | Dev: Oct 12 | Test: final | Test: Oct 12 |
|---|---|---|---|---|
| Questions compared | 1040 | 1040 | 445 | 445 |
| **Mode A MAE** (teachers are the reference) | **0.69** | 0.98 | **0.63** | 1.00 |
| Mode B MAE (descriptive) | 1.36 | 1.55 | 1.54 | 1.55 |
| Mode C MAE (descriptive) | 1.27 | 1.49 | 1.12 | 1.40 |
| All modes MAE | 0.99 | 1.24 | 0.95 | 1.22 |
| Pearson r | 0.81 | 0.74 | 0.81 | 0.73 |
| Quadratic weighted kappa | 0.80 | 0.74 | 0.81 | 0.72 |
| Within 1 mark | 73% | 64% | 76% | 68% |
| Mode C feedback naming a different band than the mark given | 1 of 312 | 144 of 316 | 0 of 137 | 58 of 137 |
| Hard caps applied | 3 | 42 | 0 | 19 |

- **The improvement is real, not luck.** The 95% interval of the MAE change (final − Oct 12) is [−0.31, −0.20] on
  dev and [−0.37, −0.18] on test; for Mode A alone, [−0.37, −0.23] and [−0.51, −0.24]. None of them includes 0.
- **Baseline** (every student gets the median teacher mark of the other students): for Mode A it is 0.93 on dev and
  0.88 on test. The final grades beat it; the October grades didn't. For Mode C it is 0.83 (dev) and 1.25 (test),
  against the AI's 1.27 and 1.12; for writing that is descriptive only (F.3).
- **It measures all review changes together** (answer keys, rubric-driven Stage 4, segmenter fix and retrained
  models, team check), so it can't say which change helped how much.

Mode A MAE per class (final / Oct 12):

| Class | Dev | Test |
|---|---|---|
| 6 | 0.75 / 1.06 | 0.91 / 1.31 |
| 7 | 0.83 / 1.01 | 0.90 / 1.10 |
| 8 | 0.69 / 0.88 | 0.34 / 0.53 |
| 10 | 0.43 / 1.03 | 0.47 / 1.33 |

**Class-10 writing:** the AI gives more than the teachers. Bias +2.26 (Q10) and +2.96 (Q11) per question on dev,
+2.30 and +3.05 on test. Class-10 script totals are +5.4 (dev) and +8.1 (test) marks above the teachers; Q10 and Q11
give +5.2 and +5.4 of that. This is a case for the expert check (F.6, item 1).

#### F.5.2 Grading: the `pipeline` set (Gemma's own reading)

This is the whole system end to end: Gemma reads the scans, and Gemma grades its own text. The class-10 part covers
scripts 0001–0028 only (18 dev and 10 test scripts), read on Oct 13 with the older reading code (F.4).

**Its own scores:**

| | Dev | Test |
|---|---|---|
| Scripts | 82 | 37 |
| Questions scored that have a teacher mark | 994 | 436 |
| **Mode A MAE** | **0.70** | **0.67** |
| Mode B MAE (descriptive) | 1.39 | 1.46 |
| Mode C MAE (descriptive) | 1.25 | 1.12 |
| All modes MAE | 0.99 | 0.95 |
| All modes MAE, counting missing and unscored answers as 0 | 1.02 | 1.01 |
| Baseline MAE (all modes, median of the other students) | 1.02 | 1.19 |
| Pearson r | 0.81 | 0.81 |
| Quadratic weighted kappa | 0.81 | 0.81 |
| Within 1 mark | 72% | 74% |
| Mode C feedback naming a different band than the mark given | 0 of 302 | 0 of 135 |
| Answers not found where the teacher gave marks | 10 | 8 |
| Questions answered twice with different marks (waiting for the team) | 9 | 4 |

**Next to the `review` set, on the questions both scored** (MAE, pipeline / review):

| | Dev: all modes | Dev: Mode A | Test: all modes | Test: Mode A |
|---|---|---|---|---|
| Class 6 | 0.93 / 0.95 | 0.76 / 0.76 | 0.97 / 0.97 | 0.88 / 0.91 |
| Class 7 | 1.01 / 0.96 | 0.86 / 0.83 | 0.95 / 0.91 | 1.02 / 0.94 |
| Class 8 | 0.85 / 0.90 | 0.59 / 0.67 | 0.79 / 0.73 | 0.42 / 0.34 |
| Class 10 | 1.24 / 1.20 | 0.51 / 0.43 | 1.15 / 1.26 | 0.44 / 0.46 |
| **All classes** | **0.991 / 0.985** | **0.691 / 0.693** | **0.953 / 0.947** | **0.668 / 0.627** |
| 95% interval of the difference | [−0.047, +0.060] | [−0.082, +0.087] | [−0.062, +0.070] | [−0.056, +0.140] |

What this means in plain words:

- **On average, grading Gemma's own text is as accurate as grading the Gemini / hand-checked text.** Every interval
  includes 0, on dev and on test. Per class the differences are small and go both ways; class 7 is a little worse on
  both splits.
- **For a single student the text still matters.** The two sets give the same mark on about two thirds of the
  questions (66% dev, 68% test). On the rest the marks differ by 0.40 (dev) and 0.34 (test) marks on average, up
  and down, so it evens out over many students.
- **The pipeline text loses more answers.** Answers not found where the teacher gave marks: 10 / 8 (dev / test)
  against 6 / 0 for the review text. The cases haven't been checked one by one; one known cause is question
  headers the reading got wrong (C.9).
- **More questions answered twice with different marks:** 13 against 9, waiting for the team check.
- **Class-10 writing is over-marked here too.** Mode C bias vs the teachers is +1.23 (dev) and +1.12 (test), against
  +1.36 and +1.50 for the review text on the same questions.

#### F.5.3 Cleaner text helps on objective questions (`opus_text`)

Graded on the Opus text (classes 6/7/8), Mode A MAE is about 0.15 lower than on the Gemini text or on the pipeline
text: 0.59 vs 0.76 (Opus vs review, dev) and 0.59 vs 0.74 (Opus vs pipeline, dev). The Mode A intervals stay below 0
on dev and on test. The AI also marks down less on it (Mode A bias −0.07 vs −0.26 on the Gemini text, dev). So
reading mistakes still cost a little on objective answers. The Opus text is not hand-checked for classes 6/7/8.

#### F.5.4 Repeatability

The same text graded twice gives the same marks: 110 of 110 questions, every script total the same (class-10
scripts 0001–0010, `repeat` set).

#### F.5.5 Reading accuracy

| Pages | Stage 1 CER | Stage 1+2 CER (micro) |
|---|---|---|
| 56 hand-checked class-10 dev pages | 4.58% | **3.64%** |
| 20 hand-checked class-10 **test** pages (read once) | 6.96% | **7.11%** |
| Class 6, all pages, vs the Opus reference | 8.84% | 7.75% |
| Class 7, all pages, vs the Opus reference | 8.78% | 7.97% |
| Class 8, all pages, vs the Opus reference | 7.51% | 6.65% |
| Class 10, all pages, vs the Opus reference | 6.81% | 5.94% |

- **Before → after the review's reading changes**, same 56 dev pages, macro average: Stage 1 6.07% → 5.20% (mostly
  the new band stitcher), Stage 1+2 4.27% → 4.04%. (The table above uses the micro average of the same final run.)
- **Test pages:** the first score was 7.43% (Stage 1+2, micro) on 2026-10-07; now 7.11%. Stage 2 didn't help on
  these 20 pages (6.96% → 7.11%), though it helps on dev and against the Opus reference in every class.

#### F.5.6 Answers not found where the teacher gave marks

| Set | Dev | Test |
|---|---|---|
| review | 6 | 0 |
| pipeline | 10 | 8 |
| Opus text | 8 | 1 |
| Oct 12 | 6 | 2 |

The list of every case is in the "Missing/unscored but teacher gave marks" section of each
`outputs/final/scores/evaluation_english_*.md`.

#### F.5.7 The word list in the prompts (`prompt_question_vocab`)

| Run (56 hand-checked dev pages) | Stage 1+2 CER (micro) | Silent-correction rate | Stage 1 time per page | Total per page |
|---|---|---|---|---|
| with the list (default) | 3.64% | 25.2% | 11.9 s | 41.3 s |
| without the list | 3.33% | 27.5% | 10.1 s | 38.3 s |

On 99 more pages against the Opus reference the two are equal (6.84% vs 6.83%). So the list makes no measurable
difference to CER; without it, Stage 1 is 15–20% faster, but about 2 points more of the student's own misspellings
get corrected silently. Whether to keep it is still open (F.7).

#### F.5.8 Speed: what got faster

**Reading, before and after the review** (56 class-10 dev pages, Stages 0–2b, seconds per page):

| | Before (`baseline_b`) | Now (`final`, the default settings) | Change |
|---|---|---|---|
| Stage 1 | 12.3 | 11.9 | −3% |
| Stage 2 | 22.7 | 17.6 | −22%: Stage 2 sends a shorter reply now (`stage2_compact_output`), same CER |
| Stage 2b | 13.1 | 11.6 | −11% |
| **Total per page** | **48.2** | **41.3** | **−14%** |

- **The stages after reading** (cutting into answers, Stage 3, Stage 3b), on 5 class-10 dev scripts: 2220 s → 1865 s
  (−16%). Stage 3 is no longer run on Mode A answers, whose errors were never used, so its calls fell from 60 to 35;
  the errors of the other answers stayed identical.
- **The full run of Oct 13, before any change:** 71 s per page, 20.5 min per script, about 442 model calls per
  script. The time went to Stage 2 (31%), Stage 3 (26%), Stage 2b (15%), Stage 1 (14%) and Stage 3b (7%).
- **In the 2026 grade runs Stages 3 and 3b were off.** That removes their share of the time too, but it is work not
  done, not faster code.

**Faster options, measured but not switched on** (same 56 pages):

| Option | Total per page | vs now | Effect on the text |
|---|---|---|---|
| Stage 2b line reads in batches of 8 (`line_read_batch_size: 8`) | 37.5 s | −9% (Stage 2b 11.6 → 8.0 s) | 55 of 56 pages identical; CER 3.62% vs 3.64% |
| No word list (`prompt_question_vocab: false`) | 38.3 s | −7% | CER not measurably different (F.5.7) |
| vLLM server, one line read at a time | 20.7 s | **2.0× faster** | CER 3.92% vs 3.64%, within noise (+0.08 ± 0.56 points per page) |
| vLLM server, line reads in batches of 16 | 18.6 s | **2.2× faster** | CER 3.95%, within noise |

vLLM needs the whole GPU (about 30 GB), uses Google's QAT checkpoint instead of the weights the local engine
compresses, and has not been tested for grading yet (E.11, F.7).

**Grading:** about 2.8 minutes per script (273 script gradings ran from 07:02 to 19:42 on 2026-11-04).

**What one 20-page script costs now:** reading about 14 minutes (20 × 41.3 s; about 12.5 min with batches of 8, about
7 min with vLLM), plus about 3 minutes of grading. Before the review, at 71 s per page with Stages 3 and 3b
included, reading the same script took about 24 minutes.

### F.6 Known weak spots

1. **Class-10 writing is marked higher than the teachers mark it:** +2.3 (Q10 story) and +3.0 (Q11 dialogue) on
   average. On dev, the teachers never gave more than 8.5 of 15 on these questions, while the AI used the whole scale.
   This is a case for the expert, not a bug to "fix" toward the teachers.
2. **"No confirmed linguistic errors."** Because Stage 3 is off, every Mode C prompt says this. Gemma mostly ignores
   it, but in 4 class-10 dev answers it repeated the claim and gave full language marks to answers with clear errors.
   (Reported in `temporary_writing_gaps.txt`, note b.) If the expert check shows language marks are too high, running
   Stage 3 again, or changing the wording to "not checked", is the place to look. That would be a code change.
3. **Misread question numbers in headers** can still file an answer under the wrong question (C.9), and a student who
   writes the dialogue under "Q No. 10" and the story under "Q No. 11" is graded on the wrong task (SE_10_Q1_0020).
4. **The reading test CER (7.11%) is about twice the dev CER (3.64%).** The dev pages were looked at during
   development; the test pages show the honest number.
5. **One big stroke across a whole answer** is often missed by the reading, so the crossed-out copy is still graded.
   The team check (D.6) catches the cases where the two copies get different marks.
6. **Stage 3's effect on the marks is unmeasured**, and **Stage 3b's weights are not fitted** yet.
7. **Bangla isn't set up.** The code has Bangla pieces (Bengali digits in the segmenter, a Bangla rubric file), but
   every number here is English, and `evaluate_scripts.py` accepts only `--lang english`.
8. **One out-of-memory case:** SE_07_Q1_0028 page 3 reported 517 "strike blocks" for a nearly empty page. Stage 2
   failed twice and kept the Stage 1 text for that page. The cause hasn't been looked into.

### F.7 What is left (human steps, from `docs/RESULTS_2026-11-04.md` section 8)

1. **Team check:** fill in `chosen_copy` in `outputs/team_check/final_review.csv`, `final_pipeline.csv` and
   `final_opus_text.csv` (9, 13 and 9 questions), then re-score (E.7).
2. **Expert check of writing:** the team decides the rule for which answers go to the expert; then compare AI, teacher
   and expert.
3. **Word list:** keep it or drop it (F.5.7).
4. **vLLM:** switch to it or not (E.11). Grade one set through it first and compare.
5. **Opus hand-check (optional):** check a sample of the class 6/7/8 Opus pages by hand, so those reading numbers no
   longer need the "vs Opus reference" note.

---

## G. Reference

### G.1 The switches in `configs/pipeline_config.yaml`

| Switch | Now | What it does |
|---|---|---|
| `model.model_id` | `google/gemma-4-31b-it` | The model |
| `model.quantization` | `4bit` | 4-bit compression so it fits in 32 GB (`8bit`, `none` also possible) |
| `model.context_window` | 16384 | Longest prompt + reply, in tokens |
| `decoding.temperature` | 0.0 | Greedy: same input → same output |
| `decoding.max_new_tokens` | 4096 | Longest reply for the reading stages |
| `pipeline.stage0b_teacher_marks` | true | Read teacher marks from red ink (skipped anyway for cleaned PDFs) |
| `pipeline.stage2_verification` | true | Run Stage 2 |
| `pipeline.stage2_conditional` | true | Skip Stage 2 on a page with nothing to check (in practice: never) |
| `pipeline.line_reconciliation` | true | Run Stage 2b |
| `pipeline.line_read_batch_size` | 1 | Stage 2b line crops per call (8 = 9% faster, same text) |
| `pipeline.legacy_text_rules` | false | Ablation: the old text-pattern rewriters and Stage 2 filters |
| `pipeline.segmentation_llm_recovery` | false | Ablation: let Gemma place answer boundaries |
| `pipeline.prompt_question_vocab` | true | Give the paper's words to Stages 1/2 as a reading aid |
| `pipeline.stage2_compact_output` | true | Shorter Stage 2 reply (same CER, 17% faster) |
| `pipeline.stage1/2/4_thinking_mode` | false | Gemma's "thinking" off for reading and grading |
| `pipeline.stage3b_thinking_mode` | true | Thinking on for Stage 3b |
| `pipeline.stage4_calibration_gates` | false | Ablation: the rubrics' hand-set gates |
| `pipeline.stage4_max_new_tokens` | 2048 | Longest grading reply |
| `pipeline.stage4_generation_timeout_sec` | 180 | Time limit per grading call |
| `arbitration.mode` | `evidence` | Stage 3b: `evidence` (C.11), `legacy`, or `off` (used for the 2026 scans) |
| `arbitration.threshold_ambiguity / _genuine` | 0.65 / 0.35 | Stage 3b's decision lines |
| `arbitration.weights` | provisional | Stage 3b's signal weights, to be fitted |

To try a switch without touching the main file, copy the YAML, change the copy, and pass it with `--config`.

### G.2 File map

**Engines (`src/engine/`)**

| File | What it does |
|---|---|
| `engine_factory.py` | Picks the engine: mock, API server, or local GPU |
| `gemma_cuda_engine.py` | Loads Gemma on the GPU (4-bit, bitsandbytes) and runs it |
| `local_api_engine.py` | Talks to an OpenAI-style server (vLLM, LM Studio); sends up to 16 requests at once |
| `mock_engine.py` | Fake engine for tests and `--mock` |

**Pipeline (`src/pipeline/`)**

| File | Stage | What it does |
|---|---|---|
| `orchestrator.py` | all | Runs the stages in order, saves checkpoints and outputs |
| `stage0_red_ink_detector.py` | 0 | Counts red ink (margin vs body) |
| `stage0_strikethrough_detector.py` | 0.5 | Finds cross-out strokes with OpenCV |
| `stage0b_teacher_marks.py` | 0b | Reads teacher marks from red ink |
| `stage1_transcriber.py`, `band_tiler.py` | 1 | Reads the page in bands and stitches them |
| `stage2_verifier.py` | 2 | Pre-analysis, patch prompt, applies the patches |
| `line_reconciler.py` | 2b | Line crops, alignment, two-way forced choice on cross-outs |
| `allograph_calibrator.py` | — | Writer profile (hint only) |
| `answer_segmenter.py` | segmenter | Cuts the text into answers (C.9) |
| `header_model.py`, `content_model.py` | segmenter | The two learned models |
| `stage3_error_analyzer.py` | 3 | Language errors |
| `arbitration/` | 3b | The handwriting-doubt gate |
| `stage4_evaluator.py` | 4 | Loop over questions, statuses, totals, team check |
| `stage4_modes.py` | 4 | Mode A/B/C prompts and scoring, caps, bands |
| `penalty_calculator.py` | 4 | Mode B language deductions |
| `token_guard.py` | 4 | Removes crossed-out text before grading, cleans rearrangement letters |
| `split_token_stitcher.py`, `strikethrough_collision_resolver.py`, `edge_truncation_detector.py` | — | Old text rules / re-exports (ablation only) |

**Helpers (`src/utils/`, `src/core/`)**

| File | What it does |
|---|---|
| `core/config.py`, `core/schemas.py` | Reads the config; the shapes of all saved data |
| `utils/question_utils.py` | Loads the question paper for a script; the paper's words and numbers |
| `utils/rubric_resolver.py`, `utils/rubric_lint.py` | Finds the rubric/key/penalties for a paper; checks they agree |
| `utils/ground_truth.py` | Loads teacher marks from the CSVs; normalises question numbers |
| `utils/script_files.py` | Finds script PDFs and paper folders |
| `utils/pdf_processor.py`, `utils/image_loader.py` | PDF → page images |
| `utils/transcript_markup.py` | Reads and repairs the `[struck:]` / `[unclear:]` tags |
| `utils/text_metrics.py` | CER, WER and edit distance |
| `utils/export_utils.py` | Writes every output file and report |
| `utils/stage_timer.py`, `utils/provenance.py` | Timing per stage; records which code/config/rubric made a grade |

**Scripts (`scripts/`)**

| Script | What it does |
|---|---|
| `extract_scripts.py` | **Reading** (Part 1) |
| `evaluate_scripts.py` | **Grading** (Part 2) |
| `process_scripts.py`, `run_pipeline.py` | Older one-command wrappers (download + read + grade); the two-step way above is preferred |
| `download_questions.py`, `download_drive_pdfs.py` | Download from Google Drive |
| `extract_questions.py` | Question paper → JSON |
| `extract_teacher_marks.py`, `sync_ground_truth.py` | Read marks from red ink; copy `gt.txt` marks into outputs (old way) |
| `setup_data_without_pipeline.py` | Outside transcripts → extraction folders |
| `benchmark_evaluation.py` | Grades vs teachers: MAE per mode/question/script, dev/test, comparisons, `--team-check` |
| `team_check.py` | List of questions answered twice |
| `make_eval_split.py` | The dev/test split |
| `lint_rubrics.py` | Checks rubric, key, paper and penalties agree |
| `audit_segmentation.py`, `resegment_extraction.py` | Check the segmenter; re-cut stored readings |
| `train_header_model.py`, `train_content_model.py` | Train the segmenter's two models |
| `evaluate_transcription.py`, `bench_pages.py`, `attribute_transcription_errors.py`, `report_stage_timing.py` | Reading accuracy and speed |
| `make_transcription_gt.py` | Make pages for hand-checking |
| `opus_transcribe.py`, `eval_opus_benchmark.py` | Make Opus reference transcripts; compare with them |
| `label_arbitration_candidates.py`, `evaluate_arbitration.py` | Label and fit Stage 3b |
| `repair_checkpoints.py`, `repair_stage2_checkpoints.py` | Fix old checkpoint files |
| `serve_vllm.sh` | Start the vLLM server |
| `force_evaluate_all.sh` | Re-grade every class with `--force-evaluate` |

### G.3 A mark looks wrong: where to look

Work from the report backwards, one layer at a time:

1. **`evaluation_report.md`:** find the question and its **status**.
   - `missing_no_segment` or `blank_answer` while the student did answer → a **cutting** problem: go to step 2.
   - `team_check` → answered twice: both marks are listed; the team decides.
   - `unscored` → the model's reply couldn't be used: look at `scoring_notes` in `stage4_evaluation.json`.
   - `scored`, but the "Student's Answer" box shows the wrong text → step 2. The right text but the wrong mark →
     step 4.
2. **`segmentation.json`** (in the grading folder): which parts went to which question, and why (`source`). The
   `events` list shows remaps and gap fills. A wrong header number here usually means the header was misread: step 3.
3. **The reading:** `stage2_verified_transcript.txt`, then `checkpoints/page_N.json` (compare the Stage 1 and Stage 2
   text) and `page_N.reconcile.json` (Stage 2b). Look at the page image itself in `data/samples/<script>/`.
4. **The marking:** `stage4_evaluation.json` → the question's `items` (Mode A/B: what was extracted and why it counted
   or not), `subscores` and `criteria_reasoning` (Mode C), `cap_applied`, `scoring_notes`. Then check the answer key
   entry (`configs/answer_keys/<paper>.yaml`) and the rubric.

After a fix: a segmenter or grading fix needs only a re-grade (`--force-evaluate`). A reading fix needs the pages read
again (`--force-extract`), then a re-grade.

### G.4 Older documents and how far to trust them

| Document | State |
|---|---|
| `docs/RESULTS_2026-11-04.md` | **Current.** The final numbers and what's left. |
| `docs/PIPELINE_REVIEW_2026-10.md` | **Current history.** What the October review changed, and why. |
| `docs/NEXT_STEPS_2026-11-03.md` (and the earlier `NEXT_STEPS_*`) | History of the run plans; the open items are now in RESULTS section 8. |
| `docs/SEGMENTER_DRAFT_2026-10-25.md` | How the learned segmenter models were designed and measured. |
| `docs/EXTRACTION_FIXES_2026-10-06.md`, `docs/EXTRACTION_ACCURACY_GUIDE.md` | Why the reading stages are the way they are (band stitching, filters switched off). |
| `docs/EVALUATION_IMPROVEMENT_GUIDE.md`, `docs/NCTB_Standard_Evaluation_Rubric_Guide.md` | The grading plan and the rubric background. |
| `docs/guides/PIPELINE_USER_GUIDE.md` | A short first-time guide (Oct 30); correct but brief. |
| `docs/guides/human_transcribe.md`, `docs/guides/evaluate_batch.md` | How to hand-check pages; batch grading. |
| `docs/guides/HOW_TO_RUN.md`, `docs/guides/Architecture.md`, `README.md` | **Partly out of date** (written Sept–Oct 2026). They describe 4 stages and miss Stage 2b, the learned segmenter, Modes A/B/C and the team check. Their token table assumes a 4,096-token window; the window is now 16,384. Prefer this guide where they differ. |
