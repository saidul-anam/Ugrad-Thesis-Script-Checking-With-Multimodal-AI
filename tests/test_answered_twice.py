"""Questions a student answered twice: the segmenter keeps the copies apart, Stage 4 grades each copy, and the
question waits for a team check when the copies' marks differ."""
import json
import os
import tempfile
from pathlib import Path

import yaml

from src.core.schemas import (
    AlignedAnswerItem, CompleteEvaluationReport, ExtractedQuestion, ExtractionResult, PageExtractionResult,
    QuestionEvaluationItem, Stage1TranscriptionResult, Stage2VerificationResult, Stage3ErrorResult,
    Stage4EvaluationResult,
)
from src.engine.mock_engine import MockGemmaEngine
from src.pipeline.answer_segmenter import segment_script_into_questions
from src.pipeline.stage4_evaluator import Stage4Evaluator

PAPER = ExtractedQuestion(question_id="TEST_Q1", question_text="", total_marks=20.0,
                          sub_questions=[{"q_no": str(n), "max_marks": 5.0} for n in range(1, 5)])


def _extraction(page_texts):
    pages = [PageExtractionResult(
        page_no=i, image_path=f"page_{i}.png",
        stage1_transcription=Stage1TranscriptionResult(raw_transcript=t, word_count=len(t.split())),
        stage2_verification=Stage2VerificationResult(verified_transcript=t, total_corrections_count=0),
        stage3_errors=Stage3ErrorResult(errors=[])) for i, t in enumerate(page_texts, 1)]
    return ExtractionResult(script_id="TEST_Q1_0001", image_path="x.pdf", timestamp="2026-10-25T00:00:00", pages=pages,
                            stage1_transcription=Stage1TranscriptionResult(raw_transcript="", word_count=0),
                            stage2_verification=Stage2VerificationResult(verified_transcript="", total_corrections_count=0),
                            stage3_errors=Stage3ErrorResult(errors=[]))


def test_segmenter_keeps_the_copies_of_a_question_answered_twice_apart():
    ext = _extraction([
        "Ans to the Q No. 3\n(a) show (b) great (c) cheered",
        "Ans to the Q No. 4\n(a) ugly (b) brave (c) clean",
        "Ans to the Q No. 3\n(a) jaw (b) outstanding (c) cheered",
    ])
    diag = {}
    from src.pipeline import answer_segmenter
    by_q = {a.q_no: a for a in answer_segmenter._segment_pages(
        [(p.page_no, p.stage2_verification.verified_transcript) for p in ext.pages], [], PAPER, None, False, diag)}
    q3 = by_q["3"]
    assert len(q3.attempts) == 2 and q3.attempt_pages == [[1], [3]]
    assert "show" in q3.attempts[0] and "jaw" in q3.attempts[1]
    assert "show" in q3.answer_text and "jaw" in q3.answer_text      # the joined text is unchanged
    assert by_q["4"].attempts == []
    assert diag["repeated_questions"] == {"3": [[1], [3]]}


def test_an_answer_continued_on_the_next_page_is_not_a_repeat():
    answers = segment_script_into_questions(_extraction([
        "Ans to the Q No. 3\n(a) show (b) great",
        "(c) cheered (d) enthusiasm\n\nAns to the Q No. 4\n(a) ugly (b) brave",
    ]), PAPER)
    assert all(a.attempts == [] for a in answers)


def test_a_rewrite_on_the_next_page_is_a_second_copy():
    answers = segment_script_into_questions(_extraction([
        "Ans to the Q No. 3\n(a) show (b) great (c) cheered",
        "Ans to the Q No. 3\n(a) jaw (b) outstanding (c) cheered",
        "Ans to the Q No. 4\n(a) ugly (b) brave (c) clean",
    ]), PAPER)
    q3 = next(a for a in answers if a.q_no == "3")
    assert len(q3.attempts) == 2 and q3.attempt_pages == [[1], [2]]
    assert "show" in q3.answer_text and "jaw" in q3.answer_text      # the joined text is unchanged
    assert next(a for a in answers if a.q_no == "4").attempts == []


def test_a_copy_already_tagged_struck_is_not_a_second_copy():
    def q3(first_copy):
        answers = segment_script_into_questions(_extraction([
            first_copy,
            "Ans to the Q No. 4\n(a) ugly (b) brave (c) clean",
            "Ans to the Q No. 3\n(a) jaw (b) outstanding (c) cheered",
        ]), PAPER)
        return next(a for a in answers if a.q_no == "3")

    whole = q3("Ans to the Q No. 3\n[struck: (a) show (b) great]\n[struck: (c) cheered]")
    assert whole.attempts == [] and "jaw" in whole.answer_text     # graded as one answer, as before
    partly = q3("Ans to the Q No. 3\n(a) show [struck: (b) great]")
    assert len(partly.attempts) == 2                                # words are left, so it is still a copy


def _qe(text, mark, status="scored"):
    return QuestionEvaluationItem(q_no="3", max_marks=5.0, awarded_marks=mark, scoring_status=status, student_writing=text)


def test_copies_with_different_marks_wait_for_the_team_check():
    ans = AlignedAnswerItem(q_no="3", answer_text="first\n\nsecond", page_numbers=[2, 14], word_count=2,
                            attempts=["first", "second"], attempt_pages=[[2], [14]])
    qe = Stage4Evaluator._grade_copies(ans, lambda a: _qe(a.answer_text, 1.0 if a.answer_text == "first" else 3.0))
    assert qe.scoring_status == "team_check"
    assert qe.attempt_marks == [1.0, 3.0] and qe.awarded_marks == 1.0
    assert qe.attempt_pages == [[2], [14]] and qe.page_numbers == [2, 14]
    assert qe.attempt_writing == ["first", "second"] and qe.student_writing == "first\n\nsecond"


def test_copies_with_the_same_mark_are_scored_normally():
    ans = AlignedAnswerItem(q_no="3", answer_text="a\n\nb", word_count=2, attempts=["a", "b"], attempt_pages=[[1], [3]])
    qe = Stage4Evaluator._grade_copies(ans, lambda a: _qe(a.answer_text, 2.0))
    assert qe.scoring_status == "scored" and qe.awarded_marks == 2.0 and qe.attempt_marks == [2.0, 2.0]


def test_an_unscored_copy_also_goes_to_the_team_check():
    ans = AlignedAnswerItem(q_no="3", answer_text="a\n\nb", word_count=2, attempts=["a", "b"], attempt_pages=[[1], [3]])
    qe = Stage4Evaluator._grade_copies(ans, lambda a: _qe(a.answer_text, 2.0 if a.answer_text == "a" else 0.0,
                                                          "scored" if a.answer_text == "a" else "unscored"))
    assert qe.scoring_status == "team_check"


def test_total_is_a_range_and_team_check_questions_stay_out_of_the_mae(monkeypatch):
    rubric = yaml.safe_load(open("configs/rubrics/english_class11_hsc.yaml", "r", encoding="utf-8"))
    q = ExtractedQuestion(question_id="SE_11_Q1", question_text="", total_marks=100.0,
                          sub_questions=[{"q_no": "6", "max_marks": 10.0}, {"q_no": "7", "max_marks": 10.0}])
    ev = Stage4Evaluator(MockGemmaEngine())
    marks = {"crossed out": 2.0, "rewrite": 8.0, "paragraph": 6.0}

    def fake(self, a, spec, *args, **kwargs):
        return QuestionEvaluationItem(q_no=a.q_no, max_marks=10.0, awarded_marks=marks[a.answer_text], scoring_status="scored")

    monkeypatch.setattr(Stage4Evaluator, "_evaluate_rubric_driven", fake)
    answers = [
        AlignedAnswerItem(q_no="6", answer_text="crossed out\n\nrewrite", word_count=3,
                          attempts=["crossed out", "rewrite"], attempt_pages=[[4], [9]]),
        AlignedAnswerItem(q_no="7", answer_text="paragraph", word_count=1),
    ]
    res = ev.evaluate_modular(answers, q, rubric, ground_truth_marks={"6": 8.0, "7": 5.0})
    assert res.team_check_questions == ["6"]
    assert res.final_score == 8.0 and res.final_score_max == 14.0
    assert res.scored_with_gt == 1 and res.mae_vs_human == 1.0 and res.mae_including_missing == 1.0


def test_report_shows_both_marks_and_the_total_range():
    from src.utils.export_utils import export_report_markdown
    qe = QuestionEvaluationItem(q_no="3", q_name="Cloze", max_marks=5.0, awarded_marks=1.0, scoring_status="team_check",
                                attempt_marks=[1.0, 3.0], attempt_pages=[[2], [14]])
    s4 = Stage4EvaluationResult(subject="English", question_type="x", question_evaluations=[qe], content_raw_score=1.0,
                                final_score=1.0, final_score_max=3.0, total_max_marks=5.0, percentage=20.0,
                                team_check_questions=["3"], overall_feedback="")
    s = Stage1TranscriptionResult(raw_transcript="", word_count=0)
    report = CompleteEvaluationReport(script_id="TEST_Q1_0001", image_path="x.pdf", timestamp="2026-10-25T00:00:00",
                                      stage1_transcription=s,
                                      stage2_verification=Stage2VerificationResult(verified_transcript="", total_corrections_count=0),
                                      stage3_errors=Stage3ErrorResult(errors=[]), stage4_evaluation=s4)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "r.md")
        export_report_markdown(report, path)
        md = open(path, encoding="utf-8").read()
    assert "**1.0 or 3.0**" in md and "**1.0–3.0**" in md
    assert "Copy 2 (pages 14): **3.0**" in md and "team check" in md


def test_benchmark_leaves_undecided_copies_out_and_applies_team_decisions():
    import sys
    sys.path.insert(0, "scripts")
    import benchmark_evaluation as be
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "se_10_q1" / "SE_10_Q1_0001"
        d.mkdir(parents=True)
        (d / "stage4_evaluation.json").write_text(json.dumps({"question_evaluations": [
            {"q_no": "3", "task_mode": "A_ITEM", "scoring_status": "team_check", "awarded_marks": 1.0, "max_marks": 5.0,
             "attempt_marks": [1.0, 3.0], "attempt_pages": [[2], [14]]},
            {"q_no": "4", "task_mode": "A_ITEM", "scoring_status": "scored", "awarded_marks": 4.0, "max_marks": 5.0},
        ]}))
        gt = {"SE_10_Q1_0001": {"3": 3.0, "4": 5.0}}
        open_rows = be.load_rows(Path(tmp), gt)
        s = be.summarize(open_rows)
        assert s["n_team_check_open"] == 1 and s["n_answered_twice"] == 1 and s["n_with_gt"] == 1
        decisions = Path(tmp) / "team.csv"
        decisions.write_text("script_id,q_no,chosen_copy\nSE_10_Q1_0001,3,2\n")
        rows = be.load_rows(Path(tmp), gt, team_check=be.load_team_check(str(decisions)))
        q3 = next(r for r in rows if r["q_no"] == "3")
        assert q3["status"] == "scored" and q3["awarded"] == 3.0 and q3["gt"] == 3.0
        assert be.summarize(rows)["n_team_check_open"] == 0
