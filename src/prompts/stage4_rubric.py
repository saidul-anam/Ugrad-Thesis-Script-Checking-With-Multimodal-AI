import json
from typing import Optional, Dict, Any, Set
from src.pipeline.stage4_modes import (
    rubric_is_mode_based,
    load_rubric_specs,
    key_for_question,
    key_source_text,
    source_text_for_question,
    describe_hard_caps,
    cap_audit_flag,
    caps_for_task,
)
from src.utils.ground_truth import canonicalize_question_key

STAGE4_SYSTEM_PROMPT = (
    "You are an experienced senior examiner evaluating student exam scripts. "
    "You apply rubric criteria rigorously and fairly, providing transparent mark breakdowns, "
    "linguistic penalty deductions, and actionable feedback."
)

STAGE4_PROMPT_TEMPLATE = """You are performing Stage 4 Rubric-Based Evaluation on an exam script.

{question_section}
VERIFIED STUDENT TRANSCRIPT:
\"\"\"
{verified_transcript}
\"\"\"

EXTRACTED LINGUISTIC ERRORS (From Stage 3):
{error_list_json}

EVALUATION RUBRIC:
Subject: {subject}
Question Type: {question_type}
Total Marks: {total_marks}

Criteria:
{rubric_criteria_text}

Penalty Guidelines:
{penalty_guidelines_text}

{thematic_context_section}

TASK:
1. Match and evaluate how accurately, relevantly, and completely the student's transcript answers the exam question, applying each rubric criterion to assign marks.
2. Calculate content raw score (sum of criteria marks).
3. Apply language penalty deductions based on the extracted errors and penalty guidelines (subject to max linguistic deduction cap).
4. Compute final awarded score.
5. Provide concise pedagogical feedback and actionable recommendations. Keep each justification under 20 words and each strength/weakness to 1 brief bullet.

OUTPUT FORMAT:
Return a valid JSON object matching this schema:
{{
  "subject": "{subject}",
  "question_type": "{question_type}",
  "question_id": "{question_id}",
  "criteria_scores": [
    {{
      "criterion_id": "criterion id",
      "criterion_name": "criterion name",
      "max_marks": 0.0,
      "awarded_marks": 0.0,
      "justification": "Why this mark was awarded",
      "strengths": ["point 1"],
      "weaknesses": ["point 1"]
    }}
  ],
  "content_raw_score": 0.0,
  "linguistic_penalty": 0.0,
  "final_score": 0.0,
  "total_max_marks": {total_marks},
  "percentage": 0.0,
  "overall_feedback": "Detailed constructive teacher summary",
  "actionable_recommendations": [
    "Specific action step 1",
    "Specific action step 2"
  ]
}}
"""


def _format_compact_errors(error_list: Dict[str, Any]) -> str:
    raw_errors = error_list.get("errors", []) if isinstance(error_list, dict) else []
    if isinstance(error_list, dict) and len(raw_errors) > 15:
        compact_error_list = {
            "total_error_count": error_list.get("total_error_count", len(raw_errors)),
            "spelling_error_count": error_list.get("spelling_error_count", sum(1 for e in raw_errors if e.get("error_type") == "spelling")),
            "grammar_error_count": error_list.get("grammar_error_count", sum(1 for e in raw_errors if e.get("error_type") == "grammar")),
            "syntax_error_count": error_list.get("syntax_error_count", 0),
            "punctuation_error_count": error_list.get("punctuation_error_count", 0),
            "linguistic_summary": error_list.get("linguistic_summary", ""),
            "sample_errors": [
                f"[{e.get('error_type')}] '{e.get('erroneous_text')}' -> '{e.get('suggested_correction')}'"
                for e in raw_errors[:15]
            ],
        }
        return json.dumps(compact_error_list, ensure_ascii=False, indent=2)
    return json.dumps(error_list, ensure_ascii=False, indent=2)


def _build_mode_based_monolithic_prompt(
    verified_transcript: str,
    error_json_str: str,
    rubric_data: Dict[str, Any],
    answer_key: Dict[str, Any],
    thematic_context: Optional[str] = None,
    question_text: Optional[str] = None,
    question_id: Optional[str] = None,
    calibration_gates: bool = False,
    excluded_questions: Optional[Set[str]] = None,
) -> str:
    """Single-pass monolithic Stage 4 prompt for mode-based NCTB rubrics (Modes A/B/C)."""
    specs = load_rubric_specs(rubric_data, calibration_gates=calibration_gates)
    excluded = set(excluded_questions or set())
    active_specs = {
        q: sp for q, sp in specs.items()
        if q not in excluded and (sp.task_type or "").lower() != "class_test"
    }
    total_marks = sum(sp.max_mark for sp in active_specs.values())

    q_blocks = []
    schema_examples = {}
    for q_no, sp in active_specs.items():
        _, key_entry = key_for_question(answer_key, q_no)
        if sp.mode == "A":
            seq = key_entry.get("correct_sequence")
            if seq:
                sents = key_entry.get("sentences") or {}
                sent_lines = "\n".join(f"    {k}. {v}" for k, v in sents.items())
                detail = f"  Rearrangement (extract student's order of letters):\n{sent_lines}"
                schema_examples[q_no] = {"student_sequence": ["a", "b"]}
            else:
                items = key_entry.get("items") or []
                item_lines = "\n".join(
                    f"    ({it.get('label')}) {it.get('question', '')}".rstrip() for it in items
                )
                detail = f"  Items to extract verbatim:\n{item_lines}" if item_lines else "  Extract each item label and student answer."
                schema_examples[q_no] = {"items": [{"item_label": "a", "candidate_answer": "..."}]}
        elif sp.mode == "B":
            avail = float(key_entry.get("marks_available") or sp.mark_per_item or 2.0)
            scale_str = ", ".join(f"{v:g}: {d}" for v, d in sorted(sp.scale.items(), reverse=True)) or f"0..{avail:g}"
            if key_entry.get("items"):
                ref_lines = "\n".join(
                    f"    ({it.get('label')}) {it.get('question', '')} | key points: {'; '.join(it.get('key_points', []))}"
                    for it in key_entry["items"]
                )
                detail = f"  Discrete scale [{scale_str}]. Reference key:\n{ref_lines}"
            elif key_entry.get("sequence_points"):
                ref_lines = "\n".join(f"    - {p}" for p in key_entry["sequence_points"])
                detail = f"  Discrete scale [{scale_str}]. Expected sequence points:\n{ref_lines}"
            else:
                b_src = key_source_text(answer_key, q_no)
                src_note = f"\n  Source passage: {b_src[:800]}" if b_src else ""
                detail = f"  Discrete scale [{scale_str}]. No key: judge against the question paper.{src_note}"
            schema_examples[q_no] = {
                "items": [{"item_label": "a", "candidate_answer": "...", "rationale": "...", "marks_awarded": avail}]
            }
        else:
            ceilings_str = ", ".join(f"{k}: max {v:g}" for k, v in sp.criteria_ceilings.items())
            bands_str = " | ".join(f"{k}: {v}" for k, v in sp.bands.items())
            caps_str = "; ".join(describe_hard_caps(sp)) or "none"
            src_txt = ""
            if (sp.task_type or "").lower() in ("summary", "theme") and (question_text or answer_key):
                src_txt = key_source_text(answer_key, q_no) or (source_text_for_question(q_no, question_text or "", question_id) if question_text else "")
            src_line = f"\n  Source text (for verbatim overlap): {src_txt[:700]}" if src_txt else ""
            audit_flags = ["attempted"] + [f for f in (cap_audit_flag(n, c) for n, c in caps_for_task(sp).items()) if f]
            audit_obj = {f: (True if f == "attempted" else False) for f in dict.fromkeys(audit_flags)}
            detail = f"  Criteria ceilings: [{ceilings_str}]\n  Bands: {bands_str}\n  Hard caps: {caps_str}{src_line}"
            schema_examples[q_no] = {
                "raw_subscores": {k: 0.0 for k in sp.criteria_ceilings},
                "criteria_reasoning": {k: {"marks": 0.0, "justification": "...", "evidence": "..."} for k in sp.criteria_ceilings},
                "strengths": ["..."],
                "weaknesses": ["..."],
                "examiner_reasoning": "2 sentences on the main strengths and weaknesses behind the criterion marks. Do NOT state a total mark or a band: the software adds the criteria, applies caps and reports the total.",
                "structural_audit": audit_obj,
                "student_answer": "verbatim excerpt of student's answer for this question",
            }
        q_blocks.append(f"### Question {q_no} [Mode {sp.mode} | {sp.task_type} | max {sp.max_mark:g}]\n{detail}")

    question_section = ""
    resolved_q_id = question_id or rubric_data.get("paper_id") or "General"
    if question_text:
        question_section = f"EXAM QUESTION PAPER ({resolved_q_id}):\n\"\"\"\n{question_text.strip()}\n\"\"\"\n\n"
    thematic_section = f"REFERENCE / THEMATIC CONTEXT:\n\"\"\"\n{thematic_context}\n\"\"\"\n\n" if thematic_context else ""

    return f"""You are performing Stage 4 Mode-Based Monolithic Evaluation on a full exam script.

{question_section}VERIFIED STUDENT TRANSCRIPT:
\"\"\"
{verified_transcript}
\"\"\"

EXTRACTED LINGUISTIC ERRORS (From Stage 3):
{error_json_str}

{thematic_section}EVALUATION RUBRIC & QUESTION MAP:
Subject: {rubric_data.get("subject", "English")}
Paper / Level: {rubric_data.get("class_level", rubric_data.get("question_type", "Standard"))}
Question ID: {resolved_q_id}
Total Marks (excluding Class Test): {total_marks:g}

{chr(10).join(q_blocks)}

TASK:
1. Evaluate EVERY question listed above in a single pass against its Mode (A/B/C), answer key, and rubric ceilings.
2. For Mode A, extract exact student answers/sequence only (do not score them; software verifies against the key).
3. For Mode B, judge each item on the rubric's discrete scale.
4. For Mode C, award criterion subscores in 0.5 steps up to each ceiling and provide structural_audit + student_answer excerpt.
5. If a question was NOT attempted anywhere in the transcript, set {{"attempted": false}} for that question key.

OUTPUT FORMAT:
Return ONLY a valid JSON object with `"question_evaluations"` mapping EVERY question number ({", ".join(active_specs.keys())}) to its mode-specific object:
{{
  "subject": "{rubric_data.get("subject", "English")}",
  "question_id": "{resolved_q_id}",
  "question_evaluations": {json.dumps(schema_examples, ensure_ascii=False, indent=2)},
  "overall_feedback": "Constructive 2-3 sentence summary.",
  "actionable_recommendations": ["Action step 1", "Action step 2"]
}}
"""


def build_stage4_prompt(
    verified_transcript: str,
    error_list: Dict[str, Any],
    rubric_data: Dict[str, Any],
    thematic_context: Optional[str] = None,
    question_text: Optional[str] = None,
    question_id: Optional[str] = None,
    answer_key: Optional[Dict[str, Any]] = None,
    calibration_gates: bool = False,
    excluded_questions: Optional[Set[str]] = None,
) -> str:
    """Build the Stage 4 Rubric Evaluation prompt with question matching."""
    error_json_str = _format_compact_errors(error_list)

    if rubric_is_mode_based(rubric_data):
        return _build_mode_based_monolithic_prompt(
            verified_transcript=verified_transcript,
            error_json_str=error_json_str,
            rubric_data=rubric_data,
            answer_key=answer_key or {},
            thematic_context=thematic_context,
            question_text=question_text,
            question_id=question_id,
            calibration_gates=calibration_gates,
            excluded_questions=excluded_questions,
        )

    criteria_lines = []
    for c in rubric_data.get("criteria", []):
        criteria_lines.append(f"- ID: {c.get('id')}, Name: {c.get('name')}, Max Marks: {c.get('max_marks')}")
        criteria_lines.append(f"  Description: {c.get('description', '')}")
    rubric_criteria_text = "\n".join(criteria_lines)

    penalties = rubric_data.get("penalties", {})
    penalty_lines = [
        f"- Spelling error deduction: {penalties.get('spelling_error_deduction', 0.25)} per error",
        f"- Grammar error deduction: {penalties.get('grammar_error_deduction', 0.5)} per error",
        f"- Max linguistic deduction cap: {penalties.get('max_linguistic_deduction', 2.0)}"
    ]
    penalty_guidelines_text = "\n".join(penalty_lines)

    thematic_context_section = ""
    if thematic_context:
        thematic_context_section = f"REFERENCE / THEMATIC TEXTBOOK CONTEXT (RAG):\n\"\"\"\n{thematic_context}\n\"\"\"\n"

    question_section = ""
    resolved_q_id = question_id or "General"
    if question_text:
        question_section = (
            f"EXAM QUESTION / PROMPT ({resolved_q_id}):\n"
            f"\"\"\"\n"
            f"{question_text.strip()}\n"
            f"\"\"\"\n\n"
        )

    return STAGE4_PROMPT_TEMPLATE.format(
        question_section=question_section,
        question_id=resolved_q_id,
        verified_transcript=verified_transcript,
        error_list_json=error_json_str,
        subject=rubric_data.get("subject", "General"),
        question_type=rubric_data.get("question_type", "Standard"),
        total_marks=rubric_data.get("total_marks", 10.0),
        rubric_criteria_text=rubric_criteria_text,
        penalty_guidelines_text=penalty_guidelines_text,
        thematic_context_section=thematic_context_section
    )
