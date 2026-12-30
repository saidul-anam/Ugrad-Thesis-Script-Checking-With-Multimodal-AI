import json
from typing import Optional, Dict, Any
from PIL import Image
from src.engine.base_engine import BaseVLMEngine


class MockGemmaEngine(BaseVLMEngine):
    """
    Mock / Simulation Engine for Gemma 4 31B IT.
    Produces deterministic, structured responses for all 4 pipeline stages
    to enable fast local pipeline development and testing without GPU or model weights.
    """

    def __init__(self, model_id: str = "mock-google/gemma-4-31b-it"):
        self.model_id = model_id
        self.context_window = 16384
        self.max_context_window = 16384
        self.last_usage = {}

    def _update_mock_usage(self, prompt: str, response: str):
        prompt_tokens = max(120, len(prompt.split()) * 2 + 256)
        comp_tokens = max(45, len(response.split()) * 2)
        total_tokens = prompt_tokens + comp_tokens
        self.last_usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "total_tokens": total_tokens,
            "context_window": self.context_window
        }

    def generate_multimodal(
        self,
        image: Image.Image,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.1,
        max_new_tokens: int = 3072,
        thinking_mode: bool = False,
        **kwargs: Any
    ) -> str:
        prompt_lower = prompt.lower()

        # Stage 3b (evidence gate) simulations: must precede the Stage 1 branch
        if "exactly one line of handwriting" in prompt_lower:
            resp = "mock line of handwriting text"
            self._update_mock_usage(prompt, resp)
            return resp
        if "bounding box of the handwritten line" in prompt_lower:
            resp = '{"bbox": [100, 50, 140, 950]}'
            self._update_mock_usage(prompt, resp)
            return resp
        if "either option a or option b" in prompt_lower:
            resp = '{"choice": "NEITHER", "confidence": 0.5, "reason": "mock"}'
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 1: Verbatim Transcription Simulation
        if "transcribe every word exactly as written" in prompt_lower or "stage 1" in prompt_lower or "verbatim" in prompt_lower:
            resp = (
                "১. উদ্দীপকে বর্নিত বিষয়টি আমাদের সমাজের একটি গুরুত্বপূর্ন সমস্যাকে তুলে ধরে।\n"
                "লেখক এখানে সমাজ সংস্কারের প্রয়োজনীয়তার কথা উল্লেখ করেছেন।\n"
                "তিনি বলেন, কুসংস্কার দূর না হলে জাতি [unclear: উন্নতি] করতে পারবে না।\n"
                "কিন্তু আধুনিক যুগে মানুষ এখনো [illegible] রীতিনীতি মেনে চলছে।\n"
                "পরিশেষে বলা যায় যে, সমাজ পরিবর্তনের জন্য যুব সমাজের অবদান অপরিসিম।"
            )
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 2: Autocorrection Verification Simulation
        if "autocorrection" in prompt_lower or "cross-check" in prompt_lower or "stage 2" in prompt_lower:
            resp = json.dumps({
                "verified_transcript": (
                    "১. উদ্দীপকে বর্নিত বিষয়টি আমাদের সমাজের একটি গুরুত্বপূর্ন সমস্যাকে তুলে ধরে।\n"
                    "লেখক এখানে সমাজ সংস্কারের প্রয়োজনীয়তার কথা উল্লেখ করেছেন।\n"
                    "তিনি বলেন, কুসংস্কার দূর না হলে জাতি [unclear: উন্নতি] করতে পারবে না।\n"
                    "কিন্তু আধুনিক যুগে মানুষ এখনো [illegible] রীতিনীতি মেনে চলছে।\n"
                    "পরিশেষে বলা যায় যে, সমাজ পরিবর্তনের জন্য যুব সমাজের অবদান অপরিসিম।"
                ),
                "silent_corrections_fixed": [
                    {
                        "stage1_output": "বর্ণিত",
                        "actual_handwritten": "বর্নিত",
                        "reason": "Stage 1 silently corrected the student's spelling error বর্নিত to standard বর্ণিত.",
                        "context_snippet": "উদ্দীপকে বর্নিত বিষয়টি"
                    },
                    {
                        "stage1_output": "গুরুত্বপূর্ণ",
                        "actual_handwritten": "গুরুত্বপূর্ন",
                        "reason": "Stage 1 silently corrected র্ন to র্ণ.",
                        "context_snippet": "একটি গুরুত্বপূর্ন সমস্যাকে"
                    }
                ],
                "total_corrections_count": 2,
                "verification_notes": "Identified and reverted 2 silent spelling normalizations made during initial VLM transcription pass."
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 0b: Teacher Mark Extraction Simulation
        if "red-ink numeric marks" in prompt_lower or "teacher mark" in prompt_lower or "stage 0b" in prompt_lower or "numeric marks written in red ink" in prompt_lower:
            resp = json.dumps([
                {
                    "question_no": "1",
                    "mark_value": "7/10",
                    "location": "margin next to answer 1"
                }
            ], ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        resp = "Mock multimodal response for Gemma 4 31B IT."
        self._update_mock_usage(prompt, resp)
        return resp

    def generate_text(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        top_p: float = 0.1,
        max_new_tokens: int = 3072,
        thinking_mode: bool = False,
        **kwargs: Any
    ) -> str:
        prompt_lower = prompt.lower()

        # Stage 4 rubric-driven mode prompts (must precede the generic modular branch)
        if "mode a (item-scored)" in prompt_lower:
            if "student_sequence" in prompt_lower:
                resp = json.dumps({"student_sequence": ["c", "h", "j", "a", "e", "d", "g", "i", "f", "b"], "notes": "mock"})
            else:
                resp = json.dumps({"items": [{"item_label": l, "candidate_answer": "iii"} for l in "abcde"], "notes": "mock"})
            self._update_mock_usage(prompt, resp)
            return resp
        if "mode b (point-scored)" in prompt_lower:
            resp = json.dumps({"items": [{"item_label": l, "candidate_answer": "mock", "marks_awarded": 1.5, "rationale": "mock"} for l in "abcde"], "notes": "mock"})
            self._update_mock_usage(prompt, resp)
            return resp
        if "mode c (band-scored)" in prompt_lower:
            resp = json.dumps({
                "raw_subscores": {"context_content_data": 2.5, "organization_cohesion": 2.0, "structure_format_brevity": 2.0, "language_mechanics": 1.5, "originality_comparisons_paraphrase": 1.5},
                "criterion_evidence": {"context_content_data": "mock quote"},
                "structural_audit": {"verbatim_copy_suspected": False,
                                     "exceeds_length_limit": False, "external_facts_or_personal_opinions": False, "attempted": True},
                "frequent_errors": ["subject-verb agreement"], "positive_aspects": ["relevant content"],
                "feedback_summary": "Mock feedback."
            })
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 4 Modular Question Evaluation Simulation
        if "evaluating an individual question answer" in prompt_lower or "exam question context" in prompt_lower or "stage 4 modular" in prompt_lower:
            resp = json.dumps({
                "q_no": "1(A)",
                "max_marks": 10.0,
                "content_raw_score": 8.5,
                "linguistic_deductions": 0.5,
                "awarded_marks": 8.0,
                "strengths": ["Direct and relevant answer", "Appropriate context provided"],
                "weaknesses": ["Minor punctuation inconsistency"],
                "examiner_feedback": "Well structured answer addressing the prompt clearly."
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 4 Mode-Based Monolithic Evaluation Simulation (dynamic across any rubric's question blocks)
        if "mode-based monolithic evaluation" in prompt_lower:
            import re as _re
            q_evals = {}
            for m in _re.finditer(r"### Question ([^\s\[]+) \[Mode ([ABC]) \| ([^|\]]+)", prompt):
                q_no, mode_char = m.group(1).strip(), m.group(2).strip()
                if mode_char == "A":
                    block_tail = prompt[m.end():m.end() + 600]
                    if "rearrangement" in block_tail.lower():
                        q_evals[q_no] = {"student_sequence": ["c", "h", "a", "e", "d", "g", "f", "b"]}
                    else:
                        q_evals[q_no] = {"items": [{"item_label": l, "candidate_answer": "iii"} for l in "abcde"]}
                elif mode_char == "B":
                    q_evals[q_no] = {
                        "items": [
                            {"item_label": l, "candidate_answer": "mock", "rationale": "mock", "marks_awarded": 1.5}
                            for l in "abcde"
                        ]
                    }
                else:
                    q_evals[q_no] = {
                        "raw_subscores": {
                            "context_content_data": 2.5,
                            "organization_cohesion": 2.0,
                            "structure_format_brevity": 2.0,
                            "language_mechanics": 1.5,
                            "originality_comparisons_paraphrase": 1.5,
                        },
                        "criteria_reasoning": {
                            "context_content_data": {"marks": 2.5, "justification": "mock", "evidence": "mock"}
                        },
                        "strengths": ["relevant content"],
                        "weaknesses": ["minor errors"],
                        "examiner_reasoning": "Mock monolithic mode C judgement.",
                        "structural_audit": {"attempted": True, "off_topic": False},
                        "student_answer": "Mock student composition response with enough words to pass checks.",
                    }
            resp = json.dumps({
                "subject": "English",
                "question_id": "MOCK",
                "question_evaluations": q_evals,
                "overall_feedback": "Mock mode-based monolithic evaluation completed.",
                "actionable_recommendations": ["Review deducted items."],
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 4 Monolithic Rubric Evaluation Simulation
        if "stage 4 rubric" in prompt_lower or "rubric-based evaluation" in prompt_lower or "evaluation rubric:" in prompt_lower:
            resp = json.dumps({
                "subject": "English" if "english" in prompt_lower else "Bangla",
                "question_type": "HSC Reading & Writing" if "english" in prompt_lower else "Creative Question (সৃজনশীল প্রশ্ন - গ/ঘ)",
                "criteria_scores": [
                    {
                        "criterion_id": "c1",
                        "criterion_name": "Content & Relevance",
                        "max_marks": 5.0,
                        "awarded_marks": 4.5,
                        "justification": "Good understanding and clear response.",
                        "strengths": ["Direct answer"],
                        "weaknesses": []
                    }
                ],
                "content_raw_score": 4.5,
                "linguistic_penalty": 0.5,
                "final_score": 4.0,
                "total_max_marks": 5.0,
                "percentage": 80.0,
                "overall_feedback": "Well written response.",
                "actionable_recommendations": ["Maintain accuracy."]
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 3: Error Extraction Simulation
        if "stage 3 error extraction" in prompt_lower or "error extraction" in prompt_lower or "error catalog" in prompt_lower:
            resp = json.dumps({
                "errors": [
                    {
                        "error_type": "spelling",
                        "erroneous_text": "বর্নিত",
                        "suggested_correction": "বর্ণিত",
                        "context_sentence": "উদ্দীপকে বর্নিত বিষয়টি আমাদের সমাজের একটি গুরুত্বপূর্ন সমস্যাকে তুলে ধরে।",
                        "explanation": "বাংলা বানানের নিয়ম অনুযায়ী রেফের পর ণ-ত্ব বিধান অনুসারে মূর্ধন্য-ণ (র্ণ) ব্যবহৃত হবে।"
                    },
                    {
                        "error_type": "spelling",
                        "erroneous_text": "গুরুত্বপূর্ন",
                        "suggested_correction": "গুরুত্বপূর্ণ",
                        "context_sentence": "আমাদের সমাজের একটি গুরুত্বপূর্ন সমস্যাকে তুলে ধরে।",
                        "explanation": "পূর্ণ বানানে দীর্ঘ-ঊ ও মূর্ধন্য-ণ (র্ণ) প্রযোজ্য।"
                    },
                    {
                        "error_type": "spelling",
                        "erroneous_text": "অপরিসিম",
                        "suggested_correction": "অপরিসীম",
                        "context_sentence": "যুব সমাজের অবদান অপরিসিম।",
                        "explanation": "সীম বানানে দীর্ঘ-ঈ কার (সী) ব্যবহৃত হয়।"
                    }
                ],
                "spelling_error_count": 3,
                "grammar_error_count": 0,
                "syntax_error_count": 0,
                "punctuation_error_count": 0,
                "total_error_count": 3,
                "linguistic_summary": "The student shows good structural sentence formation but struggles with Bangla Natwa-Bidhan and vowel length (ঈ-কার/ঊ-কার) spellings."
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        # Stage 4: Rubric Evaluation Simulation
        if "rubric" in prompt_lower or "grading" in prompt_lower or "stage 4" in prompt_lower:
            resp = json.dumps({
                "subject": "Bangla",
                "question_type": "Creative Question (সৃজনশীল প্রশ্ন - গ/ঘ)",
                "criteria_scores": [
                    {
                        "criterion_id": "knowledge",
                        "criterion_name": "জ্ঞানমূলক (Knowledge / Recall)",
                        "max_marks": 2.0,
                        "awarded_marks": 2.0,
                        "justification": "উদ্দীপক ও মূল পাঠের প্রেক্ষাপট স্পষ্টভাবে চিহ্নিত করেছে।",
                        "strengths": ["সরাসরি মূলভাব উল্লেখ"],
                        "weaknesses": []
                    },
                    {
                        "criterion_id": "comprehension",
                        "criterion_name": "অনুধাবনমূলক (Comprehension)",
                        "max_marks": 2.0,
                        "awarded_marks": 1.75,
                        "justification": "সমাজ সংস্কারের প্রয়োজনীয়তা যথাযথভাবে ব্যাখ্যা করেছে।",
                        "strengths": ["ব্যাখ্যার গভীরতা সন্তোষজনক"],
                        "weaknesses": ["একটি বাক্য অসম্পূর্ণ রয়ে গেছে"]
                    },
                    {
                        "criterion_id": "application",
                        "criterion_name": "প্রয়োগমূলক (Application)",
                        "max_marks": 3.0,
                        "awarded_marks": 2.5,
                        "justification": "উদ্দীপকের ভাবার্থের সাথে প্রাসঙ্গিক আলোচনা যুক্ত করা হয়েছে।",
                        "strengths": ["উত্তম উদাহরণ উপস্থাপন"],
                        "weaknesses": ["তুলনামূলক বিশ্লেষণ আরও স্পষ্ট হতে পারত"]
                    },
                    {
                        "criterion_id": "higher_ability",
                        "criterion_name": "উচ্চতর দক্ষতা (Higher Order Synthesis)",
                        "max_marks": 3.0,
                        "awarded_marks": 2.25,
                        "justification": "যুব সমাজের ভূমিকা নিয়ে যৌক্তিক সিদ্ধান্ত টেনেছে।",
                        "strengths": ["স্পষ্ট উপসংহার"],
                        "weaknesses": ["বিশ্লেষণাত্মক যুক্তির গভীরতা বৃদ্ধি করা প্রয়োজন"]
                    }
                ],
                "content_raw_score": 8.5,
                "linguistic_penalty": 0.75,
                "final_score": 7.75,
                "total_max_marks": 10.0,
                "percentage": 77.5,
                "overall_feedback": "উত্তরটি বিষয়বস্তুর দিক থেকে বেশ গোছানো ও যুক্তিগ্রাহ্য। তবে ণ-ত্ব বিধান ও বানানের নির্ভুলতার দিকে আরও মনোযোগী হতে হবে।",
                "actionable_recommendations": [
                    "রেফের পর মূর্ধন্য-ণ এর ব্যবহার (বর্ণিত, গুরুত্বপূর্ণ) নিয়মিত অনুশীলন করুন।",
                    "বাক্যের ধারাবাহিকতা বজায় রেখে বিশ্লেষণ আরও সমৃদ্ধ করুন।"
                ]
            }, ensure_ascii=False, indent=2)
            self._update_mock_usage(prompt, resp)
            return resp

        resp = "Mock text response for Gemma 4 31B IT."
        self._update_mock_usage(prompt, resp)
        return resp

    def get_engine_info(self) -> Dict[str, Any]:
        return {
            "engine_type": "MockGemmaEngine",
            "model_id": self.model_id,
            "quantization": "simulated-4bit",
            "torch_dtype": "bfloat16",
            "gpu_name": "Simulated NVIDIA RTX 5090 (32GB VRAM)",
            "vram_allocated_gb": 18.2,
            "vram_reserved_gb": 20.0,
        }
