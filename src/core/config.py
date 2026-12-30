import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field

# Configure PyTorch CUDA Allocator early to prevent memory fragmentation
if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# Auto-load .env file if available
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # Minimal fallback parser if python-dotenv is not installed
    env_file = Path(".env")
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k and k not in os.environ:
                        os.environ[k] = v


class ModelConfig(BaseModel):
    model_id: str = Field("google/gemma-4-31b-it", description="Hugging Face model ID or local directory")
    torch_dtype: str = Field("bfloat16", description="Weight precision (bfloat16 / float16 / float32)")
    quantization: str = Field("4bit", description="Quantization mode ('4bit', '8bit', or 'none')")
    context_window: int = Field(16384, description="Maximum total sequence length (input + output)")
    engine_type: str = Field("cuda", description="Engine type: 'cuda', 'api', or 'mock'")
    api_url: Optional[str] = Field(None, description="Local or remote OpenAI-compatible API endpoint URL")
    device_map: str = Field("auto", description="Device placement strategy")
    trust_remote_code: bool = Field(True, description="Whether to allow remote code execution for custom models")
    use_flash_attention_2: bool = Field(False, description="Enable flash attention 2 if supported")
    attn_implementation: str = Field("sdpa", description="Attention implementation ('sdpa', 'flash_attention_2', 'eager')")



class DecodingConfig(BaseModel):
    temperature: float = Field(0.0, description="Sampling temperature (0.0 for greedy)")
    top_p: float = Field(0.1, description="Nucleus sampling cutoff")
    max_new_tokens: int = Field(4096, description="Maximum new generation tokens")
    do_sample: bool = Field(False, description="Whether sampling is active (False for greedy)")
    thinking_mode: bool = Field(False, description="Ablation flag for reasoning/thinking mode (global fallback)")


class RagConfig(BaseModel):
    enabled: bool = True
    thematic_context_dir: str = "configs/context/"


class PipelineStageConfig(BaseModel):
    stage0b_teacher_marks: bool = Field(True, description="Whether to execute Stage 0b red-ink teacher mark extraction")
    stage1_verbatim: bool = True
    stage2_verification: bool = True
    enable_vlm_stage2: bool = Field(True, description="Enable VLM Stage 2 verification when conditional triggers fire")
    stage2_conditional: bool = Field(True, description="Enable 5-point cascaded page routing for Stage 2")
    stage3_error_extraction: bool = True
    stage4_rubric_evaluation: bool = True
    line_reconciliation: bool = Field(
        True,
        description="Stage 2b: re-read every text line as a crop and resolve disagreements with the page "
                    "transcript by order-debiased forced choice on the crop (src/pipeline/line_reconciler.py)"
    )
    line_read_batch_size: int = Field(
        1,
        description="Stage 2b: line crops read per model call (one padded generate call, or concurrent requests on "
                    "an API server). 1 = one call per line, as in every benchmark before 2026-10-22"
    )
    legacy_text_rules: bool = Field(
        False,
        description="Ablation only: re-enable the text-pattern rules (Stage 2.5 strike grounding, stutter->strike "
                    "collision regexes, lexicon pen-lift stitching, Stage 2 hand-written patch filters). They change "
                    "the transcript without visual evidence and raised CER on SE_10_Q1 (docs/EXTRACTION_FIXES_2026-10-06.md)."
    )
    segmentation_llm_recovery: bool = Field(
        False,
        description="Ablation only: let the model place question boundaries (delayed-header micro-call and "
                    "transition recovery) on top of the deterministic segmenter. Off by default so that "
                    "re-segmenting the same transcript always gives the same answers (src/pipeline/answer_segmenter.py)"
    )
    prompt_question_vocab: bool = Field(
        True,
        description="List the question paper's words in the Stage 1 and Stage 2 prompts as a reading aid. "
                    "Ablation: false, to measure whether the list pushes the model toward dictionary words "
                    "(docs/EXTRACTION_NEXT_STEPS.md step 2). The vocabulary still feeds the CPU checks either way."
    )
    stage2_compact_output: bool = Field(
        True,
        description="Leave out of the Stage 2 reply the fields that no decision reads (per-patch confidence, page "
                    "verification_notes), to shorten generation. On the 56 dev pages: same CER, Stage 2 ~17% faster "
                    "(docs/PIPELINE_REVIEW_2026-10.md). context_anchor stays: it picks which occurrence of a "
                    "repeated word gets patched. Ablation: false."
    )
    stage1_thinking_mode: bool = Field(False, description="Stage 1 verbatim thinking mode (keep False to prevent transcript corruption)")
    stage2_thinking_mode: bool = Field(False, description="Stage 2 verification thinking mode (structured reasoning in JSON reason field)")
    stage3b_thinking_mode: bool = Field(True, description="Stage 3b evidence arbitration thinking mode (deep allograph deliberation)")
    stage4_thinking_mode: bool = Field(False, description="Stage 4 rubric evaluation thinking mode (analytical criteria deliberation)")
    stage4_calibration_gates: bool = Field(
        False,
        description="Ablation: apply each rubric's `calibration_gates` block (the hand-set error-density, story "
                    "baseline and verbatim-overlap gates of docs/NCTB_Standard_Evaluation_Rubric_Guide.md section 4)."
    )
    stage4_max_new_tokens: int = Field(2048, description="Upper token budget for Stage 4 rubric generation")
    stage4_generation_timeout_sec: float = Field(180.0, description="Hard timeout for Stage 4 generation in seconds")
    rag: RagConfig = Field(default_factory=RagConfig)
    cache_intermediate_stages: bool = True
    output_dir: str = "outputs/extracted"
    parallel_workers: int = Field(1, description="Number of concurrent workers for page extraction (1=serial, >1=parallel)")


class ArbitrationWeights(BaseModel):
    """Logistic fusion weights. Provisional defaults; overwrite with values fitted by scripts/evaluate_arbitration.py --fit."""
    bias: float = Field(-0.3, description="Intercept (negative => default leans GENUINE when no evidence)")
    phonetic: float = Field(0.6, description="Weight of (1 - phonetic plausibility)")
    writer: float = Field(1.2, description="Weight of the per-writer learned confusion prior")
    consensus: float = Field(2.0, description="Weight of augmented re-read agreement signal")
    forced_choice: float = Field(2.4, description="Weight of the forced-choice crop verdict")


class ArbitrationConfig(BaseModel):
    """Stage 3b: evidence-fused handwriting ambiguity gate."""
    mode: str = Field("evidence", description="'evidence' (new gate), 'legacy' (single whole-page VLM call), or 'off'")
    max_token_edits: int = Field(2, description="Max character edits between read/intended token to be gated")
    use_bbox_localization: bool = Field(True, description="Ask the VLM for the line bounding box before projection fallback")
    localization_min_ratio: float = Field(0.6, description="Min fuzzy match between crop transcription and context to accept a crop")
    projection_search_window: int = Field(3, description="Lines searched either side of the expected line position")
    crop_pad_px: int = Field(14)
    crop_min_height_px: int = Field(96, description="Crops shorter than this are upscaled 2x")
    consensus_samples: int = Field(1, description="Number of augmented re-reads per crop (1=deterministic, >1=multi-sample)")
    consensus_use_sampling_variant: bool = Field(False, description="Use one temperature-sampled variant among the re-reads")
    consensus_temperature: float = Field(0.0)
    consensus_parallel_workers: int = Field(1, description="Concurrency for consensus re-reads (1=serial, >1=parallel)")
    writer_profile_min_count: int = Field(2, description="Min observations of a confusion pair before it counts")
    threshold_ambiguity: float = Field(0.65, description="score >= => HANDWRITING_AMBIGUITY")
    threshold_genuine: float = Field(0.35, description="score <= => GENUINE_ERROR; between => UNCERTAIN")
    save_crops: bool = Field(True)
    max_visual_crops: int = Field(45, description="Max visual crop VLM calls per script to bound runtime")
    max_crops_per_question: int = Field(6, description="Max visual crops per question section to prevent early starvation")
    lexicon_scan: bool = Field(False, description="Also gate non-dictionary tokens Stage 3 did not flag (dictionary lookup, no letter rules)")
    weights: ArbitrationWeights = Field(default_factory=ArbitrationWeights)


class PipelineConfig(BaseModel):
    model: ModelConfig = Field(default_factory=ModelConfig)
    decoding: DecodingConfig = Field(default_factory=DecodingConfig)
    pipeline: PipelineStageConfig = Field(default_factory=PipelineStageConfig)
    arbitration: ArbitrationConfig = Field(default_factory=ArbitrationConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "PipelineConfig":
        if not os.path.exists(path):
            return cls()
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return cls(**data)


def load_config(config_path: Optional[str] = None) -> PipelineConfig:
    """Load configuration from specified path or default locations."""
    default_locations = [
        config_path,
        "configs/pipeline_config.yaml",
        "configs/default.yaml"
    ]
    for loc in default_locations:
        if loc and os.path.exists(loc):
            return PipelineConfig.from_yaml(loc)
    return PipelineConfig()
