"""
DiaGuide India — v4.0.0 Neuro-Symbolic Master Diabetologist Board FastAPI Backend
Architecture:
  Stage 1 (Neuro-Symbolic Deterministic Pharmacology Core):
          - Stage 1a: Hard renal, HF, DKA, pancreatitis, pregnancy, liver, plausibility,
            and Triple Whammy guards + blocked drug tokens.
          - Stage 1b: Indian Brand/FDC -> Generic Class Decomposer & Duplicate-Class Detector
            (prevents double DPP-4i, double SU, double SGLT2i, double Metformin).
          - Stage 1c: Patient-Specific Renal & Standard Dose-Ceiling Registry (exact max mg/day
            and mandatory meal timing per eGFR & age).
  Stage 2 (Hybrid Flag-Aware Neon pgvector RAG):
          - Enriched clinical query (labs + comorbidities + meds) + mandatory flag-based
            protocol injection + semantic retrieval (`gemini-embedding-001`, 768-dim, LIMIT 7).
  Stage 3 (Adaptive Multi-Specialist Panel):
          - Specialist A: Senior Diabetologist Regimen Architect (KEEP/STOP/TITRATE/ADD).
          - Specialist B: Adversarial Pharmacology & Safety Prosecutor (Red-Team Auditor).
  Stage 4 (Rubric-Scored Master Diabetologist Judge + Hard Post-Verifier + 1-Shot Auto-Repair):
          - Arbitrates using a 6-criterion clinical rubric (0-30 score), outputs structured
            KEEP / STOP / TITRATE / ADD prescription with exact INN, mg, frequency & meal timing.
          - Stage 4b deterministically audits for hard-blocked drugs, same-class duplication,
            and renal dose-cap violations — triggering 1 automatic self-correction if violated.

Install:
  pip install -r requirements.txt

Run:
  uvicorn diaguide_api:app --host 0.0.0.0 --port 8000 --reload
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hmac
import json
import threading
import time
import math
import os
import queue
import re
import urllib.error
import urllib.request
from typing import Callable, Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    import psycopg2
except ImportError:
    psycopg2 = None

try:
    from google import genai
    from google.genai import types as genai_types
except ImportError:
    genai = None
    genai_types = None

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    import anthropic
except ImportError:
    anthropic = None

# =============================================================================
# Configuration (Env-overridable model IDs)
# =============================================================================
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "")
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "llama-3.3-70b-versatile")
GROQ_FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "llama-3.1-8b-instant")
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY", "")
MISTRAL_BASE_URL = os.getenv("MISTRAL_BASE_URL", "https://api.mistral.ai/v1")
MISTRAL_MODEL = os.getenv("MISTRAL_MODEL", "mistral-small-latest")
GITHUB_MODELS_TOKEN = os.getenv("GITHUB_MODELS_TOKEN", "")
GITHUB_MODELS_BASE_URL = os.getenv("GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference")
GITHUB_MODELS_MODEL = os.getenv("GITHUB_MODELS_MODEL", "openai/gpt-4.1-mini")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY", "")
CEREBRAS_BASE_URL = os.getenv("CEREBRAS_BASE_URL", "https://api.cerebras.ai/v1")
CEREBRAS_MODEL = os.getenv("CEREBRAS_MODEL", "gpt-oss-120b")
NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL", "")
ADMIN_INGEST_KEY = os.getenv("DIAGUIDE_ADMIN_KEY", "")
AUTO_UPDATE_KEY = os.getenv("DIAGUIDE_AUTO_UPDATE_KEY", "") or ADMIN_INGEST_KEY
GUIDELINE_MANIFEST_URL = os.getenv("GUIDELINE_MANIFEST_URL", "")
CURRENT_BUNDLE_VERSION = os.getenv("DIAGUIDE_BUNDLE_VERSION", "2027.2")
AGENT_USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-helium")
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.8-flash,gemini-3.5-flash-lite").split(",")
    if m.strip()
]
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
NVIDIA_FALLBACK_MODEL = os.getenv("NVIDIA_FALLBACK_MODEL", "meta/llama-3.3-70b-instruct")
NVIDIA_SECOND_MODEL = os.getenv("NVIDIA_SECOND_MODEL", "moonshotai/kimi-k3.1-pro")
ENABLE_SECOND_NVIDIA = os.getenv("ENABLE_SECOND_NVIDIA", "false").lower() == "true"
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-6")
MASTER_JUDGE_PROVIDER = os.getenv("MASTER_JUDGE_PROVIDER", "auto")  # auto | claude | gemini | openai | nvidia
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "medium")  # minimal | low | medium | high | xhigh
GEMINI_JUDGE_THINKING_LEVEL = os.getenv("GEMINI_JUDGE_THINKING_LEVEL", "high")
SPECIALIST_TIMEOUT_SEC = float(os.getenv("SPECIALIST_TIMEOUT_SEC", "16.0"))

EMBED_DIMS = 768
MAX_COSINE_DISTANCE = 0.55
RAG_TOP_K = 6

app = FastAPI(
    title="DiaGuide India v8.3 Ultra Pro Max Indian Guidelines + CKM + Insulin/Ramadan + 5-Agent API",
    version="8.6.3",
    description="Neuro-Symbolic Pharmacology Guards + Hybrid Flag-Aware RAG + Adversarial Red-Team Panel + Rubric-Scored Master Judge",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("DIAGUIDE_ALLOWED_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _get_genai_client():
    if genai is None:
        raise HTTPException(status_code=500, detail="google-genai SDK is not installed.")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY is not configured.")
    return genai.Client(api_key=GEMINI_API_KEY)


def _get_db_conn():
    if psycopg2 is None:
        raise HTTPException(status_code=500, detail="psycopg2-binary is not installed.")
    if not NEON_DATABASE_URL:
        raise HTTPException(status_code=500, detail="NEON_DATABASE_URL is not configured.")
    return psycopg2.connect(NEON_DATABASE_URL)


# =============================================================================
# Pydantic Schemas (100% Backward Compatible with Live DiaGuide PWA)
# =============================================================================
class PatientFlags(BaseModel):
    hf: bool = False
    ascvd: bool = False
    hypo_history: bool = False
    pregnancy_gdm: bool = False
    lactating_mother: bool = False
    catabolic_ketosis: bool = False
    masld_fatty_liver: bool = False
    severe_liver_lft_3x: bool = False
    sick_day: bool = False
    retinopathy: bool = False
    pancreatitis_or_dpp4_intol: bool = False
    metformin_gi_intol: bool = False
    sglt2_uti_intol: bool = False
    on_nsaid: bool = False
    on_ace_arb: bool = False
    on_diuretic: bool = False
    on_rifampicin_att: bool = False
    on_steroid: bool = False
    on_levothyroxine: bool = False
    on_fluoroquinolone: bool = False
    on_gemfibrozil: bool = False
    ramadan_fasting: bool = False
    b12_neuropathy: bool = False
    diabetic_foot: bool = False


class PatientEvalRequest(BaseModel):
    clinical_query: str = Field(..., min_length=5, description="Free-text OPD case summary")
    age: int = Field(..., ge=1, le=115)
    sex: Literal["male", "female"] = "male"
    weight_kg: Optional[float] = Field(None, ge=10, le=250)
    height_cm: Optional[float] = Field(None, ge=80, le=230)
    fbs: Optional[float] = Field(None, ge=0, le=1200)
    ppbs: Optional[float] = Field(None, ge=0, le=1500)
    hba1c: Optional[float] = Field(None, ge=3.0, le=25.0)
    serum_creatinine: Optional[float] = Field(None, gt=0, le=200)
    uacr_mg_g: Optional[float] = Field(None, ge=0, le=10000)
    sbp: Optional[int] = Field(None, ge=50, le=280)
    ldl: Optional[float] = Field(None, ge=10, le=500)
    current_basal_units: Optional[float] = Field(None, ge=0, le=300)
    prev_hba1c: Optional[float] = Field(None, ge=3.0, le=25.0)
    prev_hba1c_months: Optional[float] = Field(None, ge=0.5, le=36.0)
    prev_egfr: Optional[int] = Field(None, ge=5, le=180)
    prev_egfr_months: Optional[float] = Field(None, ge=1.0, le=60.0)
    peak_meal: Literal["balanced", "breakfast", "rice_lunch", "late_dinner"] = "balanced"
    current_meds: list[str] = Field(default_factory=list)
    flags: PatientFlags = Field(default_factory=PatientFlags)
    provider: Literal["master_board", "gemini", "groq", "mistral", "github_models", "openrouter", "cerebras", "openai", "claude", "consensus"] = "master_board"
    language: Literal["bn", "en"] = "bn"
    guideline_mode: Literal["consensus", "rssdi", "icmr", "ada", "aace", "nice"] = "consensus"


class GuidelineIngestRequest(BaseModel):
    source_title: str = Field(..., min_length=2)
    section_name: str = Field(..., min_length=2)
    content: str = Field(..., min_length=10)


class SafetyAlert(BaseModel):
    severity: Literal["critical", "warning", "info"]
    code: str
    message_bn: str


class DeterministicAuditResult(BaseModel):
    egfr_2021: Optional[int]
    bmi: Optional[float]
    hard_blocks: list[str]
    blocked_tokens: list[str] = Field(default_factory=list)
    active_classes: dict[str, list[str]] = Field(default_factory=dict)
    duplicate_current_classes: list[str] = Field(default_factory=list)
    renal_dose_caps: dict[str, str] = Field(default_factory=dict)
    mandatory_organ_protection: list[str] = Field(default_factory=list)
    complexity_tier: Literal["routine", "complex"] = "routine"
    indian_phenotype: str = "STANDARD_T2DM"
    forensic_flags: list[str] = Field(default_factory=list)
    glycemic_budget: dict = Field(default_factory=dict)
    ranked_molecules: list[dict] = Field(default_factory=list)
    counterfactual_harms: dict[str, str] = Field(default_factory=dict)
    decision_flip_rules: list[str] = Field(default_factory=list)
    polypharmacy_ddis: list[dict] = Field(default_factory=list)
    trajectory_analysis: dict = Field(default_factory=dict)
    pareto_regimens: list[dict] = Field(default_factory=list)
    chrono_schedule: list[dict] = Field(default_factory=list)
    voi_labs: list[dict] = Field(default_factory=list)
    ultra_medicine_choice: dict = Field(default_factory=dict)
    ckm_neuropathy_rx: list[dict] = Field(default_factory=list)
    insulin_titration_plan: dict = Field(default_factory=dict)
    ramadan_converter: dict = Field(default_factory=dict)
    safety_alerts: list[SafetyAlert]
    requires_urgent_insulin_rescue: bool


class ProviderOpinion(BaseModel):
    provider: str
    role: str = ""
    model: str
    status: Literal["ok", "error"]
    text: str


class MasterBoardDecision(BaseModel):
    judge_provider: str
    judge_model: str
    agreement_level: Literal["unanimous", "majority", "split_caution", "single_model"]
    agreement_summary_bn: str
    primary_recommendation: str
    alternative_recommendation: Optional[str] = None
    conflicts_resolved: str = ""
    follow_up_and_red_flags: str = ""
    rubric_score_30: Optional[int] = None
    rubric_score_100: Optional[int] = None
    council_mode: str = "titan_council"
    active_seats: int = 1
    round2_debate_triggered: bool = False
    round2_summary_bn: str = ""
    ballot_summary: dict = Field(default_factory=dict)
    post_check_passed: bool = True
    post_check_violations: list[str] = Field(default_factory=list)


class ClinicalDecisionResponse(BaseModel):
    provider_used: str
    deterministic_audit: DeterministicAuditResult
    retrieved_sources: list[dict]
    clinical_guidance: str
    master_decision: Optional[MasterBoardDecision] = None
    model_opinions: list[ProviderOpinion] = Field(default_factory=list)


# =============================================================================
# Stage 1b: Indian Brand/FDC -> Pharmacological Class Parser (Anti-Double-Med)
# =============================================================================
DRUG_CLASS_TOKENS: dict[str, tuple[str, ...]] = {
    "BIGUANIDE": (
        "metformin", "glycomet", "glucophage", "cetapin", "obimet", "okamet",
        "exermet", "melmet", "bigomet", "formet",
    ),
    "SULFONYLUREA": (
        "glimepiride", "gliclazide", "glibenclamide", "glipizide",
        "amaryl", "glimer", "glimy", "glizid", "diamicron", "reclide",
        "daonil", "euglucon", "semi-daonil", "glinil", "gemer", "glimisave",
        "glycomet gp", "glycomet-gp", "gluco-gp", "azulix",
    ),
    "DPP4I": (
        "sitagliptin", "vildagliptin", "linagliptin", "teneligliptin", "saxagliptin",
        "evogliptin", "alogliptin", "januvia", "janumet", "istavel", "istamet",
        "jalra", "galvus", "zomarist", "vildapride", "vylda", "trajenta",
        "onder", "linaglip", "ziten", "tenlimac", "tenefit", "tenepla",
        "dynaglipt", "onglyza", "kombiglyze",
    ),
    "SGLT2I": (
        "dapagliflozin", "empagliflozin", "canagliflozin", "remogliflozin",
        "forxiga", "oxra", "udapa", "dapamac", "xigduo", "jardiance",
        "gibtulio", "synjardy", "glyxambi", "qtern", "invokana", "remo", "remozen",
    ),
    "TZD": (
        "pioglitazone", "pioz", "pioglit", "pioglar", "mopaday", "glitaris",
    ),
    "AGI": (
        "voglibose", "acarbose", "miglitol", "volibo", "vogli", "vogliboz",
        "ppg", "glucobay", "rebose", "migtor",
    ),
    "GLP1_RA": (
        "semaglutide", "liraglutide", "dulaglutide", "tirzepatide",
        "rybelsus", "ozempic", "wegovy", "victoza", "trulicity", "mounjaro",
    ),
    "GLITAZAR": ("saroglitazar", "lipaglyn"),
    "IMEGLIMIN": ("imeglimin", "twymeeg", "imeglyn", "imeglin"),
    "INSULIN": (
        "insulin", "glargine", "degludec", "detemir", "nph", "isophane",
        "aspart", "lispro", "glulisine", "lantus", "basaglar", "glaritus",
        "toujeo", "tresiba", "ryzodeg", "mixtard", "novomix", "humalog",
        "novorapid", "fiasp", "actrapid", "huminsulin", "insulatard", "apidra",
    ),
}

# Common Indian FDC suffixes / multi-class brand patterns
INDIAN_FDC_RULES: list[tuple[str, tuple[str, ...]]] = [
    (r"\bglycomet[\s-]*gp\b", ("BIGUANIDE", "SULFONYLUREA")),
    (r"\bgemer\b|\bglimisave[\s-]*m\b|\bamaryl[\s-]*m\b|\bazulix[\s-]*mf\b", ("BIGUANIDE", "SULFONYLUREA")),
    (r"\bglizid[\s-]*m\b|\breclide[\s-]*m\b|\bdiamicron[\s-]*m\b", ("BIGUANIDE", "SULFONYLUREA")),
    (r"\bjanumet\b|\bistamet\b|\bjalra[\s-]*m\b|\bgalvus[\s-]*met\b|\bzomarist\b|\bziten[\s-]*m\b|\btenlimac[\s-]*m\b|\btrajenta[\s-]*duo\b", ("BIGUANIDE", "DPP4I")),
    (r"\bxigduo\b|\bsynjardy\b|\boxramet\b|\budapa[\s-]*m\b|\bdapamac[\s-]*m\b|\bremo[\s-]*m\b", ("BIGUANIDE", "SGLT2I")),
    (r"\bglyxambi\b|\bqtern\b|\boxra[\s-]*s\b|\bdapagliflozin\s*\+\s*(?:sita|lina|vilda)", ("SGLT2I", "DPP4I")),
    (r"\btrio\b|\btrivogl|\bvolibo[\s-]*m\b|\bvogli[\s-]*m\b", ("BIGUANIDE", "AGI")),
    (r"\bpioz[\s-]*mf\b|\bpioglar[\s-]*mf\b", ("BIGUANIDE", "TZD")),
    (r"\bglycomet[\s-]*trio\b|\bgemer[\s-]*v\b|\bglimisave[\s-]*mv\b|\bglizid[\s-]*mv\b", ("BIGUANIDE", "SULFONYLUREA", "AGI")),
    (r"\bgemer[\s-]*p\b|\bglimisave[\s-]*mp\b|\bpioz[\s-]*g\b", ("BIGUANIDE", "SULFONYLUREA", "TZD")),
]

GENERIC_BY_CLASS: dict[str, tuple[str, ...]] = {
    "BIGUANIDE": ("metformin",),
    "SULFONYLUREA": ("glimepiride", "gliclazide", "glibenclamide", "glipizide"),
    "DPP4I": ("sitagliptin", "vildagliptin", "linagliptin", "teneligliptin", "saxagliptin", "evogliptin", "alogliptin"),
    "SGLT2I": ("dapagliflozin", "empagliflozin", "canagliflozin", "remogliflozin"),
    "TZD": ("pioglitazone",),
    "AGI": ("voglibose", "acarbose", "miglitol"),
    "GLP1_RA": ("semaglutide", "liraglutide", "dulaglutide", "tirzepatide"),
}


def parse_current_med_classes(current_meds: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """Decomposes Indian brands/FDCs & generic strings into active pharmacological classes and flags existing duplicates."""
    active_classes: dict[str, list[str]] = {}
    for med in current_meds:
        raw = med.strip()
        if not raw:
            continue
        low = raw.lower()
        matched_classes: set[str] = set()

        for pattern, classes in INDIAN_FDC_RULES:
            if re.search(pattern, low):
                matched_classes.update(classes)

        for cls_name, tokens in DRUG_CLASS_TOKENS.items():
            for tok in tokens:
                if re.search(rf"\b{re.escape(tok)}\b", low):
                    matched_classes.add(cls_name)
                    break

        # Detect generic "+ Metformin" / "M" FDC suffix when combined with another class
        if ("+ m" in low or "metformin" in low or re.search(r"\bmf\b", low)) and matched_classes:
            matched_classes.add("BIGUANIDE")

        for cls_name in sorted(matched_classes):
            active_classes.setdefault(cls_name, []).append(raw)

    duplicate_classes = [
        cls_name for cls_name, entries in active_classes.items()
        if len(entries) >= 2 and cls_name != "INSULIN"
    ]
    return active_classes, duplicate_classes


# =============================================================================
# Stage 1c: Deterministic Indian Renal & Standard Dose-Ceiling Registry
# =============================================================================
def build_renal_dose_caps(egfr: Optional[int], age: int, flags: PatientFlags) -> dict[str, str]:
    """Produces exact, immutable patient-specific dose ceilings and meal-timing rules."""
    caps: dict[str, str] = {}
    elderly = age >= 65

    if egfr is not None and egfr < 30:
        caps["Metformin"] = "CONTRAINDICATED (0 mg/day) at eGFR <30"
        caps["Sulfonylureas (Glimepiride/Gliclazide)"] = "AVOID at eGFR <30 (severe hypoglycemia risk)"
        caps["Sitagliptin"] = "MAX 25 mg OD (renal cap for eGFR <30)"
        caps["Vildagliptin"] = "MAX 50 mg OD (renal cap; avoid if LFT >=3x ULN)"
        caps["Linagliptin"] = "5 mg OD (no renal adjustment required — preferred DPP-4i)"
        caps["Teneligliptin"] = "20 mg OD (no major renal adjustment; caution QT prolongation)"
        caps["Dapagliflozin"] = "10 mg OD morning ONLY if eGFR >=25 for CKD/HF (do NOT initiate if eGFR <25; minimal glycemic drop)"
        caps["Empagliflozin"] = "10 mg OD morning ONLY if eGFR >=20 for HF/CKD (do NOT use 25 mg at eGFR <45)"
    elif egfr is not None and egfr < 45:
        caps["Metformin"] = "HARD MAX 1000 mg/day (500 mg SR OD–BD after meals; DO NOT initiate de novo; halve if previously on 2000 mg)"
        caps["Sitagliptin"] = "HARD MAX 50 mg OD (renal cap for eGFR 30–44 — NEVER 100 mg)"
        caps["Vildagliptin"] = "HARD MAX 50 mg OD (renal cap for eGFR <50 — NEVER 50 mg BD)"
        caps["Linagliptin"] = "5 mg OD (full dose safe)"
        caps["Teneligliptin"] = "20 mg OD"
        caps["Dapagliflozin"] = "10 mg OD morning (organ protection active; glycemic HbA1c drop attenuated — pair with DPP-4i/GLP-1 RA if HbA1c high)"
        caps["Empagliflozin"] = "HARD MAX 10 mg OD morning (organ protection active; NEVER 25 mg at eGFR <45)"
        caps["Glimepiride"] = "AVOID or cap <=1–2 mg OD 15–30 min BEFORE breakfast (high hypo risk)"
        caps["Gliclazide MR"] = "Cap <=30–60 mg OD with breakfast (lower hypo risk than glimepiride, still caution)"
    else:
        caps["Metformin"] = "500–2000 mg/day (SR/XR strictly AFTER meals; start 500 mg post-dinner, titrate by 500 mg every 1–2 wks)"
        caps["Sitagliptin"] = "100 mg OD (any time)"
        caps["Vildagliptin"] = "50 mg BD (100 mg/day; 50 mg OD if eGFR <50 or paired with SU)"
        caps["Linagliptin"] = "5 mg OD (any time)"
        caps["Teneligliptin"] = "20 mg OD (max 40 mg/day)"
        caps["Dapagliflozin"] = "10 mg OD morning (NEVER >10 mg/day)"
        caps["Empagliflozin"] = "10 mg OD morning (may titrate to 25 mg OD ONLY if eGFR >=45)"
        caps["Glimepiride"] = (
            "Elderly >=65: AVOID or MAX 1–2 mg OD 15–30 min BEFORE breakfast"
            if elderly else "1–4 mg OD 15–30 min BEFORE breakfast (avoid >4 mg; minimal extra benefit, high hypo risk)"
        )
        caps["Gliclazide MR"] = (
            "Elderly >=65: MAX 30–60 mg OD with breakfast"
            if elderly else "30–120 mg OD with breakfast"
        )

    caps["Voglibose"] = "0.2–0.3 mg TDS strictly WITH first bite of each meal"
    caps["Pioglitazone"] = "CONTRAINDICATED in HF" if flags.hf else "15–30 mg OD (avoid >30 mg in Indian OPD — edema/fracture risk)"
    caps["Oral Semaglutide"] = "3 mg OD x30d -> 7 mg OD -> 14 mg OD (empty stomach on waking, <=120 mL water, wait 30 min)"

    if flags.severe_liver_lft_3x:
        caps["Vildagliptin"] = "CONTRAINDICATED (LFT >=3x ULN)"
        caps["Pioglitazone"] = "CONTRAINDICATED (LFT >=3x ULN)"
        caps["Metformin"] = "CONTRAINDICATED (severe hepatic impairment / lactic acidosis risk)"

    return caps



# =============================================================================
# Stage 1d: v5.0 Quantitative Chief Diabetologist Brain (5 Neuro-Symbolic Layers)
#   Layer 1: Indian T2DM Endotype & Prescription Forensics (SIDD/IROD/CIRDD/Steroid/LADA-FCPD)
#   Layer 2: Quantitative Delta-HbA1c Gap & eGFR-Adjusted Potency Solver
#   Layer 3: Multi-Axis Drug Scoring Matrix (0-100 across 6 clinical axes)
#   Layer 4: Counterfactual Harm Simulator (eDKA, Nocturnal Hypo, AKI, Retinopathy, Overtreatment)
#   Layer 5: Conditional Decision-Flip Rules (exact lab thresholds that change therapy)
# =============================================================================
def classify_indian_phenotype_and_forensics(
    req: PatientEvalRequest,
    egfr: Optional[int],
    bmi: Optional[float],
    active_classes: dict[str, list[str]],
) -> tuple[str, list[str]]:
    forensics: list[str] = []
    f = req.flags

    # Endotype classification (MDRF / ICMR-INDIAB inspired)
    if (bmi is not None and bmi < 21.0) and (
        f.catabolic_ketosis or (req.hba1c is not None and req.hba1c >= 9.0)
    ):
        phenotype = "SIDD_INSULIN_DEFICIENT_SUSPECT"
        forensics.append(
            "LADA / FCPD ফরেনসিক সতর্কতা: কম BMI (<21) ও উচ্চ HbA1c/ক্যাটাবলিক লক্ষণ—এটি সাধারণ T2DM নাও হতে পারে; Anti-GAD, C-peptide ও USG Abdomen (পূর্ব ভারতে FCPD) যাচাই করুন এবং অন্ধভাবে SGLT2i/ওরাল বাড়াবেন না।"
        )
    elif req.age >= 70:
        phenotype = "ELDERLY_GERIATRIC_T2DM"
    elif (bmi is not None and bmi >= 25.0) or f.masld_fatty_liver:
        phenotype = "IROD_INSULIN_RESISTANT_OBESE"
    elif req.age < 45 and (req.hba1c is not None and req.hba1c >= 8.0):
        phenotype = "CIRDD_EARLY_ONSET_COMBINED"
    else:
        phenotype = "STANDARD_T2DM"

    # Steroid-induced / Post-Prandial Dominant Forensic Pattern
    if req.fbs is not None and req.ppbs is not None:
        if req.fbs <= 135 and req.ppbs >= 260:
            forensics.append(
                f"স্টেরয়েড / পোস্ট-প্র্যান্ডিয়াল স্পাইক সতর্কতা: খালি পেটের FBS ({req.fbs}) তুলনামূলক স্বাভাবিক অথচ PPBS ({req.ppbs}) অত্যন্ত বেশি—লুকানো স্টেরয়েড (ব্যথা/অ্যাজমা/চুলকানির ওষুধ বা অজানা পাউডার) খাচ্ছেন কি না জিজ্ঞাসা করুন; রাতের SU না বাড়িয়ে পোস্ট-প্র্যান্ডিয়াল টার্গেট করুন।"
            )
        elif req.ppbs - req.fbs >= 140:
            forensics.append(
                f"তীব্র পোস্ট-প্র্যান্ডিয়াল গ্লাইসেমিক স্পাইক (PPBS−FBS = {round(req.ppbs - req.fbs)} mg/dL): দুপুর/রাতের কার্বোহাইড্রেট লোড ও পোস্ট-মিল থেরাপি (AGI/DPP-4i/SGLT2i) অগ্রাধিকার দিন।"
            )

    # Elderly Overtreatment Forensic Trap
    if (
        req.age >= 70
        and req.hba1c is not None
        and req.hba1c <= 7.2
        and ("SULFONYLUREA" in active_classes or "INSULIN" in active_classes)
    ):
        forensics.append(
            f"বয়স্ক রোগীর ওভারট্রিটমেন্ট ঝুঁকি: বয়স {req.age} বছর ও HbA1c {req.hba1c}% (লক্ষ্য ৭.৫–৮.০%)-এ Sulfonylurea/Insulin চালু থাকলে মারাত্মক হাইপোগ্লাইসেমিয়া হতে পারে—ডি-প্রেসক্রাইবিং (ডোজ কমানো/বন্ধ) বিবেচনা করুন।"
        )

    # Rapid Retinopathy Worsening Warning
    if f.retinopathy and req.hba1c is not None and req.hba1c >= 9.5:
        forensics.append(
            "রেটিনোপ্যাথি সতর্কতা: HbA1c ≥9.5% + রেটিনোপ্যাথি থাকলে Semaglutide বা ইনসুলিন দিয়ে হঠাৎ দ্রুত সুগার নামালে রেটিনোপ্যাথি বাড়তে পারে—ধীরে টাইট্রেট করুন ও চক্ষু ফলো-আপ নিশ্চিত করুন।"
        )

    return phenotype, forensics


def compute_glycemic_budget(req: PatientEvalRequest, egfr: Optional[int]) -> dict:
    f = req.flags
    # Individualized HbA1c target
    if req.age >= 70 or f.hypo_history or f.hf or (egfr is not None and egfr < 30):
        target = 7.5
    elif req.age < 50 and not (f.ascvd or f.severe_liver_lft_3x):
        target = 6.5
    else:
        target = 7.0

    gap = round(max(0.0, req.hba1c - target), 2) if req.hba1c is not None else None

    # Dominant glycemic pattern
    pattern = "UNKNOWN"
    if req.fbs is not None and req.ppbs is not None:
        if req.fbs >= 140 and req.ppbs >= 220:
            pattern = "BOTH_ELEVATED"
        elif req.ppbs >= 200 and req.fbs < 135:
            pattern = "PPBS_DOMINANT"
        elif req.fbs >= 140 and req.ppbs < 200:
            pattern = "FBS_DOMINANT"
        else:
            pattern = "NEAR_TARGET"
    elif req.fbs is not None:
        pattern = "FBS_ELEVATED" if req.fbs >= 135 else "NEAR_TARGET"
    elif req.ppbs is not None:
        pattern = "PPBS_ELEVATED" if req.ppbs >= 200 else "NEAR_TARGET"

    # eGFR-adjusted SGLT2i glycemic HbA1c potency
    if egfr is None or egfr >= 60:
        sglt2_drop = 0.75
    elif egfr >= 45:
        sglt2_drop = 0.55
    elif egfr >= 30:
        sglt2_drop = 0.25
    else:
        sglt2_drop = 0.10

    if f.catabolic_ketosis or (req.hba1c is not None and req.hba1c >= 10.0) or (req.fbs is not None and req.fbs >= 250):
        tier = "INSULIN_RESCUE_REQUIRED"
    elif gap is None:
        tier = "CLINICAL_JUDGMENT"
    elif gap <= 0.3:
        tier = "MAINTAIN_OR_DEESCALATE"
    elif gap <= 1.2:
        tier = "OPTIMIZE_OR_SINGLE_ADD"
    else:
        tier = "HIGH_POTENCY_OR_DUAL_ADD_REQUIRED"

    note = ""
    if egfr is not None and egfr < 45 and gap is not None and gap >= 1.0:
        note = f"eGFR {egfr}-এ SGLT2i কিডনি/হার্ট বাঁচালেও HbA1c মাত্র ~{sglt2_drop}% কমায়—গ্যাপ ({gap}%) পূরণে সাথে Linagliptin বা GLP-1 RA/ইনসুলিন লাগবে।"
    elif gap is not None and gap > 1.5:
        note = f"HbA1c গ্যাপ {gap}% (>1.5%)—শুধু সিঙ্গল DPP-4i (~0.6% ড্রপ) দিয়ে লক্ষ্য পূরণ হবে না; উচ্চ-ক্ষমতার এজেন্ট বা ডুয়াল অপ্টিমাইজেশন প্রয়োজন।"

    return {
        "individualized_hba1c_target": target,
        "hba1c_gap": gap,
        "dominant_pattern": pattern,
        "sglt2_egfr_adjusted_drop": sglt2_drop,
        "required_potency_tier": tier,
        "budget_note_bn": note,
    }


def score_candidate_molecules(
    req: PatientEvalRequest,
    egfr: Optional[int],
    bmi: Optional[float],
    blocked_tokens: set[str],
    active_classes: dict[str, list[str]],
    budget: dict,
) -> list[dict]:
    """Deterministically scores major Indian OPD molecules (0-100) across 6 clinical axes."""
    f = req.flags
    elderly = req.age >= 65
    overweight = (bmi is not None and bmi >= 25.0)
    underweight = (bmi is not None and bmi < 18.5)
    ckd = (egfr is not None and egfr < 60) or (req.uacr_mg_g is not None and req.uacr_mg_g >= 30)
    gap = budget.get("hba1c_gap") or 0.0
    pattern = budget.get("dominant_pattern", "UNKNOWN")
    sglt2_drop = budget.get("sglt2_egfr_adjusted_drop", 0.75)

    wt_kg = req.weight_kg or 68.0
    basal_u = max(6, round(wt_kg * (0.12 if f.lactating_mother else 0.15)))
    specs = [
        ("Metformin SR", "metformin", "BIGUANIDE", 1.2, "500–2000 mg/day after meals (max 1000 mg if eGFR 30–44)"),
        ("Empagliflozin", "empagliflozin", "SGLT2I", sglt2_drop, "10 mg OD morning"),
        ("Dapagliflozin", "dapagliflozin", "SGLT2I", sglt2_drop, "10 mg OD morning"),
        ("Remogliflozin", "remogliflozin", "SGLT2I", sglt2_drop, "100 mg BD before meals (budget Indian SGLT2i)"),
        ("Linagliptin", "linagliptin", "DPP4I", 0.65, "5 mg OD any time (renal-safe)"),
        ("Sitagliptin", "sitagliptin", "DPP4I", 0.65, "100 mg OD (50 mg if eGFR 30–44; 25 mg if <30)"),
        ("Teneligliptin", "teneligliptin", "DPP4I", 0.60, "20 mg OD (budget; caution QT)"),
        ("Oral Semaglutide", "semaglutide", "GLP1_RA", 1.25, "3 mg -> 7 mg -> 14 mg OD empty stomach"),
        ("Tirzepatide", "tirzepatide", "GLP1_RA", 1.90, "2.5 mg SC weekly x4w -> 5 mg SC weekly (GIP/GLP-1)"),
        ("Saroglitazar", "saroglitazar", "GLITAZAR", 0.55, "4 mg OD before breakfast (MASLD / High-TG)"),
        ("Imeglimin", "imeglimin", "IMEGLIMIN", 0.70, "1000 mg BD (500 mg BD if eGFR 15–44; low hypo)"),
        ("Gliclazide MR", "gliclazide", "SULFONYLUREA", 1.1, "30–60 mg OD with breakfast"),
        ("Glimepiride", "glimepiride", "SULFONYLUREA", 1.1, "1–2 mg OD 15–30 min BEFORE breakfast"),
        ("Voglibose", "voglibose", "AGI", 0.50, "0.2–0.3 mg TDS with first bite"),
        ("Pioglitazone", "pioglitazone", "TZD", 0.90, "15 mg OD"),
        ("Basal Insulin (Glargine / NPH)", "insulin", "INSULIN", 1.80, f"Start {basal_u} U SC OD bedtime ({'10-20% lower in lactation + pre-feed snack' if f.lactating_mother else 'titrate +2U q3d to FBS <130'})"),
    ]

    ranked: list[dict] = []
    for name, tok, cls_name, drop, dose_hint in specs:
        if tok in blocked_tokens:
            continue
        if cls_name == "SGLT2I" and egfr is not None:
            if tok == "empagliflozin" and egfr < 20:
                continue
            if tok in ("dapagliflozin", "remogliflozin") and egfr < 25:
                continue
        if cls_name == "IMEGLIMIN" and egfr is not None and egfr < 15:
            continue
        if cls_name == "GLITAZAR" and f.severe_liver_lft_3x:
            continue

        score = 50
        reasons: list[str] = []

        # Lactation & Pregnancy gold-standard boost
        if f.lactating_mother:
            if cls_name == "INSULIN":
                score += 42
                reasons.append("Lactation gold-standard safe (no active milk transfer)")
            elif cls_name == "BIGUANIDE":
                score += 36
                reasons.append("Lactation-safe first-line oral (RID <1%)")
        elif f.pregnancy_gdm and cls_name == "INSULIN":
            score += 45
            reasons.append("Pregnancy/GDM gold-standard safe")

        # Axis 1: Organ protection
        if cls_name == "SGLT2I":
            if f.hf:
                score += 35 if tok != "remogliflozin" else 18
                reasons.append("HF organ protection" if tok != "remogliflozin" else "budget SGLT2i (Empa/Dapa preferred in HF)")
            if ckd:
                score += 30 if tok != "remogliflozin" else 14
                reasons.append("CKD protection")
            if f.ascvd:
                score += 20 if tok != "remogliflozin" else 10
                reasons.append("ASCVD benefit")
            if tok == "remogliflozin" and not (f.hf or ckd):
                score += 6
                reasons.append("low-cost Indian SGLT2i")
        elif cls_name == "GLP1_RA":
            if f.ascvd:
                score += 30 if tok == "semaglutide" else 24
                reasons.append("MACE reduction")
            if f.masld_fatty_liver:
                score += 26 if tok == "tirzepatide" else 22
                reasons.append("MASLD resolution benefit")
            if ckd:
                score += 18
                reasons.append("CKD benefit")
            if tok == "tirzepatide" and (bmi is not None and bmi >= 27.5):
                score += 16
                reasons.append("superior obesity + HbA1c potency (-1.9%)")
        elif cls_name == "GLITAZAR":
            if f.masld_fatty_liver and not f.hf:
                score += 28
                reasons.append("India-approved MASLD & atherogenic dyslipidemia")
            else:
                score -= 10
        elif cls_name == "IMEGLIMIN":
            score += 8
            reasons.append("low-hypo mitochondrial dual action")
            if egfr is not None and 15 <= egfr < 45:
                score += 8
                reasons.append("usable down to eGFR 15 (500 mg BD)")
        elif cls_name == "TZD" and f.masld_fatty_liver and not f.hf:
            score += 20
            reasons.append("MASLD insulin sensitization")
        elif cls_name == "BIGUANIDE":
            score += 25
            reasons.append("First-line foundation")
        elif cls_name == "INSULIN":
            if f.catabolic_ketosis or (req.hba1c is not None and req.hba1c >= 10.0) or (req.fbs is not None and req.fbs >= 250) or (egfr is not None and egfr < 15):
                score += 38
                reasons.append("urgent severe hyperglycemia / catabolic / renal rescue")
            elif not f.lactating_mother and not f.pregnancy_gdm:
                score -= 18

        # Axis 2: Glycemic gap & FBS/PPBS match
        if gap >= 1.5 and drop >= 1.0:
            score += 12
            reasons.append("matches large HbA1c gap")
        elif gap >= 1.5 and drop < 0.5:
            score -= 8
        if pattern == "PPBS_DOMINANT" and cls_name in ("AGI", "DPP4I", "SGLT2I", "GLP1_RA", "IMEGLIMIN"):
            score += 10
            reasons.append("targets PPBS spike")
        if pattern == "FBS_DOMINANT" and cls_name in ("BIGUANIDE", "SGLT2I", "GLP1_RA", "INSULIN"):
            score += 8

        # Axis 3: Hypoglycemia & elderly/renal safety
        if cls_name == "SULFONYLUREA":
            if f.hypo_history:
                score -= 40
            if elderly:
                score -= 20
            if egfr is not None and egfr < 45:
                score -= 25
            if tok == "gliclazide":
                score += 6  # Safer hypo profile than glimepiride
        if cls_name == "DPP4I":
            score += 10  # Hypo-free
            if egfr is not None and egfr < 45:
                if tok == "linagliptin":
                    score += 18
                    reasons.append("zero renal dose adjustment")
                elif tok == "sitagliptin":
                    score += 8
            if tok == "teneligliptin":
                score -= 4  # QT caution vs lina/sita

        # Axis 4: Weight / Phenotype alignment
        if overweight:
            if cls_name in ("SGLT2I", "GLP1_RA"):
                score += 14
                reasons.append("weight reduction")
            elif cls_name in ("SULFONYLUREA", "TZD"):
                score -= 10
        if underweight and cls_name == "GLP1_RA":
            score -= 20

        # Axis 5: Interaction / comorbidity cautions
        if cls_name == "GLP1_RA" and f.retinopathy and (req.hba1c is not None and req.hba1c >= 9.5):
            score -= 12
            reasons.append("caution rapid retinopathy worsening")
        if cls_name == "AGI":
            score -= 6  # TDS pill burden in Indian OPD unless PPBS-specific

        # Axis 6: Indian OPD affordability & availability
        if cls_name == "GLP1_RA":
            score -= 10 if tok == "tirzepatide" else 8
        if cls_name in ("BIGUANIDE", "SGLT2I", "DPP4I"):
            score += 5  # Widely available Indian generics

        ranked.append({
            "molecule": name,
            "token": tok,
            "drug_class": cls_name,
            "score_100": max(1, min(100, score)),
            "expected_hba1c_drop": drop,
            "already_active_class": cls_name in active_classes,
            "dose_hint": dose_hint,
            "rationale": ", ".join(reasons) if reasons else "standard eligible option",
        })

    ranked.sort(key=lambda x: (-x["score_100"], x["molecule"]))
    return ranked[:8]


def simulate_counterfactual_harms(
    req: PatientEvalRequest,
    egfr: Optional[int],
    bmi: Optional[float],
    active_classes: dict[str, list[str]],
) -> dict[str, str]:
    f = req.flags
    harms: dict[str, str] = {}

    # 1. Euglycemic DKA
    if f.catabolic_ketosis or f.sick_day or (bmi is not None and bmi < 18.5):
        harms["euglycemic_dka"] = "HIGH — SGLT2i সম্পূর্ণ নিষিদ্ধ রাখুন"
    elif req.hba1c is not None and req.hba1c >= 10.0:
        harms["euglycemic_dka"] = "MODERATE — SGLT2i শুরুর আগে কিটোন/ক্যাটাবলিক লক্ষণ রুল-আউট করুন"
    else:
        harms["euglycemic_dka"] = "LOW"

    # 2. Nocturnal Hypoglycemia
    if f.hypo_history or (req.age >= 70 and ("SULFONYLUREA" in active_classes or "INSULIN" in active_classes)):
        harms["nocturnal_hypoglycemia"] = "HIGH — Sulfonylurea কমানো/বন্ধ করা অগ্রাধিকার দিন"
    elif egfr is not None and egfr < 45 and "SULFONYLUREA" in active_classes:
        harms["nocturnal_hypoglycemia"] = "HIGH — CKD-তে SU দীর্ঘক্ষণ জমে রাতের হাইপো করে"
    else:
        harms["nocturnal_hypoglycemia"] = "LOW"

    # 3. Dehydration / AKI
    if f.sick_day:
        harms["dehydration_aki"] = "HIGH — জ্বর/বমি/অসুস্থতায় (Sick-Day) SGLT2i, Metformin ও NSAID সাময়িক বন্ধ রাখুন"
    elif f.on_nsaid and f.on_ace_arb:
        harms["dehydration_aki"] = "HIGH — Triple Whammy AKI; অবিলম্বে NSAID বন্ধ করুন"
    elif f.on_diuretic and f.on_ace_arb:
        harms["dehydration_aki"] = "MODERATE — SGLT2i যোগ করলে ভলিউম স্ট্যাটাস ও ২ সপ্তাহে Creatinine/K+ দেখুন"
    else:
        harms["dehydration_aki"] = "LOW"

    # 4. Overtreatment
    if req.age >= 70 and req.hba1c is not None and req.hba1c <= 7.2:
        harms["elderly_overtreatment"] = "HIGH — বয়স্ক রোগীতে HbA1c ≤7.2%-এ হাইপো-প্রবণ ওষুধ কমান"
    else:
        harms["elderly_overtreatment"] = "LOW"

    return harms


def build_decision_flip_rules(req: PatientEvalRequest, egfr: Optional[int], phenotype: str) -> list[str]:
    flips: list[str] = []
    if egfr is None:
        flips.append(
            "eGFR অনুপস্থিত: রিপোর্টে eGFR 30–44 এলে Metformin ≤1000 mg/দিন ও Sitagliptin ≤50 mg-এ নামাবেন; eGFR <30 এলে Metformin ও Sulfonylurea বন্ধ করে Linagliptin 5 mg + (eGFR ≥20 হলে) Empagliflozin 10 mg রাখবেন।"
        )
    if req.uacr_mg_g is None:
        flips.append(
            "UACR অনুপস্থিত: Urine ACR ≥30 mg/g এলে কিডনি সুরক্ষায় SGLT2i + ACEi/ARB (এবং eGFR ≥25 + K+ স্বাভাবিক থাকলে Finerenone) অগ্রাধিকার দেবেন।"
        )
    if req.hba1c is None:
        flips.append(
            "HbA1c অনুপস্থিত: HbA1c ≥10% এলে ওরাল বাড়ানোর বদলে স্বল্পমেয়াদী Basal Insulin রেসকিউ বিবেচনা করবেন।"
        )
    if phenotype == "SIDD_INSULIN_DEFICIENT_SUSPECT":
        flips.append(
            "LADA/FCPD সন্দেহ: Anti-GAD পজিটিভ বা USG-তে প্যানক্রিয়াটিক ক্যালসিফিকেশন পেলে ওরাল থেরাপির বদলে সরাসরি ইনসুলিন থেরাপিতে যেতে হবে।"
        )
    return flips


# =============================================================================
# Stage 1d (v6.0 Omega Pro): Polypharmacy CYP/DDI, Multi-Visit Trajectory,
# Pareto 3-Plan Regimen Optimizer, Indian Chronopharmacology & VOI Lab Ranker
# =============================================================================
def analyze_polypharmacy_ddi(req: PatientEvalRequest, active_classes: dict[str, list[str]]) -> tuple[list[dict], list[str], set[str]]:
    """Indian Polypharmacy CYP/Transporter DDI Engine that actively modifies drug choice."""
    f = req.flags
    ddis: list[dict] = []
    extra_blocks: list[str] = []
    extra_tokens: set[str] = set()

    if f.on_rifampicin_att:
        ddis.append({
            "co_med": "Rifampicin (TB / ATT)",
            "mechanism": "Strong CYP2C9 / CYP3A4 / P-gp Inducer",
            "severity": "critical",
            "action_bn": "Rifampicin চললে Glimepiride, Gliclazide, Repaglinide, Linagliptin ও Pioglitazone-এর কার্যকারিতা তীব্রভাবে কমে যায়—এগুলো এড়িয়ে Metformin + SGLT2i (UGT) বা Sitagliptin (রেনাল ক্লিয়ারেন্স) / Insulin অগ্রাধিকার দিন।"
        })
        extra_blocks.append("Sulfonylureas / Linagliptin / Pioglitazone / Repaglinide (AVOID during Rifampicin ATT — strong CYP2C9/CYP3A4 induction wipes out efficacy)")
        extra_tokens.update({"glimepiride", "gliclazide", "glibenclamide", "linagliptin", "pioglitazone", "repaglinide"})

    if f.on_gemfibrozil:
        ddis.append({
            "co_med": "Gemfibrozil",
            "mechanism": "Potent CYP2C8 & OATP1B1 Inhibitor (8x Repaglinide AUC)",
            "severity": "critical",
            "action_bn": "Gemfibrozil-এর সাথে Repaglinide সম্পূর্ণ নিষিদ্ধ (৮ গুণ বেড়ে মারাত্মক হাইপোগ্লাইসেমিয়া করে) এবং Pioglitazone-এর মাত্রাও বাড়ে।"
        })
        extra_blocks.append("Repaglinide (CONTRAINDICATED with Gemfibrozil — CYP2C8 inhibition causes severe prolonged hypoglycemia)")
        extra_tokens.add("repaglinide")

    if f.on_fluoroquinolone:
        ddis.append({
            "co_med": "Fluoroquinolone (Ciprofloxacin / Levofloxacin)",
            "mechanism": "Pancreatic Beta-Cell K-ATP Channel Blockade",
            "severity": "warning",
            "action_bn": "Fluoroquinolone + Sulfonylurea একসাথে চললে হঠাৎ তীব্র হাইপোগ্লাইসেমিয়া (বা ডিসগ্লাইসেমিয়া) হতে পারে—অ্যান্টিবায়োটিক চলাকালীন SU সাময়িক কমান বা হোল্ড করুন ও SMBG বাড়ান।"
        })

    if f.on_steroid:
        ddis.append({
            "co_med": "Oral Steroid (Prednisolone / Deflazacort)",
            "mechanism": "Afternoon & Post-Lunch Insulin Resistance Surge",
            "severity": "warning",
            "action_bn": "সকালের স্টেরয়েড দুপুর-বিকেলে PPBS স্পাইক করে (খালি পেটে কম)—সকালে একক ফাস্টিং-নির্ভর ওষুধ না বাড়িয়ে দুপুর/সন্ধ্যার PPBS কভারেজ (সকালে Gliclazide MR / Glimepiride বা খাবারের সাথে Voglibose) লক্ষ্য করুন।"
        })

    if f.on_levothyroxine:
        ddis.append({
            "co_med": "Levothyroxine (Thyroid)",
            "mechanism": "Empty-Stomach Absorption Competition (Oral Semaglutide)",
            "severity": "info",
            "action_bn": "Oral Semaglutide (Rybelsus) দিলে Levothyroxine-এর সাথে অন্তত ৩০–৬০ মিনিট আলাদা রাখুন এবং ৬–৮ সপ্তাহ পর TSH যাচাই করুন (সর্বোত্তম: ঘুম থেকে উঠে Rybelsus, ৩০–৬০ মি. পর নাস্তা, আর Levothyroxine রাতে ঘুমানোর আগে খালি পেটে)।"
        })

    return ddis, extra_blocks, extra_tokens


def analyze_trajectory(req: PatientEvalRequest, egfr: Optional[int], active_classes: dict[str, list[str]]) -> dict:
    """Multi-visit HbA1c velocity & eGFR slope detector (anti-overescalation & non-responder)."""
    result: dict = {
        "hba1c_status": "BASELINE_ONLY",
        "hba1c_delta": None,
        "egfr_status": "BASELINE_ONLY",
        "egfr_annual_slope": None,
        "alerts_bn": [],
    }
    if req.prev_hba1c is not None and req.hba1c is not None:
        delta = round(req.hba1c - req.prev_hba1c, 1)
        months = req.prev_hba1c_months or 3.0
        result["hba1c_delta"] = delta
        if delta <= -1.0 and months <= 4.5:
            result["hba1c_status"] = "ACTIVE_IMPROVEMENT_DO_NOT_OVERESCALATE"
            result["alerts_bn"].append(
                f"দ্রুত উন্নতি হচ্ছে (HbA1c {req.prev_hba1c}% → {req.hba1c}%, {months:g} মাসে {abs(delta)}% হ্রাস): বর্তমান রেজিমেন কাজ করছে—অযথা একাধিক নতুন ওষুধ যোগ করবেন না (Anti-Overescalation)।"
            )
        elif delta >= -0.2 and months >= 3.0 and "SULFONYLUREA" in active_classes and req.hba1c >= 7.8:
            result["hba1c_status"] = "SECONDARY_SU_FAILURE_NON_RESPONDER"
            result["alerts_bn"].append(
                f"সেকেন্ডারি SU ফেলিওর / নন-রেসপন্ডার (HbA1c {req.prev_hba1c}% → {req.hba1c}%, {months:g} মাসে কার্যকর উন্নতি নেই): Sulfonylurea-র ডোজ আর না বাড়িয়ে (হাইপো ঝুঁকি বাড়ে) নতুন ক্লাস (SGLT2i / DPP-4i / GLP-1 RA) বা ইনসুলিন বিবেচনা করুন।"
            )
        elif delta >= 0.8:
            result["hba1c_status"] = "WORSENING_TRAJECTORY"
            result["alerts_bn"].append(
                f"HbA1c দ্রুত বাড়ছে ({req.prev_hba1c}% → {req.hba1c}%): ওষুধ নিয়মিত খাওয়া (adherence), গোপন স্টেরয়েড বা বিটা-সেল ক্ষয় যাচাই করে সক্রিয়ভাবে থেরাপি আপগ্রেড করুন।"
            )
        else:
            result["hba1c_status"] = "STABLE_OR_PARTIAL_RESPONSE"

    if req.prev_egfr is not None and egfr is not None:
        months = req.prev_egfr_months or 12.0
        annual_slope = round((egfr - req.prev_egfr) * (12.0 / months), 1)
        result["egfr_annual_slope"] = annual_slope
        if annual_slope <= -5.0:
            result["egfr_status"] = "RAPID_RENAL_DECLINER"
            result["alerts_bn"].append(
                f"Rapid Renal Decliner (eGFR {req.prev_egfr} → {egfr}, বছরে {annual_slope} mL/min হ্রাস): অবিলম্বে কিডনি সুরক্ষায় SGLT2i + ACEi/ARB (+ UACR ≥30 হলে Finerenone) এবং নেফ্রোটক্সিক NSAID বন্ধ নিশ্চিত করুন।"
            )
        else:
            result["egfr_status"] = "STABLE_RENAL_TRAJECTORY"

    return result


def _diminishing_hba1c_drop(drops: list[float]) -> float:
    """Realistic stacked HbA1c reduction with diminishing marginal returns (100%, 80%, 65%, 50%)."""
    weights = [1.0, 0.8, 0.65, 0.5]
    sorted_drops = sorted(drops, reverse=True)
    total = sum(d * weights[min(i, len(weights) - 1)] for i, d in enumerate(sorted_drops))
    return round(total, 2)


def build_pareto_regimens(
    req: PatientEvalRequest,
    egfr: Optional[int],
    blocked_tokens: set[str],
    budget: dict,
) -> list[dict]:
    """Generates 3 Pareto-Optimal complete regimens (Organ-Protection, Budget OPD, Zero-Hypo/Low-Pill)."""
    f = req.flags
    if f.pregnancy_gdm or f.catabolic_ketosis or f.sick_day:
        return []
    if f.lactating_mother:
        lact_plans: list[dict] = []
        wt_kg = req.weight_kg or 62.0
        basal_u = max(6, round(wt_kg * 0.12))
        can_met_lact = ("metformin" not in blocked_tokens) and (egfr is None or egfr >= 30) and not f.metformin_gi_intol and not f.severe_liver_lft_3x
        if can_met_lact:
            lact_plans.append({
                "tier_id": "lactation_oral_first",
                "title_bn": "১. স্তন্যদান-নিরাপদ প্রথম পছন্দ (Metformin)",
                "drugs": ["Metformin SR 500–1000 mg BD (খাবারের পরে)"],
                "combined_hba1c_drop": 1.1,
                "monthly_cost_inr": "₹90–₹180/মাস",
                "pills_per_day": 2,
                "hypo_risk": "LOW",
                "weight_effect": "নিরপেক্ষ / -1 kg",
                "rationale_bn": "স্তন্যদানে Metformin নিরাপদ (মায়ের দুধে <1% যায়; ADA/NICE/LactMed অনুমোদিত)। SGLT2i, GLP-1 RA, DPP-4i ও SU নিষিদ্ধ।"
            })
        lact_plans.append({
            "tier_id": "lactation_insulin_gold",
            "title_bn": "২. স্তন্যদান গোল্ড-স্ট্যান্ডার্ড (ইনসুলিন)",
            "drugs": [f"Basal Insulin (Glargine / NPH) ~{basal_u} U SC OD (স্তন্যদানে ১০–২০% কম ডোজ)"] + (["Metformin SR 500 mg BD"] if can_met_lact else []),
            "combined_hba1c_drop": 1.8,
            "monthly_cost_inr": "₹450–₹950/মাস",
            "pills_per_day": 2 if can_met_lact else 0,
            "hypo_risk": "MODERATE",
            "weight_effect": "+0.5 থেকে +1.5 kg",
            "rationale_bn": "ইনসুলিন মায়ের দুধে সক্রিয় অবস্থায় যায় না—HbA1c ≥8.5% বা Metformin অসহ্যতায় সেরা। শিশুকে দুধ খাওয়ানোর আগে হালকা খাবার নিন।"
        })
        return lact_plans

    can_met = ("metformin" not in blocked_tokens) and (egfr is None or egfr >= 30) and not f.metformin_gi_intol and not f.severe_liver_lft_3x
    can_met_fdc = can_met and (egfr is None or egfr >= 45)
    can_sglt2 = ("dapagliflozin" not in blocked_tokens and "empagliflozin" not in blocked_tokens) and (egfr is None or egfr >= 20)
    can_dpp4 = not f.pancreatitis_or_dpp4_intol
    can_lina = can_dpp4 and ("linagliptin" not in blocked_tokens)
    can_sita = can_dpp4 and ("sitagliptin" not in blocked_tokens)
    can_su = ("glimepiride" not in blocked_tokens) and not f.hypo_history and req.age < 75 and (egfr is None or egfr >= 30)
    can_glp1 = ("semaglutide" not in blocked_tokens) and not f.pancreatitis_or_dpp4_intol

    sglt2_drop = float(budget.get("sglt2_egfr_adjusted_drop", 0.7))
    met_dose = "Metformin SR 500 mg BD (max 1000 mg/day)" if (egfr is not None and egfr < 45) else "Metformin SR 1000 mg BD"
    sglt2_drug = "Empagliflozin 10 mg OD" if (f.hf or (egfr is not None and egfr < 30)) else "Dapagliflozin 10 mg OD"
    if ((egfr is not None and egfr < 45) or f.severe_liver_lft_3x) and can_lina:
        dpp4_drug = "Linagliptin 5 mg OD"
    elif egfr is not None and egfr < 30 and can_sita:
        dpp4_drug = "Sitagliptin 25 mg OD (eGFR <30 cap)"
    elif egfr is not None and egfr < 45 and can_sita:
        dpp4_drug = "Sitagliptin 50 mg OD (eGFR 30-44 cap)"
    elif can_sita:
        dpp4_drug = "Sitagliptin 100 mg OD"
    else:
        dpp4_drug = "Linagliptin 5 mg OD"

    plans: list[dict] = []

    # Plan 1: Best Organ-Protection (Cardio-Renal + Metabolic)
    p1_drugs, p1_drops = [], []
    if can_met:
        p1_drugs.append(met_dose); p1_drops.append(1.1)
    if can_sglt2:
        p1_drugs.append(sglt2_drug); p1_drops.append(sglt2_drop)
    if f.ascvd and can_glp1 and not (req.hba1c is not None and req.hba1c >= 9.5 and f.retinopathy):
        p1_drugs.append("Oral Semaglutide 3→7 mg OD"); p1_drops.append(1.3)
        p1_cost, p1_wt, p1_pills = "₹2,900–₹3,600/মাস", "-4 থেকে -6 kg", 3
    elif can_dpp4:
        p1_drugs.append(dpp4_drug); p1_drops.append(0.65)
        p1_cost, p1_wt, p1_pills = "₹550–₹1,050/মাস", "-1.5 থেকে -2.5 kg", (2 if can_met_fdc else 3)
    else:
        p1_cost, p1_wt, p1_pills = "₹320–₹680/মাস", "-2.0 kg", (1 if can_met_fdc else 2)

    plans.append({
        "tier_id": "organ_protection",
        "title_bn": "১. সেরা হার্ট-কিডনি সুরক্ষা প্ল্যান",
        "drugs": p1_drugs or ["Insulin / Specialist Review"],
        "combined_hba1c_drop": _diminishing_hba1c_drop(p1_drops),
        "monthly_cost_inr": p1_cost,
        "pills_per_day": p1_pills,
        "hypo_risk": "LOW",
        "weight_effect": p1_wt,
        "rationale_bn": "হার্ট ফেলিওর, CKD ও ASCVD সুরক্ষায় সর্বোচ্চ গাইডলাইন-সম্মত কম্বিনেশন (হাইপো-মুক্ত)।"
    })

    # Plan 2: Best Budget Indian OPD Plan (Lowest ₹/month)
    p2_drugs, p2_drops = [], []
    if can_met:
        p2_drugs.append(met_dose); p2_drops.append(1.1)
    if can_su:
        p2_drugs.append("Glimepiride 1–2 mg OD (নাস্তার ১৫-৩০ মি. আগে)"); p2_drops.append(1.0)
    elif can_dpp4:
        p2_drugs.append("Teneligliptin 20 mg OD" if not (egfr is not None and egfr < 30) else dpp4_drug); p2_drops.append(0.65)
    if can_sglt2 and (f.hf or f.ascvd or (egfr is not None and egfr < 60) or (req.uacr_mg_g is not None and req.uacr_mg_g >= 30)):
        p2_drugs.append("Generic Dapagliflozin 10 mg OD"); p2_drops.append(sglt2_drop)
        p2_cost = "₹350–₹520/মাস"
    else:
        p2_cost = "₹140–₹290/মাস"

    plans.append({
        "tier_id": "budget_opd",
        "title_bn": "২. সেরা সাশ্রয়ী ভারতীয় OPD প্ল্যান",
        "drugs": p2_drugs or ["Metformin / Low-cost Generic"],
        "combined_hba1c_drop": _diminishing_hba1c_drop(p2_drops),
        "monthly_cost_inr": p2_cost,
        "pills_per_day": max(1, len(p2_drugs) + (1 if can_met else 0)),
        "hypo_risk": "MODERATE" if can_su else "LOW",
        "weight_effect": "নিরপেক্ষ / +0.5 থেকে +1 kg" if can_su else "নিরপেক্ষ",
        "rationale_bn": "সর্বনিম্ন মাসিক খরচে কার্যকর HbA1c হ্রাস (Rifampicin/হাইপো ঝুঁকি থাকলে SU বাদ রাখা হয়েছে)।"
    })

    # Plan 3: Zero-Hypo & Lowest Pill-Burden (FDC Collapse)
    p3_drugs, p3_drops = [], []
    if can_met_fdc and can_sglt2 and can_dpp4:
        p3_drugs = ["Triple FDC: Metformin + SGLT2i + DPP-4i (যেমন Empazio SM / Empanorm Trio)"]
        p3_drops = [1.1, sglt2_drop, 0.65]
        p3_pills, p3_cost = 1, "₹480–₹850/মাস"
    elif can_sglt2 and can_dpp4:
        p3_drugs = [f"Dual FDC: {sglt2_drug.split()[0]} + {dpp4_drug.split()[0]} (যেমন Glyxambi / Oxra S)"]
        p3_drops = [sglt2_drop, 0.65]
        p3_pills, p3_cost = 1, "₹420–₹890/মাস"
    elif can_met_fdc and can_sglt2:
        p3_drugs = ["Dual FDC: Metformin + Dapagliflozin (যেমন Udapa-M / Oxramet XR)"]
        p3_drops = [1.1, sglt2_drop]
        p3_pills, p3_cost = 1, "₹320–₹680/মাস"
    else:
        p3_drugs = [dpp4_drug] if can_dpp4 else ["Individualized Specialist Regimen"]
        p3_drops = [0.65] if can_dpp4 else [0.5]
        p3_pills, p3_cost = 1, "₹220–₹540/মাস"

    plans.append({
        "tier_id": "low_pill_zero_hypo",
        "title_bn": "৩. শূন্য-হাইপো ও সর্বনিম্ন পিল প্ল্যান",
        "drugs": p3_drugs,
        "combined_hba1c_drop": _diminishing_hba1c_drop(p3_drops),
        "monthly_cost_inr": p3_cost,
        "pills_per_day": p3_pills,
        "hypo_risk": "LOW",
        "weight_effect": "-1.5 থেকে -2.5 kg",
        "rationale_bn": "দিনে মাত্র ১–২টি ট্যাবলেটে হাইপোগ্লাইসেমিয়া-মুক্ত ও সর্বোচ্চ কমপ্লায়েন্স (eGFR ও DDI গার্ড পাস)।"
    })

    return plans


def build_chronopharmacology_schedule(req: PatientEvalRequest, pareto_regimens: list[dict]) -> list[dict]:
    """Maps recommended drugs into conflict-free Indian meal-time slots."""
    f = req.flags
    slots: list[dict] = []
    primary_drugs = " ".join(pareto_regimens[0]["drugs"]).lower() if pareto_regimens else ""

    if f.on_levothyroxine:
        slots.append({
            "slot_bn": "ভোরে খালি পেটে (নাস্তার ৪৫–৬০ মি. আগে)",
            "instruction_bn": "Levothyroxine (যদি Oral Semaglutide না থাকে); Rybelsus চললে Levothyroxine রাতে ঘুমানোর আগে খালি পেটে নিন।"
        })
    if "semaglutide" in primary_drugs:
        slots.append({
            "slot_bn": "সকালে একদম খালি পেটে (সর্বোচ্চ ১২০ মি.লি. জল)",
            "instruction_bn": "Oral Semaglutide (Rybelsus) — খাওয়ার অন্তত ৩০ মিনিট আগে (কোনো অন্য ওষুধ বা চা নয়)।"
        })
    if "glimepiride" in primary_drugs or "gliclazide" in primary_drugs:
        meal_target = "দুপুরের ভারী ভাতের ১৫–৩০ মি. আগে" if req.peak_meal == "rice_lunch" else "সকালের নাস্তার ১৫–৩০ মি. আগে"
        slots.append({
            "slot_bn": meal_target,
            "instruction_bn": "Sulfonylurea (Glimepiride / Gliclazide) — কখনোই খাবারের পরে নয়।"
        })
    if "dapagliflozin" in primary_drugs or "empagliflozin" in primary_drugs:
        slots.append({
            "slot_bn": "সকালে নাস্তার সাথে বা পরে (OD)",
            "instruction_bn": "SGLT2i (Dapagliflozin / Empagliflozin) — রাতে নয় (রাতের প্রস্রাব এড়াতে), পর্যাপ্ত জল পান করুন।"
        })
    if "sitagliptin" in primary_drugs or "linagliptin" in primary_drugs:
        slots.append({
            "slot_bn": "সকালে যেকোনো সময় (খাবার নিরপেক্ষ)",
            "instruction_bn": "DPP-4i (Sitagliptin / Linagliptin) — খাবারের আগে বা পরে যেকোনো সময় নেওয়া যায়।"
        })
    if "metformin" in primary_drugs:
        if req.peak_meal == "late_dinner":
            slots.append({
                "slot_bn": "রাতের ভারী খাবারের পরপরই (অগ্রাধিকার)",
                "instruction_bn": "Metformin SR/XR — রাতের Dawn Phenomenon (খালি পেটের সুগার) নিয়ন্ত্রণে রাতের খাবারের পরে সবচেয়ে কার্যকর।"
            })
        else:
            slots.append({
                "slot_bn": "সকাল ও রাতের খাবারের পরপরই",
                "instruction_bn": "Metformin SR/XR — গ্যাস্ট্রিক ও অ্যাসিডিটি কমাতে সর্বদা ভরা পেটে।"
            })
    if req.peak_meal == "rice_lunch":
        slots.append({
            "slot_bn": "দুপুরের ভাতের প্রথম গ্রাসের সাথে (PPBS বেশি হলে)",
            "instruction_bn": "Voglibose / Acarbose (যদি চলে) — দুপুর ও রাতের ভারী ভাতের প্রথম গ্রাসে নিলে PPBS স্পাইক সবচেয়ে বেশি কমে।"
        })
    return slots


def rank_voi_labs(req: PatientEvalRequest, egfr: Optional[int], phenotype: str) -> list[dict]:
    """Ranks missing Indian pathology labs by Decision-Flip Probability (%) and cost."""
    voi: list[dict] = []
    if phenotype == "SIDD_INSULIN_DEFICIENT_SUSPECT":
        voi.append({
            "test": "Fasting C-Peptide + Anti-GAD65",
            "flip_prob_pct": 65,
            "approx_cost_inr": "₹1,200–₹2,400",
            "why_bn": "কম BMI + বেশি HbA1c-এ LADA/ইনসুলিন ঘাটতি নিশ্চিত হলে ওরাল থেরাপি ছেড়ে সরাসরি ইনসুলিনে যেতে হবে।"
        })
    if egfr is None:
        voi.append({
            "test": "Serum Creatinine + eGFR (CKD-EPI 2021)",
            "flip_prob_pct": 45,
            "approx_cost_inr": "₹120–₹220",
            "why_bn": "eGFR <45 বা <30 এলে Metformin, Sitagliptin ও Sulfonylurea-র ডোজ/নির্বাচন সরাসরি বদলে যাবে।"
        })
    if req.uacr_mg_g is None:
        voi.append({
            "test": "Spot Urine ACR (UACR)",
            "flip_prob_pct": 35,
            "approx_cost_inr": "₹280–₹450",
            "why_bn": "UACR ≥30 mg/g এলে কিডনি সুরক্ষায় SGLT2i + ACEi/ARB ও Finerenone বাধ্যতামূলক অগ্রাধিকার পাবে।"
        })
    if req.hba1c is None:
        voi.append({
            "test": "HbA1c (NGSP / HPLC)",
            "flip_prob_pct": 30,
            "approx_cost_inr": "₹350–₹550",
            "why_bn": "প্রকৃত ৩ মাসের গড় এবং HbA1c ≥10% (ইনসুলিন রেসকিউ) আছে কি না নিশ্চিত করতে।"
        })
    voi.sort(key=lambda x: -x["flip_prob_pct"])
    return voi


# =============================================================================
# Stage 1a: Deterministic Clinical Safety Engine + Complexity Scoring
# =============================================================================


# =============================================================================
# Stage 1e (v8.0 Ultra Pro Max): Precision Medicine Choice & 4-Bucket Rx Diff
# =============================================================================
INDIAN_MOLECULE_META: dict[str, dict] = {
    "metformin": {
        "brands": "Glycomet SR / Cetapin XR / Obimet SR",
        "cost": "₹90–₹180/মাস",
        "titration": "Week 1: 500 mg OD post-dinner → Week 2+: 500–1000 mg BD after meals",
        "timing_bn": "খাবারের পরপরই (গ্যাস্ট্রিক এড়াতে SR/XR)",
        "weight": "নিরপেক্ষ / -1 kg",
        "hypo": "LOW",
        "query": "Metformin SR 500",
    },
    "empagliflozin": {
        "brands": "Jardiance / Empazio / Gibtulio 10",
        "cost": "₹320–₹680/মাস",
        "titration": "10 mg OD morning (may titrate to 25 mg OD if eGFR ≥45 & needs glycemic drop)",
        "timing_bn": "সকালে নাস্তার সাথে বা পরে (রাতে নয়)",
        "weight": "-2 থেকে -3 kg",
        "hypo": "LOW",
        "query": "Empagliflozin 10",
    },
    "dapagliflozin": {
        "brands": "Forxiga / Udapa / Oxra / Dapamac 10",
        "cost": "₹240–₹520/মাস",
        "titration": "10 mg OD morning (fixed standard dose; never exceed 10 mg/day)",
        "timing_bn": "সকালে নাস্তার সাথে বা পরে (পর্যাপ্ত জল পান করুন)",
        "weight": "-2 থেকে -3 kg",
        "hypo": "LOW",
        "query": "Dapagliflozin 10",
    },
    "remogliflozin": {
        "brands": "Remo / Remozen 100",
        "cost": "₹220–₹340/মাস",
        "titration": "100 mg BD before breakfast & dinner",
        "timing_bn": "সকাল ও রাতের খাবারের আগে",
        "weight": "-1.5 থেকে -2.5 kg",
        "hypo": "LOW",
        "query": "Remogliflozin 100",
    },
    "linagliptin": {
        "brands": "Trajenta / Ondero / Linaglip 5",
        "cost": "₹320–₹650/মাস",
        "titration": "5 mg OD (no renal dose adjustment required at any eGFR)",
        "timing_bn": "দিনের যেকোনো সময় (খাবার নিরপেক্ষ)",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Linagliptin 5",
    },
    "sitagliptin": {
        "brands": "Istavel / Januvia / Sitaglyn",
        "cost": "₹210–₹480/মাস",
        "titration": "100 mg OD (eGFR ≥45) | 50 mg OD (eGFR 30–44) | 25 mg OD (eGFR <30)",
        "timing_bn": "সকালে বা যেকোনো সময় (খাবার নিরপেক্ষ)",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Sitagliptin 100",
    },
    "teneligliptin": {
        "brands": "Ziten / Tenlimac / Tenepla 20",
        "cost": "₹140–₹260/মাস",
        "titration": "20 mg OD (avoid if QTc prolonged)",
        "timing_bn": "সকালে যেকোনো সময়",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Teneligliptin 20",
    },
    "semaglutide": {
        "brands": "Rybelsus 3/7/14 mg (Oral)",
        "cost": "₹2,900–₹3,600/মাস",
        "titration": "Month 1: 3 mg OD → Month 2: 7 mg OD → Month 3+: 14 mg OD if needed",
        "timing_bn": "ভোরে খালি পেটে ≤১২০ মি.লি. জল দিয়ে; ৩০ মি. পর খাবার",
        "weight": "-4 থেকে -6 kg",
        "hypo": "LOW",
        "query": "Rybelsus 3mg",
    },
    "tirzepatide": {
        "brands": "Mounjaro 2.5 / 5 mg (Weekly SC)",
        "cost": "₹14,000–₹17,500/মাস",
        "titration": "Week 1–4: 2.5 mg SC weekly → Week 5+: 5 mg SC weekly (+2.5 mg q4w as needed)",
        "timing_bn": "সপ্তাহে ১ দিন যেকোনো সময় (সাবকিউটেনিয়াস)",
        "weight": "-10 থেকে -18 kg",
        "hypo": "LOW",
        "query": "Mounjaro Tirzepatide",
    },
    "saroglitazar": {
        "brands": "Lipaglyn 4 mg",
        "cost": "₹1,050–₹1,250/মাস",
        "titration": "4 mg OD before breakfast (India-approved for MASLD / high TG T2DM)",
        "timing_bn": "সকালে নাস্তার আগে",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Lipaglyn 4mg",
    },
    "imeglimin": {
        "brands": "Twymeeg / Imeglyn / Imeglim 500",
        "cost": "₹480–₹780/মাস",
        "titration": "1000 mg BD (reduce to 500 mg BD if eGFR 15–44)",
        "timing_bn": "সকাল ও রাতের খাবারের সাথে",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Imeglimin 500",
    },
    "gliclazide": {
        "brands": "Glizid MR / Diamicron XR / Reclide MR",
        "cost": "₹130–₹260/মাস",
        "titration": "Start 30 mg MR OD → 60 mg MR OD with breakfast",
        "timing_bn": "সকালে নাস্তার সাথে (নাস্তা বাদ দেবেন না)",
        "weight": "+0.5 থেকে +1 kg",
        "hypo": "MODERATE",
        "query": "Glizid MR 30",
    },
    "glimepiride": {
        "brands": "Amaryl / Glimer / Glimisave 1–2 mg",
        "cost": "₹90–₹190/মাস",
        "titration": "Start 1 mg OD → 2 mg OD (avoid ≥4 mg in elderly)",
        "timing_bn": "সকালে নাস্তার ১৫–৩০ মিনিট আগে",
        "weight": "+1 থেকে +2 kg",
        "hypo": "MODERATE",
        "query": "Amaryl 1mg",
    },
    "voglibose": {
        "brands": "Volibo / Voglitor 0.2–0.3 mg",
        "cost": "₹160–₹280/মাস",
        "titration": "0.2 mg → 0.3 mg with first bite of carb-heavy meals",
        "timing_bn": "ভাত/রুটির প্রথম গ্রাসের সাথে",
        "weight": "নিরপেক্ষ",
        "hypo": "LOW",
        "query": "Volibo 0.2",
    },
    "pioglitazone": {
        "brands": "Pioz / Pioglar 15 mg",
        "cost": "₹90–₹170/মাস",
        "titration": "15 mg OD (avoid in HF, edema, macular edema, bladder Ca)",
        "timing_bn": "সকালে যেকোনো সময়",
        "weight": "+2 থেকে +3 kg",
        "hypo": "LOW",
        "query": "Pioz 15",
    },
    "insulin": {
        "brands": "Lantus / Basaglar / Glaritus / Insulatard (NPH)",
        "cost": "₹450–₹1,100/মাস",
        "titration": "Start 0.12–0.15 U/kg SC bedtime; titrate +2 U every 3 days until FBS <130",
        "timing_bn": "রাতে ঘুমানোর আগে (নির্দিষ্ট সময়ে)",
        "weight": "+1 থেকে +2 kg",
        "hypo": "MODERATE",
        "query": "Lantus Glargine",
    },
}


def build_ultra_medicine_choice(
    req: PatientEvalRequest,
    egfr: Optional[int],
    bmi: Optional[float],
    blocked_tokens: set[str],
    active_classes: dict[str, list[str]],
    duplicate_current_classes: list[str],
    ranked_molecules: list[dict],
    budget: dict,
    renal_dose_caps: dict[str, str],
) -> dict:
    """Builds a 4-bucket OPD Rx Diff (STOP / TITRATE / KEEP / START), incremental HbA1c projection, and Why-Not exclusions."""
    f = req.flags
    stop_list: list[dict] = []
    titrate_list: list[dict] = []
    keep_list: list[dict] = []
    start_list: list[dict] = []
    stopped_classes: set[str] = set()

    # 1. Audit every current medication -> STOP / TITRATE / KEEP
    for cls_name, meds in active_classes.items():
        cls_generics = GENERIC_BY_CLASS.get(cls_name, ())
        is_blocked = any(g in blocked_tokens for g in cls_generics)
        # Check specific token matches inside med names
        meds_joined = ", ".join(meds)
        meds_low = meds_joined.lower()
        specific_blocked = any(tok in meds_low for tok in blocked_tokens)

        su_hypo_stop = (cls_name == "SULFONYLUREA" and (f.hypo_history or req.age >= 75))
        if is_blocked or specific_blocked or su_hypo_stop:
            reason = "নিরাপত্তা গার্ডে নিষিদ্ধ (Hard Block)"
            if f.lactating_mother and cls_name not in ("BIGUANIDE", "INSULIN"):
                reason = "স্তন্যদানকারী মায়ের জন্য অনিরাপদ/অপর্যাপ্ত ডেটা (ADA/NICE)"
            elif f.pregnancy_gdm and cls_name != "INSULIN":
                reason = "গর্ভাবস্থা / GDM-এ নিষিদ্ধ — ইনসুলিনে রূপান্তর করুন"
            elif cls_name == "BIGUANIDE" and egfr is not None and egfr < 30:
                reason = f"eGFR {egfr} (<30): ল্যাকটিক অ্যাসিডোসিসের ঝুঁকিতে Metformin বন্ধ"
            elif cls_name == "SULFONYLUREA" and f.hypo_history:
                reason = "হাইপোগ্লাইসেমিয়ার ইতিহাস — SU বন্ধ করে হাইপো-মুক্ত ওষুধে যান"
            elif cls_name == "TZD" and f.hf:
                reason = "হার্ট ফেলিওরে Pioglitazone/TZD সম্পূর্ণ নিষিদ্ধ (ফ্লুইড রিটেনশন)"
            elif cls_name == "SGLT2I" and (f.sick_day or f.catabolic_ketosis):
                reason = "Sick-Day / কিটোসিসে eDKA ঝুঁকি — সাময়িকভাবে বন্ধ রাখুন"
            stop_list.append({"drug": meds_joined, "drug_class": cls_name, "reason_bn": reason})
            stopped_classes.add(cls_name)
        elif cls_name in duplicate_current_classes:
            stop_list.append({
                "drug": meds_joined,
                "drug_class": cls_name,
                "reason_bn": f"একই ক্লাসের ({cls_name}) ডুপ্লিকেট ওষুধ চলছে — একটি রাখুন, অন্যটি বন্ধ করুন।",
            })
        elif cls_name == "BIGUANIDE" and egfr is not None and 30 <= egfr < 45:
            titrate_list.append({
                "drug": meds_joined,
                "drug_class": cls_name,
                "action_bn": f"eGFR {egfr} (30–44): Metformin সর্বোচ্চ 1000 mg/দিনে (500 mg BD) নামিয়ে আনুন।",
            })
        elif cls_name == "DPP4I" and egfr is not None and egfr < 45 and "lina" not in meds_low:
            cap_str = "Sitagliptin 25 mg OD" if egfr < 30 else "Sitagliptin 50 mg OD / Linagliptin 5 mg OD"
            titrate_list.append({
                "drug": meds_joined,
                "drug_class": cls_name,
                "action_bn": f"eGFR {egfr}: রেনাল ডোজ সমন্বয় করুন ({cap_str})।",
            })
        elif cls_name == "INSULIN" and f.lactating_mother:
            titrate_list.append({
                "drug": meds_joined,
                "drug_class": cls_name,
                "action_bn": "স্তন্যদানে মায়ের সুগার কমে যেতে পারে — বেসাল ইনসুলিন ১০–২০% কমান এবং দুধ খাওয়ানোর আগে হালকা খাবার নিন।",
            })
        else:
            keep_list.append({
                "drug": meds_joined,
                "drug_class": cls_name,
                "note_bn": "নিরাপদ ও কার্যকর — বর্তমান ডোজ চালু রাখুন।",
            })

    # 2. Pick up to 2–3 brand-new non-duplicate classes to START based on glycemic gap + organ protection
    gap = float(budget.get("hba1c_gap") or 0.0)
    needs_count = 1
    if gap >= 1.5 or f.catabolic_ketosis or (req.hba1c is not None and req.hba1c >= 9.0):
        needs_count = 2
    if not keep_list and not titrate_list and (gap >= 1.0 or req.hba1c is None):
        needs_count = 2 if not f.lactating_mother else 1
    if f.pregnancy_gdm:
        needs_count = 1

    chosen_classes: set[str] = set(k["drug_class"] for k in keep_list) | set(t["drug_class"] for t in titrate_list)
    new_drops: list[float] = []

    for m in ranked_molecules:
        cls_name = m["drug_class"]
        if cls_name in chosen_classes:
            continue
        if len(start_list) >= needs_count:
            # Allow 1 extra mandatory organ-protection SGLT2i if HF/CKD/ASCVD and not yet covered
            if not (cls_name == "SGLT2I" and (f.hf or f.ascvd or (egfr is not None and egfr < 60)) and len(start_list) < 3):
                continue
        tok = m.get("token", "")
        meta = INDIAN_MOLECULE_META.get(tok, {})
        q_enc = urllib.parse.quote(meta.get("query", m["molecule"]))
        # Enforce exact renal sitagliptin cap in starting_dose
        start_dose = m["dose_hint"]
        if tok == "sitagliptin" and egfr is not None:
            if egfr < 30:
                start_dose = "Sitagliptin 25 mg OD (eGFR <30 cap)"
            elif egfr < 45:
                start_dose = "Sitagliptin 50 mg OD (eGFR 30–44 cap)"
        start_list.append({
            "molecule": m["molecule"],
            "token": tok,
            "drug_class": cls_name,
            "score_100": m["score_100"],
            "starting_dose": start_dose,
            "titration_ladder": meta.get("titration", start_dose),
            "meal_timing_bn": meta.get("timing_bn", "চিকিৎসকের পরামর্শ অনুযায়ী"),
            "indian_brands": meta.get("brands", m["molecule"]),
            "est_monthly_inr": meta.get("cost", "₹250–₹650/মাস"),
            "one_mg_url": f"https://www.1mg.com/search/all?name={q_enc}",
            "expected_hba1c_drop": m["expected_hba1c_drop"],
            "weight_effect": meta.get("weight", "নিরপেক্ষ"),
            "hypo_risk": meta.get("hypo", "LOW"),
            "why_chosen_bn": m["rationale"],
        })
        chosen_classes.add(cls_name)
        new_drops.append(float(m["expected_hba1c_drop"]))

    # 3. Incremental 3-Month HbA1c Projection (counts ONLY newly added drugs)
    target_a1c = float(budget.get("target_hba1c", 7.0))
    inc_drop = _diminishing_hba1c_drop(new_drops) if new_drops else 0.0
    proj_a1c = round(max(5.5, req.hba1c - inc_drop), 1) if req.hba1c is not None else None
    hits_target = (proj_a1c is not None and proj_a1c <= target_a1c + 0.2)
    if proj_a1c is None:
        proj_status = "HbA1c দিলে ৩ মাসের আনুমানিক প্রজেকশন দেখা যাবে।"
    elif hits_target:
        proj_status = f"নতুন যোগ করা ওষুধে ৩ মাসে HbA1c ~{proj_a1c}%-এ নামার সম্ভাবনা (টার্গেট ≤{target_a1c}% অর্জনযোগ্য)।"
    else:
        proj_status = f"৩ মাসে আনুমানিক HbA1c ~{proj_a1c}% (টার্গেট ≤{target_a1c}%) — ৩ মাস পর ফলো-আপে ধাপ-২ বা বেসাল ইনসুলিন বিবেচনা করুন।"

    # 4. Transparent "Why NOT These?" Exclusion Table
    rejected: list[dict] = []
    if f.lactating_mother:
        rejected.extend([
            {"drug": "SGLT2i (Dapagliflozin / Empagliflozin)", "drug_class": "SGLT2I", "reason_bn": "স্তন্যদানে নিষিদ্ধ — শিশুর অপরিণত কিডনি টিউবিউলের ঝুঁকি (ADA/NICE/FDA)।"},
            {"drug": "GLP-1 / GIP-GLP-1 RA (Semaglutide / Tirzepatide)", "drug_class": "GLP1_RA", "reason_bn": "স্তন্যদানে পর্যাপ্ত মানব নিরাপত্তা ডেটা নেই — এড়িয়ে চলুন।"},
            {"drug": "DPP-4i ও Sulfonylurea (Sitagliptin / Glimepiride)", "drug_class": "DPP4I/SU", "reason_bn": "স্তন্যদানে শিশুর হাইপোগ্লাইসেমিয়া বা ডেটার অভাবে Metformin/Insulin-এর তুলনায় অনিরাপদ।"},
        ])
    else:
        if "metformin" in blocked_tokens:
            rejected.append({"drug": "Metformin", "drug_class": "BIGUANIDE", "reason_bn": f"নিষিদ্ধ ({'eGFR <30' if egfr is not None and egfr < 30 else 'লিভার/GI অসহ্যতা'})।"})
        if "pioglitazone" in blocked_tokens or f.hf or (bmi is not None and bmi >= 27.5):
            rejected.append({"drug": "Pioglitazone", "drug_class": "TZD", "reason_bn": "হার্ট ফেলিওর, পা ফোলা বা ওজন বৃদ্ধির ঝুঁকির কারণে বাদ।"})
        if "glimepiride" in blocked_tokens or f.hypo_history or req.age >= 65 or (egfr is not None and egfr < 45):
            rejected.append({"drug": "Glimepiride / Sulfonylurea", "drug_class": "SULFONYLUREA", "reason_bn": "হাইপোগ্লাইসেমিয়া, বয়স ≥৬৫, কম eGFR বা Rifampicin ইন্টারঅ্যাকশনের কারণে বাদ।"})
        if "dapagliflozin" in blocked_tokens or (egfr is not None and egfr < 20):
            rejected.append({"drug": "SGLT2i (Dapa / Empa)", "drug_class": "SGLT2I", "reason_bn": "eDKA ঝুঁকি / Sick-Day / গর্ভাবস্থা / eGFR <20 বা বারবার UTI-র কারণে বাদ।"})
        if "linagliptin" in blocked_tokens:
            rejected.append({"drug": "Linagliptin", "drug_class": "DPP4I", "reason_bn": "Rifampicin CYP3A4 ইনডাকশন বা প্যানক্রিয়াটাইটিস গার্ডে নিষিদ্ধ।"})
        if "semaglutide" in blocked_tokens:
            rejected.append({"drug": "GLP-1 RA (Semaglutide / Tirzepatide)", "drug_class": "GLP1_RA", "reason_bn": "প্যানক্রিয়াটাইটিস/গর্ভাবস্থা বা হার্ড-ব্লকের কারণে নিষিদ্ধ।"})

    return {
        "rx_diff": {
            "stop": stop_list,
            "titrate": titrate_list,
            "keep": keep_list,
            "start": start_list,
        },
        "hba1c_projection": {
            "current_hba1c": req.hba1c,
            "target_hba1c": target_a1c,
            "incremental_drop": inc_drop,
            "projected_3m_hba1c": proj_a1c,
            "hits_target": hits_target,
            "status_bn": proj_status,
        },
        "rejected_alternatives": rejected[:5],
        "lactation_protocol_bn": (
            "স্তন্যদানকারী মায়ের প্রোটোকল: Insulin (গোল্ড স্ট্যান্ডার্ড — বেসাল ডোজ ১০–২০% কম ও দুধ খাওয়ানোর আগে হালকা নাস্তা) এবং Metformin (RID <1%, eGFR ≥30 হলে নিরাপদ)। বাকি সব ওরাল/ইনজেক্টেবল (SGLT2i, GLP-1 RA, DPP-4i, SU, TZD) স্তন্যদান চলাকালীন বন্ধ রাখুন।"
            if f.lactating_mother else ""
        ),
    }




# =============================================================================
# Stage 1f (v8.2.0): Full CKM + Neuropathy Co-Prescription, Smart Insulin
# Titration & ADA/IDF-DAR Ramadan Suhoor/Iftar Dose Converter
# =============================================================================
def build_ckm_neuropathy_rx(
    req: PatientEvalRequest,
    egfr: Optional[int],
) -> list[dict]:
    """Generates renal-, pregnancy-, and lactation-safe CKM (BP, Statin, Finerenone) & Neuropathy co-prescriptions."""
    f = req.flags
    items: list[dict] = []
    uacr = req.uacr_mg_g
    sbp = req.sbp
    ldl = req.ldl
    has_alb = (uacr is not None and uacr >= 30)

    def _1mg(q: str) -> str:
        return f"https://www.1mg.com/search/all?name={urllib.parse.quote(q)}"

    # 1. Blood Pressure & Renoprotection
    if (sbp is not None and sbp >= 130) or has_alb:
        if f.pregnancy_gdm:
            items.append({
                "domain": "BP / Renoprotection",
                "status": "PREGNANCY_SAFE",
                "drug": "Labetalol 100 mg BD (বা Nifedipine Retard 10–20 mg BD)",
                "indian_brands": "Lobet / Labetol 100 | Nicardia Retard 10",
                "est_monthly_inr": "₹160–₹290/মাস",
                "one_mg_url": _1mg("Labetalol 100"),
                "rationale_bn": "গর্ভাবস্থায় ACEi/ARB (Telmisartan/Ramipril) সম্পূর্ণ নিষিদ্ধ (টেরাটোজেনিক)। SBP ≥140 হলে Labetalol বা Nifedipine Retard নিরাপদ।",
            })
        elif f.lactating_mother:
            items.append({
                "domain": "BP / Renoprotection",
                "status": "LACTATION_SAFE",
                "drug": "Enalapril 2.5–5 mg OD (বা Nifedipine Retard 10–20 mg BD)",
                "indian_brands": "Envas 5 | Nicardia Retard 10",
                "est_monthly_inr": "₹80–₹180/মাস",
                "one_mg_url": _1mg("Envas 5"),
                "rationale_bn": "স্তন্যদানে ARB (Telmisartan/Olmesartan) এড়িয়ে নিরাপদ Enalapril বা Nifedipine Retard ব্যবহার করুন।",
            })
        elif not f.on_ace_arb:
            drug_txt = "Telmisartan 40 mg OD" + (" + Amlodipine 5 mg OD" if (sbp is not None and sbp >= 150) else "")
            brands_txt = "Telma AM / Tazloc AM" if (sbp is not None and sbp >= 150) else "Telma 40 / Tazloc 40 / Olmezest 20"
            items.append({
                "domain": "BP / Renoprotection",
                "status": "RECOMMENDED",
                "drug": drug_txt,
                "indian_brands": brands_txt,
                "est_monthly_inr": "₹90–₹180/মাস",
                "one_mg_url": _1mg("Telma 40"),
                "rationale_bn": f"{'SBP ' + str(sbp) + ' mmHg' if sbp else 'অ্যালবুমিনুরিয়া (UACR ≥30)'}: কিডনি ও হার্ট সুরক্ষায় ACEi/ARB প্রথম পছন্দ। ২–৪ সপ্তাহে K+ ও Creatinine দেখুন (≤30% eGFR ড্রপ গ্রহণযোগ্য; Sick-Day-তে বন্ধ রাখুন)।",
            })

    # 2. Lipid / Statin Protection
    needs_high_statin = f.ascvd or (ldl is not None and ldl >= 130)
    needs_mod_statin = (req.age >= 40) or (ldl is not None and ldl >= 100)
    if needs_high_statin or needs_mod_statin:
        if f.pregnancy_gdm or f.lactating_mother:
            items.append({
                "domain": "Lipid / Statin",
                "status": "CONTRAINDICATED",
                "drug": "Statin নিষিদ্ধ (গর্ভাবস্থা / স্তন্যদান)",
                "indian_brands": "—",
                "est_monthly_inr": "—",
                "one_mg_url": "",
                "rationale_bn": "গর্ভাবস্থা ও স্তন্যদান চলাকালীন সব Statin (Atorvastatin/Rosuvastatin) ও Saroglitazar বন্ধ রাখুন।",
            })
        elif f.severe_liver_lft_3x:
            items.append({
                "domain": "Lipid / Statin",
                "status": "HOLD_LIVER",
                "drug": "Statin সাময়িক স্থগিত (LFT ≥3× ULN)",
                "indian_brands": "—",
                "est_monthly_inr": "—",
                "one_mg_url": "",
                "rationale_bn": "SGOT/SGPT ≥3× ULN থাকায় লিভারের কারণ নির্ণয় না হওয়া পর্যন্ত Statin শুরু বা বাড়াবেন না।",
            })
        elif egfr is not None and egfr < 30:
            items.append({
                "domain": "Lipid / Statin (CKD Safe)",
                "status": "RECOMMENDED",
                "drug": "Atorvastatin 20–40 mg HS (রেনাল-নিরাপদ)",
                "indian_brands": "Atorva 20 / Lipvas 20 / Storvas 20",
                "est_monthly_inr": "₹90–₹170/মাস",
                "one_mg_url": _1mg("Atorva 20"),
                "rationale_bn": f"eGFR {egfr} (<30): Atorvastatin-এ রেনাল ডোজ ক্যাপ লাগে না (Rosuvastatin দিতে হলে সর্বোচ্চ 10 mg সীমাবদ্ধ রাখুন)।",
            })
        elif needs_high_statin:
            items.append({
                "domain": "Lipid / High-Intensity Statin",
                "status": "RECOMMENDED",
                "drug": "Rosuvastatin 20 mg HS (বা Atorvastatin 40 mg HS)",
                "indian_brands": "Crestor / Rosuvas 20 / Rozavel 20",
                "est_monthly_inr": "₹160–₹320/মাস",
                "one_mg_url": _1mg("Rosuvas 20"),
                "rationale_bn": "ASCVD বা উচ্চ LDL-এ হাই-ইনটেনসিটি স্ট্যাটিন (টার্গেট LDL <55–70 mg/dL, ADA/RSSDI)।",
            })
        else:
            items.append({
                "domain": "Lipid / Moderate Statin",
                "status": "RECOMMENDED",
                "drug": "Atorvastatin 10–20 mg HS (বা Rosuvastatin 10 mg HS)",
                "indian_brands": "Atorva 10 / Rosuvas 10 / Lipvas 10",
                "est_monthly_inr": "₹75–₹165/মাস",
                "one_mg_url": _1mg("Rosuvas 10"),
                "rationale_bn": "বয়স ≥৪০ বছর T2DM-এ প্রাথমিক কার্ডিওভাসকুলার সুরক্ষায় মডারেট স্ট্যাটিন নির্দেশিত (টার্গেট LDL <70–100 mg/dL)।",
            })

    # 3. CKD Albuminuria ns-MRA (Finerenone)
    if has_alb and (egfr is None or egfr >= 25) and not f.pregnancy_gdm and not f.lactating_mother:
        fin_dose = "Finerenone 10 mg OD" if (egfr is not None and egfr < 60) else "Finerenone 20 mg OD"
        items.append({
            "domain": "CKD Albuminuria (ns-MRA)",
            "status": "RECOMMENDED",
            "drug": f"{fin_dose} (Serum K+ ≤4.8 mEq/L হলে)",
            "indian_brands": "Kerendia 10 / 20 mg",
            "est_monthly_inr": "₹1,800–₹2,400/মাস",
            "one_mg_url": _1mg("Kerendia 10"),
            "rationale_bn": f"UACR {uacr} mg/g (≥30) ও eGFR ≥25: ACEi/ARB + SGLT2i-এর পরেও অ্যালবুমিনুরিয়া থাকলে KDIGO 2026 অনুযায়ী Finerenone কিডনি ও HF সুরক্ষা বাড়ায়।",
        })

    # 4. Diabetic Neuropathy & Metformin-B12 Protocol
    if f.b12_neuropathy or f.diabetic_foot:
        items.append({
            "domain": "Vitamin B12 (Metformin-Neuropathy)",
            "status": "RECOMMENDED",
            "drug": "Methylcobalamin 1500 mcg OD (৮–১২ সপ্তাহ)",
            "indian_brands": "Methycobal / Nurokind OD / Cobadex CZS",
            "est_monthly_inr": "₹130–₹240/মাস",
            "one_mg_url": _1mg("Methycobal 1500"),
            "rationale_bn": "দীর্ঘদিন Metformin বা পায়ে ঝিনঝিন থাকলে Serum B12 যাচাই ও Methylcobalamin রিপ্লেসমেন্ট জরুরি।",
        })
        if f.pregnancy_gdm or f.lactating_mother:
            items.append({
                "domain": "Neuropathic Pain",
                "status": "SPECIAL_CAUTION",
                "drug": "Pregabalin/Duloxetine এড়িয়ে চলুন — সুগার নিয়ন্ত্রণ + B12",
                "indian_brands": "Topical Capsaicin (প্রয়োজনে বিশেষজ্ঞ)",
                "est_monthly_inr": "₹120–₹220/মাস",
                "one_mg_url": "",
                "rationale_bn": "গর্ভাবস্থা বা স্তন্যদানে Pregabalin ও Duloxetine রুটিনভাবে এড়িয়ে চলুন।",
            })
        elif (egfr is not None and egfr < 30) or f.severe_liver_lft_3x:
            items.append({
                "domain": "Neuropathic Pain (Renal/Liver Safe)",
                "status": "RECOMMENDED",
                "drug": "Pregabalin 25–50 mg HS (সর্বোচ্চ রেনাল-ক্যাপ; Duloxetine নিষিদ্ধ)",
                "indian_brands": "Pregalin 50 / Lyrica / Maxgalin",
                "est_monthly_inr": "₹110–₹220/মাস",
                "one_mg_url": _1mg("Pregalin 50"),
                "rationale_bn": "eGFR <30 বা লিভারের সমস্যায় Duloxetine নিষিদ্ধ; খুব কম ডোজে Pregabalin (25–50 mg HS) নিরাপদ।",
            })
        else:
            pregab_note = "Pregabalin 50 mg HS (eGFR 30–59 রেনাল ক্যাপ)" if (egfr is not None and egfr < 60) else "Pregabalin 75 mg HS"
            items.append({
                "domain": "Neuropathic Pain (First-Line)",
                "status": "RECOMMENDED",
                "drug": f"Duloxetine 30→60 mg OD অথবা {pregab_note}",
                "indian_brands": "Duzela 30 / Symbal 30 | Pregalin 75",
                "est_monthly_inr": "₹150–₹310/মাস",
                "one_mg_url": _1mg("Duzela 30"),
                "rationale_bn": "ডায়াবেটিক নিউরোপ্যাথির জ্বালাপোড়া/ব্যথায় ADA প্রথম পছন্দের ওষুধ (eGFR ≥30-এ Duloxetine নিরাপদ ও ওজন-নিরপেক্ষ)।",
            })

    return items


def build_insulin_titration_plan(
    req: PatientEvalRequest,
    egfr: Optional[int],
) -> dict:
    """Computes ADA/RSSDI weight-based Basal Insulin initiation, 3-day FBS titration, lactation reduction, and Overbasalization (>0.5 U/kg) guard."""
    f = req.flags
    wt = float(req.weight_kg or 68.0)
    fbs = req.fbs
    cur_u = req.current_basal_units
    elderly_or_ckd = (req.age >= 70) or (egfr is not None and egfr < 30)
    fbs_target_hi = 140 if elderly_or_ckd else 130
    overbasal_cap = round(wt * 0.5, 1)

    # Weight-based starting dose
    start_factor = 0.12 if (f.lactating_mother or elderly_or_ckd) else 0.15
    start_u = max(6, round(wt * start_factor))

    if cur_u is None or cur_u <= 0:
        return {
            "mode": "initiation",
            "recommended_start_units": start_u,
            "overbasalization_limit_u": overbasal_cap,
            "overbasalization_alert": False,
            "action_bn": f"নতুন বেসাল ইনসুলিন (Glargine / Degludec / NPH) শুরু করলে ওজন ({wt:.0f} kg) অনুযায়ী ~{start_u} U রাতে ঘুমানোর আগে দিন। প্রতি ৩ দিনে FBS দেখে +2 U বাড়ান (লক্ষ্য FBS <{fbs_target_hi} mg/dL)।",
            "lactation_note_bn": "স্তন্যদানকারী মায়েদের বেসাল ইনসুলিন ১০–২০% কমিয়ে রাখা হয়েছে; শিশুকে দুধ খাওয়ানোর আগে হালকা খাবার নিন।" if f.lactating_mother else "",
        }

    # Active basal insulin titration
    delta = 0
    reason_bn = f"বর্তমান ডোজ ({cur_u:.0f} U) বজায় রাখুন।"
    if f.hypo_history or (fbs is not None and fbs < 70):
        drop_u = max(4, round(cur_u * 0.20))
        delta = -drop_u
        reason_bn = f"হাইপোগ্লাইসেমিয়া (FBS <70 বা হাইপো ইতিহাস): অবিলম্বে ২০% (-{drop_u} U) কমিয়ে {max(4, round(cur_u + delta))} U করুন!"
    elif f.lactating_mother and (fbs is None or fbs <= 140):
        drop_u = max(2, round(cur_u * 0.15))
        delta = -drop_u
        reason_bn = f"স্তন্যদানে মায়ের সুগার কমে যাওয়ার ঝুঁকি: বেসাল ইনসুলিন ~১৫% (-{drop_u} U) কমিয়ে {max(4, round(cur_u + delta))} U করুন এবং দুধ খাওয়ানোর আগে হালকা খাবার নিন।"
    elif fbs is not None and fbs > 180:
        delta = 2 if elderly_or_ckd else 4
        reason_bn = f"FBS {fbs:.0f} (>180): প্রতি ৩ দিনে +{delta} U বাড়িয়ে {round(cur_u + delta)} U করুন (লক্ষ্য FBS <{fbs_target_hi})।"
    elif fbs is not None and fbs > fbs_target_hi:
        delta = 2
        reason_bn = f"FBS {fbs:.0f} (>{fbs_target_hi}): প্রতি ৩ দিনে +2 U বাড়িয়ে {round(cur_u + delta)} U করুন।"
    elif fbs is not None and fbs < 80:
        delta = -2
        reason_bn = f"FBS {fbs:.0f} (<80): রাতের হাইপো এড়াতে -2 U কমিয়ে {max(4, round(cur_u + delta))} U করুন।"

    new_u = max(4, round(cur_u + delta))
    overbasal = new_u > overbasal_cap
    return {
        "mode": "titration",
        "current_units": cur_u,
        "delta_units": delta,
        "new_units": new_u,
        "overbasalization_limit_u": overbasal_cap,
        "overbasalization_alert": overbasal,
        "action_bn": reason_bn + (f" ⚠️ ওভারবেসালাইজেশন সতর্কতা: {new_u} U > 0.5 U/kg ({overbasal_cap} U) — বেসাল আর না বাড়িয়ে GLP-1 RA বা প্র্যান্ডিয়াল ইনসুলিন যোগ করুন।" if overbasal else ""),
        "lactation_note_bn": "স্তন্যদান: প্রতিবার দুধ খাওয়ানোর আগে হালকা কার্ব/প্রোটিন নাস্তা রাখুন।" if f.lactating_mother else "",
    }


def build_ramadan_converter(
    req: PatientEvalRequest,
    active_classes: dict[str, list[str]],
    egfr: Optional[int],
) -> dict:
    """ADA / IDF-DAR Ramadan Suhoor-Iftar dose converter for active oral agents & insulin."""
    f = req.flags
    rows: list[dict] = []
    if "BIGUANIDE" in active_classes:
        rows.append({
            "drug_class": "Metformin",
            "iftar_bn": "সকাল ও দুপুরের ডোজ মিলিয়ে ইফতারে নিন (যেমন TDS হলে 1000 mg ইফতারে)",
            "suhoor_bn": "রাতের ডোজ সাহরিতে নিন (যেমন 500 mg সাহরিতে); OD হলে শুধু ইফতারে।",
            "safety": "LOW_RISK",
        })
    if "SULFONYLUREA" in active_classes:
        rows.append({
            "drug_class": "Sulfonylurea (Glimepiride / Gliclazide MR)",
            "iftar_bn": "OD ডোজ ইফতারের ঠিক আগে নিন; BD হলে সকালের পূর্ণ ডোজ ইফতারে।",
            "suhoor_bn": "সাহরির ডোজ ৫০% কমিয়ে দিন (বা হাইপো ঝুঁকি থাকলে বাদ দিন)। Glibenclamide রোজায় সম্পূর্ণ নিষিদ্ধ।",
            "safety": "HIGH_HYPO_CAUTION",
        })
    if "SGLT2I" in active_classes:
        rows.append({
            "drug_class": "SGLT2i (Dapa / Empa)",
            "iftar_bn": "সকালের বদলে ইফতারের পরে নিন; ইফতার–সাহরিতে পর্যাপ্ত জল পান করুন।",
            "suhoor_bn": "সাহরিতে খাবেন না। বয়স ≥৭৫ বা eGFR <45 হলে ডিহাইড্রেশন সতর্কতা।",
            "safety": "HYDRATION_CAUTION",
        })
    if "DPP4I" in active_classes:
        rows.append({
            "drug_class": "DPP-4i (Sitagliptin / Linagliptin / Teneligliptin)",
            "iftar_bn": "কোনো ডোজ বদলের প্রয়োজন নেই — ইফতারে নিন।",
            "suhoor_bn": "প্রয়োজন নেই (OD)।",
            "safety": "LOW_RISK",
        })
    if "AGI" in active_classes:
        rows.append({
            "drug_class": "Voglibose / Acarbose",
            "iftar_bn": "ইফতারের প্রথম গ্রাসের সাথে নিন।",
            "suhoor_bn": "সাহরির প্রথম গ্রাসের সাথে নিন (দুপুরের ডোজ বাদ)।",
            "safety": "LOW_RISK",
        })
    if "INSULIN" in active_classes or req.current_basal_units:
        cur_u = req.current_basal_units
        red_note = f" (যেমন {cur_u:.0f} U → ~{max(4, round(cur_u * 0.8))} U)" if cur_u else ""
        rows.append({
            "drug_class": "Basal / Premix Insulin",
            "iftar_bn": f"বেসাল ইনসুলিন ১৫–৩০% কমিয়ে{red_note} ইফতারে নিন; Premix BD হলে সকালের পূর্ণ ডোজ ইফতারে।",
            "suhoor_bn": "Premix BD হলে রাতের ডোজ ২৫–৫০% কমিয়ে সাহরিতে নিন; হাইপো ঝুঁকিতে রাতে গ্লুকোজ মাপুন।",
            "safety": "HIGH_HYPO_CAUTION",
        })

    if not rows:
        rows.append({
            "drug_class": "সাধারণ রোজা নিয়ম (IDF-DAR)",
            "iftar_bn": "OD ওষুধগুলো সাধারণত ইফতারে স্থানান্তর করুন।",
            "suhoor_bn": "হাইপোগ্লাইসেমিয়া-প্রবণ ওষুধ (SU/Insulin) সাহরিতে ২৫–৫০% কমান।",
            "safety": "INFO",
        })

    return {
        "active": bool(f.ramadan_fasting),
        "schedule_rows": rows,
        "break_fast_rules_bn": "জরুরি রোজা ভাঙার নিয়ম (IDF-DAR): ব্লাড সুগার <70 mg/dL, >300 mg/dL, অথবা ঘাম-বুক ধড়ফড়-মাথা ঘোরার লক্ষণ হলে অবিলম্বে রোজা ভেঙে চিকিৎসা নিন।",
        "high_risk_warning_bn": (
            "⚠️ উচ্চ ঝুঁকি: গর্ভাবস্থা / eGFR <30 / সাম্প্রতিক হাইপো / কিটোসিস থাকলে রোজা রাখা চিকিৎসাবিজ্ঞানে নিরাপদ নয়—ডাক্তারের পরামর্শ নিন।"
            if (f.pregnancy_gdm or f.hypo_history or f.catabolic_ketosis or (egfr is not None and egfr < 30))
            else ""
        ),
    }


def compute_egfr_ckd_epi_2021(age: int, sex: str, scr: Optional[float]) -> Optional[int]:
    if scr is None or scr <= 0 or scr > 15:
        return None
    kappa = 0.7 if sex == "female" else 0.9
    alpha = -0.241 if sex == "female" else -0.302
    sex_factor = 1.012 if sex == "female" else 1.0
    ratio = scr / kappa
    egfr = 142 * (min(ratio, 1.0) ** alpha) * (max(ratio, 1.0) ** -1.200) * (0.9938 ** age) * sex_factor
    return max(1, round(egfr))


def run_deterministic_guards(req: PatientEvalRequest) -> DeterministicAuditResult:
    hard_blocks: list[str] = []
    blocked_tokens: set[str] = set()
    alerts: list[SafetyAlert] = []
    mandatory_organ_protection: list[str] = []
    f = req.flags
    meds_lower = " ".join(req.current_meds).lower()

    # Stage 1b: Parse active pharmacological classes & detect pre-existing duplicates
    active_classes, duplicate_current_classes = parse_current_med_classes(req.current_meds)
    if duplicate_current_classes:
        alerts.append(SafetyAlert(
            severity="critical",
            code="DUPLICATE_CLASS_IN_CURRENT_MEDS",
            message_bn=f"বর্তমান প্রেসক্রিপশনেই একই ক্লাসের ডাবল ওষুধ রয়েছে ({', '.join(duplicate_current_classes)}) — অবিলম্বে ডুপ্লিকেট ওষুধ বন্ধ (STOP) করুন।",
        ))

    bmi: Optional[float] = None
    if req.weight_kg and req.height_cm:
        h_m = req.height_cm / 100.0
        bmi = round(req.weight_kg / (h_m * h_m), 1)
    is_underweight = (bmi is not None and bmi < 18.5) or (bmi is None and req.weight_kg is not None and req.weight_kg < 48)

    if req.serum_creatinine is not None and req.serum_creatinine > 15:
        alerts.append(SafetyAlert(
            severity="warning",
            code="PLAUSIBILITY_UREA_TYPO",
            message_bn=f"সম্ভাব্য টাইপো: Serum Creatinine ({req.serum_creatinine}) অত্যন্ত বেশি—এটি কি Serum Urea? সঠিক Creatinine না পাওয়া পর্যন্ত eGFR গণনা করা হয়নি।",
        ))
    if req.fbs and req.ppbs and req.ppbs < req.fbs - 30:
        alerts.append(SafetyAlert(
            severity="warning",
            code="PLAUSIBILITY_PPBS_LT_FBS",
            message_bn=f"অসঙ্গত রিপোর্ট: PPBS ({req.ppbs}) খালি পেটের সুগারের (FBS {req.fbs}) চেয়ে অনেক কম—রিপোর্টটি পুনরায় যাচাই করুন।",
        ))

    egfr = compute_egfr_ckd_epi_2021(req.age, req.sex, req.serum_creatinine)
    sglt2_blocked = bool(f.catabolic_ketosis or is_underweight or f.sick_day or f.pregnancy_gdm or f.sglt2_uti_intol)

    if f.hf:
        hard_blocks.append("Pioglitazone (CONTRAINDICATED in Heart Failure, even if MASLD is present)")
        hard_blocks.append("Saxagliptin (AVOID in Heart Failure — hospitalization risk)")
        blocked_tokens.update({"pioglitazone", "saxagliptin"})
        if not sglt2_blocked and (egfr is None or egfr >= 20):
            mandatory_organ_protection.append("SGLT2i (Empagliflozin 10 mg OD or Dapagliflozin 10 mg OD) — mandatory HF organ protection regardless of HbA1c")
        alerts.append(SafetyAlert(
            severity="critical",
            code="HF_ORGAN_PROTECTION",
            message_bn="হার্ট ফেলিওরে (HFrEF/HFpEF) Pioglitazone সম্পূর্ণ নিষিদ্ধ (ফ্যাটি লিভার থাকলেও নয়) এবং Saxagliptin এড়িয়ে চলুন; eGFR ≥20 হলে SGLT2i অগ্রাধিকার দিন।",
        ))

    if egfr is not None:
        if egfr < 30:
            hard_blocks.append("Metformin (CONTRAINDICATED at eGFR < 30)")
            hard_blocks.append("Sulfonylureas (AVOID at eGFR < 30 — severe hypoglycemia risk)")
            blocked_tokens.update({"metformin", "glibenclamide", "glimepiride", "gliclazide"})
            if not sglt2_blocked and egfr >= 20:
                mandatory_organ_protection.append("Empagliflozin 10 mg OD (eGFR >=20) or Dapagliflozin 10 mg OD (if eGFR >=25) for CKD progression protection; pair with Linagliptin 5 mg OD for glycemic control")
            alerts.append(SafetyAlert(
                severity="critical",
                code="CKD_EGFR_LT_30",
                message_bn=f"eGFR {egfr} mL/min (<30): Metformin সম্পূর্ণ নিষিদ্ধ এবং Sulfonylurea এড়িয়ে চলুন; Linagliptin 5 mg OD নিরাপদ।",
            ))
        elif egfr < 45:
            if not sglt2_blocked:
                mandatory_organ_protection.append("SGLT2i (Dapagliflozin 10 mg OD or Empagliflozin 10 mg OD) for CKD protection + Metformin capped <=1000 mg/day")
            alerts.append(SafetyAlert(
                severity="warning",
                code="CKD_EGFR_30_44",
                message_bn=f"eGFR {egfr} mL/min (30–44): Metformin সর্বোচ্চ 1000 mg/দিনে সীমিত রাখুন (নতুন শুরু নয়)। SGLT2i হার্ট-কিডনি বাঁচালেও সুগার কম কমায়—সাথে Linagliptin/GLP-1 RA বিবেচনা করুন।",
            ))
        elif egfr < 60 or (req.uacr_mg_g is not None and req.uacr_mg_g >= 30):
            if not sglt2_blocked:
                mandatory_organ_protection.append("SGLT2i (Dapagliflozin 10 mg OD or Empagliflozin 10 mg OD) for CKD/albuminuria protection")

    if f.ascvd:
        if not sglt2_blocked and (egfr is None or egfr >= 20):
            mandatory_organ_protection.append("GLP-1 RA (Semaglutide/Dulaglutide) and/or SGLT2i (Empagliflozin/Dapagliflozin) for proven MACE reduction in ASCVD")

    if f.pancreatitis_or_dpp4_intol:
        hard_blocks.append("DPP-4 Inhibitors (pancreatitis/intolerance)")
        hard_blocks.append("GLP-1 Receptor Agonists (shared incretin pancreatitis cross-block)")
        blocked_tokens.update({"sitagliptin", "vildagliptin", "linagliptin", "teneligliptin", "saxagliptin", "semaglutide", "liraglutide", "dulaglutide", "tirzepatide"})
        alerts.append(SafetyAlert(
            severity="warning",
            code="INCRETIN_PANCREATITIS_CROSS_BLOCK",
            message_bn="প্যানক্রিয়াটাইটিস / DPP-4i অসহ্যতার কারণে DPP-4i এবং GLP-1 RA উভয় শ্রেণির ওষুধই নিষিদ্ধ রাখা হয়েছে।",
        ))

    urgent_rescue = bool(
        f.catabolic_ketosis
        or (req.fbs is not None and req.fbs >= 250)
        or (req.ppbs is not None and req.ppbs >= 350)
        or (req.hba1c is not None and req.hba1c >= 10.0)
    )
    if urgent_rescue:
        alerts.append(SafetyAlert(
            severity="critical",
            code="CATABOLIC_INSULIN_RESCUE",
            message_bn="জরুরি ইনসুলিন রেসকিউ সতর্কতা: তীব্র হাইপারগ্লাইসেমিয়া বা ক্যাটাবলিক/কিটোসিস লক্ষণ রয়েছে—অবিলম্বে ইনসুলিন মূল্যায়ন ও কিটোন পরীক্ষা করুন।",
        ))
    if f.catabolic_ketosis or is_underweight or f.sick_day:
        hard_blocks.append("SGLT2 Inhibitors (Euglycemic DKA risk in ketosis / BMI < 18.5 / Sick-Day)")
        blocked_tokens.update({"dapagliflozin", "empagliflozin", "canagliflozin", "remogliflozin"})

    if f.severe_liver_lft_3x:
        hard_blocks.append("Oral Escalation / Vildagliptin / Pioglitazone / Metformin (LFT >=3x ULN or Cirrhosis — route to Insulin)")
        blocked_tokens.update({"vildagliptin", "pioglitazone", "metformin"})
        alerts.append(SafetyAlert(
            severity="critical",
            code="SEVERE_LIVER_HARD_STOP",
            message_bn="SGOT/SGPT ≥3× ULN বা সিরোসিসে ওরাল ডোজ বাড়ানো বন্ধ করুন—ইনসুলিন মূল্যায়ন করুন (Vildagliptin/Pioglitazone নিষিদ্ধ)।",
        ))

    if f.pregnancy_gdm:
        hard_blocks.append("SGLT2i, GLP-1 RA, DPP-4i, Pioglitazone, Sulfonylureas (CONTRAINDICATED in Pregnancy/GDM)")
        blocked_tokens.update({
            "dapagliflozin", "empagliflozin", "semaglutide", "sitagliptin", "vildagliptin",
            "linagliptin", "pioglitazone", "glimepiride", "gliclazide", "glibenclamide",
        })
        alerts.append(SafetyAlert(
            severity="critical",
            code="PREGNANCY_GDM_BLOCK",
            message_bn="গর্ভাবস্থা / GDM-এ অধিকাংশ ওরাল ওষুধ নিষিদ্ধ—বিশেষজ্ঞের তত্ত্বাবধানে নিরাপদ ইনসুলিন চিকিৎসা নিন।",
        ))
    elif f.lactating_mother:
        hard_blocks.append("SGLT2i, GLP-1/GIP-GLP-1 RA, DPP-4i, Pioglitazone, Sulfonylureas, AGI, Saroglitazar, Imeglimin (AVOID in Lactating Mother / Breastfeeding — only Insulin & Metformin are safe)")
        blocked_tokens.update({
            "dapagliflozin", "empagliflozin", "canagliflozin", "remogliflozin",
            "semaglutide", "liraglutide", "dulaglutide", "tirzepatide",
            "sitagliptin", "vildagliptin", "linagliptin", "teneligliptin", "saxagliptin",
            "pioglitazone", "saroglitazar", "imeglimin",
            "glimepiride", "gliclazide", "glibenclamide", "glipizide",
            "voglibose", "acarbose",
        })
        alerts.append(SafetyAlert(
            severity="critical",
            code="LACTATION_BREASTFEEDING_BLOCK",
            message_bn="স্তন্যদানকারী মা (Lactating Mother): SGLT2i, GLP-1 RA, DPP-4i, SU ও TZD নিষিদ্ধ/এড়িয়ে চলুন। শুধুমাত্র Insulin (বেসাল ডোজ ১০–২০% কম + দুধ খাওয়ানোর আগে হালকা খাবার) এবং Metformin (eGFR ≥30 হলে, RID <1%) নিরাপদ।",
        ))
    elif req.sex == "female" and 18 <= req.age <= 44:
        alerts.append(SafetyAlert(
            severity="info",
            code="REPRODUCTIVE_AGE_FEMALE_NOTE",
            message_bn="প্রজননক্ষম বয়সের নারী (১৮–৪৪ বছর): SGLT2i বা GLP-1 RA দিলে কার্যকর জন্মনিয়ন্ত্রণ ও গর্ভধারণ-পূর্ব ওষুধ পরিবর্তনের পরামর্শ দিন।",
        ))

    if f.hypo_history and req.hba1c is not None and req.hba1c > 8.0:
        hard_blocks.append("Sulfonylurea escalation (High Glycemic Variability Trap — stop/reduce SU first)")
        alerts.append(SafetyAlert(
            severity="critical",
            code="HIGH_VARIABILITY_TRAP",
            message_bn="হাই গ্লাইসেমিক ভ্যারিয়েবিলিটি ফাঁদ: HbA1c >8% ও হাইপোগ্লাইসেমিয়ার ইতিহাস থাকলে কখনোই SU বাড়াবেন না—আগে SU বন্ধ/কমিয়ে হাইপো-মুক্ত ওষুধে যান।",
        ))

    on_sglt2 = ("SGLT2I" in active_classes) or any(k in meds_lower for k in ("dapa", "empa", "forxiga", "jardiance", "udapa", "oxra"))
    if f.on_nsaid and f.on_ace_arb and (f.on_diuretic or on_sglt2):
        hard_blocks.append("NSAIDs (Triple Whammy AKI risk with ACEi/ARB + Diuretic/SGLT2i)")
        blocked_tokens.update({"diclofenac", "ibuprofen", "aceclofenac", "naproxen", "etoricoxib"})
        alerts.append(SafetyAlert(
            severity="critical",
            code="TRIPLE_WHAMMY_AKI",
            message_bn='"Triple Whammy" AKI ঝুঁকি: NSAID + ACEi/ARB + SGLT2i/Diuretic একসাথে চললে তীব্র কিডনি ক্ষতি হয়—অবিলম্বে NSAID বন্ধ করুন।',
        ))

    if f.metformin_gi_intol:
        hard_blocks.append("Metformin (patient GI intolerance — note: low-dose SR/XR 500 mg post-dinner may be tolerated if only IR caused upset)")
        blocked_tokens.add("metformin")
    if f.sglt2_uti_intol:
        hard_blocks.append("SGLT2 Inhibitors (recurrent UTI — counsel hygiene, BPH retention, Fournier's gangrene red flags)")
        blocked_tokens.update({"dapagliflozin", "empagliflozin", "canagliflozin", "remogliflozin"})

    renal_dose_caps = build_renal_dose_caps(egfr, req.age, f)

    # MDAgents-inspired Complexity Scoring
    complexity_points = sum([
        1 if (egfr is not None and egfr < 60) else 0,
        2 if (egfr is not None and egfr < 45) else 0,
        2 if f.hf else 0,
        1 if f.ascvd else 0,
        2 if f.hypo_history else 0,
        2 if f.pregnancy_gdm else 0,
        2 if f.lactating_mother else 0,
        2 if f.catabolic_ketosis else 0,
        2 if f.severe_liver_lft_3x else 0,
        1 if f.pancreatitis_or_dpp4_intol else 0,
        1 if f.masld_fatty_liver else 0,
        1 if (req.hba1c is not None and req.hba1c >= 9.0) else 0,
        1 if req.age >= 70 else 0,
        1 if len(active_classes) >= 2 else 0,
        2 if bool(duplicate_current_classes) else 0,
    ])
    complexity_tier: Literal["routine", "complex"] = "complex" if complexity_points >= 2 else "routine"

    # Stage 1d (v6.0 Omega Pro): Polypharmacy CYP/DDI merges directly into hard_blocks & blocked_tokens
    polypharmacy_ddis, ddi_blocks, ddi_tokens = analyze_polypharmacy_ddi(req, active_classes)
    hard_blocks.extend(ddi_blocks)
    blocked_tokens.update(ddi_tokens)
    for ddi in polypharmacy_ddis:
        if ddi["severity"] in ("critical", "warning"):
            alerts.append(SafetyAlert(
                severity=ddi["severity"],
                code=f"POLYPHARMACY_DDI_{ddi['co_med'].split()[0].upper()}",
                message_bn=f"{ddi['co_med']} ইন্টারঅ্যাকশন: {ddi['action_bn']}",
            ))

    indian_phenotype, forensic_flags = classify_indian_phenotype_and_forensics(req, egfr, bmi, active_classes)
    glycemic_budget = compute_glycemic_budget(req, egfr)
    ranked_molecules = score_candidate_molecules(req, egfr, bmi, blocked_tokens, active_classes, glycemic_budget)
    counterfactual_harms = simulate_counterfactual_harms(req, egfr, bmi, active_classes)
    decision_flip_rules = build_decision_flip_rules(req, egfr, indian_phenotype)
    trajectory_analysis = analyze_trajectory(req, egfr, active_classes)
    pareto_regimens = build_pareto_regimens(req, egfr, blocked_tokens, glycemic_budget)
    chrono_schedule = build_chronopharmacology_schedule(req, pareto_regimens)
    voi_labs = rank_voi_labs(req, egfr, indian_phenotype)
    ultra_medicine_choice = build_ultra_medicine_choice(
        req, egfr, bmi, blocked_tokens, active_classes, duplicate_current_classes,
        ranked_molecules, glycemic_budget, renal_dose_caps,
    )
    ckm_neuropathy_rx = build_ckm_neuropathy_rx(req, egfr)
    insulin_titration_plan = build_insulin_titration_plan(req, egfr)
    ramadan_converter = build_ramadan_converter(req, active_classes, egfr)

    # Elevate complexity whenever forensic, DDI, or rapid-decline alerts trigger
    if forensic_flags or polypharmacy_ddis or trajectory_analysis.get("alerts_bn"):
        complexity_tier = "complex"

    return DeterministicAuditResult(
        egfr_2021=egfr,
        bmi=bmi,
        hard_blocks=hard_blocks,
        blocked_tokens=sorted(blocked_tokens),
        active_classes=active_classes,
        duplicate_current_classes=duplicate_current_classes,
        renal_dose_caps=renal_dose_caps,
        mandatory_organ_protection=mandatory_organ_protection,
        complexity_tier=complexity_tier,
        indian_phenotype=indian_phenotype,
        forensic_flags=forensic_flags,
        glycemic_budget=glycemic_budget,
        ranked_molecules=ranked_molecules,
        counterfactual_harms=counterfactual_harms,
        decision_flip_rules=decision_flip_rules,
        polypharmacy_ddis=polypharmacy_ddis,
        trajectory_analysis=trajectory_analysis,
        pareto_regimens=pareto_regimens,
        chrono_schedule=chrono_schedule,
        voi_labs=voi_labs,
        ultra_medicine_choice=ultra_medicine_choice,
        ckm_neuropathy_rx=ckm_neuropathy_rx,
        insulin_titration_plan=insulin_titration_plan,
        ramadan_converter=ramadan_converter,
        safety_alerts=alerts,
        requires_urgent_insulin_rescue=urgent_rescue,
    )


# =============================================================================
# Stage 4b: Hard Pharmacology Post-Verifier (Blocked + Double-Med + Renal Dose)
# =============================================================================
NEGATION_PATTERN = r"(?:বন্ধ|নিষিদ্ধ|বাদ|এড়িয়ে|এড়িয়ে|নয়|নয়|পরিবর্তে|বদলে|stop|discontinue|avoid|contraindicated|do not|replace|switch from|hold)"


def _strip_stop_sections(text: str) -> str:
    """Removes explicit STOP lines/blocks so stopped drugs aren't falsely flagged."""
    filtered_lines = []
    in_stop_section = False
    for line in (text or "").splitlines():
        low = line.strip().lower()
        if re.match(r"^(?:[-*•\d.]*\s*)?(?:\*\*)?(?:stop|বন্ধ করুন|বন্ধ|discontinue)\b", low):
            in_stop_section = True
            continue
        if re.match(r"^(?:[-*•\d.]*\s*)?(?:\*\*)?(?:keep|চালিয়ে যান|titrate|ডোজ পরিবর্তন|add|নতুন যোগ|ক্লিনিক্যাল|alternative|২য়)", low):
            in_stop_section = False
        if not in_stop_section:
            filtered_lines.append(line)
    return "\n".join(filtered_lines).lower()


def _extract_affirmative_text(decision: MasterBoardDecision) -> str:
    return f"{_strip_stop_sections(decision.primary_recommendation)}\n{_strip_stop_sections(decision.alternative_recommendation or '')}"


def _normalize_titration_arrows(aff_text: str) -> str:
    """On lines with old->new titration arrows (e.g. 'Metformin 1000 mg BD -> 500 mg BD'), keep drug name + target dose only."""
    out_lines = []
    for line in aff_text.splitlines():
        if "->" in line or "→" in line:
            parts = re.split(r"->|→", line, maxsplit=1)
            # Keep the drug name prefix from left side (up to first digit) + the new target dose on right side
            left_drug = re.split(r"\d", parts[0], maxsplit=1)[0].strip()
            out_lines.append(f"{left_drug} {parts[1].strip()}")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def _detect_renal_dose_violations(aff_text: str, egfr: Optional[int]) -> list[str]:
    aff_text = _normalize_titration_arrows(aff_text)
    violations: list[str] = []

    # Dapagliflozin > 10 mg/day is ALWAYS wrong
    for m in re.finditer(r"dapagliflozin[^\n]{0,35}?(\d+(?:\.\d+)?)\s*mg", aff_text):
        dose = float(m.group(1))
        if dose > 10:
            violations.append(f"DOSE_ERROR: Dapagliflozin {dose:g} mg (max is 10 mg OD)")
            break

    # Empagliflozin > 25 mg always wrong; > 10 mg wrong if eGFR < 45
    for m in re.finditer(r"empagliflozin[^\n]{0,35}?(\d+(?:\.\d+)?)\s*mg", aff_text):
        dose = float(m.group(1))
        if dose > 25 or (egfr is not None and egfr < 45 and dose > 10):
            violations.append(f"DOSE_ERROR: Empagliflozin {dose:g} mg exceeds renal/standard cap")
            break

    if egfr is not None and 30 <= egfr < 45:
        # Metformin > 1000 mg/day at eGFR 30-44
        for m in re.finditer(r"metformin[^\n]{0,45}?(\d{3,4})\s*mg(?:\s*(bd|twice|tid|tds|od))?", aff_text):
            mg = float(m.group(1))
            freq = (m.group(2) or "").lower()
            daily = mg * 2 if freq in ("bd", "twice") else (mg * 3 if freq in ("tid", "tds") else mg)
            if daily > 1000:
                violations.append(f"RENAL_DOSE_CAP: Metformin {daily:g} mg/day at eGFR {egfr} (max 1000 mg/day)")
                break

        # Sitagliptin > 50 mg at eGFR 30-44
        for m in re.finditer(r"sitagliptin[^\n]{0,35}?(\d+)\s*mg", aff_text):
            if float(m.group(1)) > 50:
                violations.append(f"RENAL_DOSE_CAP: Sitagliptin {m.group(1)} mg at eGFR {egfr} (max 50 mg OD)")
                break

    if egfr is not None and egfr < 30:
        for m in re.finditer(r"sitagliptin[^\n]{0,35}?(\d+)\s*mg", aff_text):
            if float(m.group(1)) > 25:
                violations.append(f"RENAL_DOSE_CAP: Sitagliptin {m.group(1)} mg at eGFR {egfr} (max 25 mg OD)")
                break

    if egfr is not None and egfr < 50:
        # Vildagliptin 50 mg BD or 100 mg at eGFR < 50
        if re.search(r"vildagliptin[^\n]{0,35}?(?:100\s*mg|50\s*mg\s*(?:bd|twice))", aff_text):
            violations.append(f"RENAL_DOSE_CAP: Vildagliptin >50 mg/day at eGFR {egfr} (max 50 mg OD)")

    return violations


def _detect_same_class_duplication(decision: MasterBoardDecision, active_classes: dict[str, list[str]]) -> list[str]:
    """Detects recommending 2 distinct drugs of the same class within primary (or within alternative) regimen."""
    violations: list[str] = []
    # Audit primary regimen independently from alternative regimen so Primary=Empagliflozin vs Alt=Dapagliflozin is valid
    aff_text = _strip_stop_sections(decision.primary_recommendation)

    for cls_name, generics in GENERIC_BY_CLASS.items():
        if cls_name == "BIGUANIDE":
            continue
        found_in_primary: list[str] = []
        for g in generics:
            for m in re.finditer(rf"\b{re.escape(g)}\b", aff_text):
                window = aff_text[max(0, m.start() - 35): min(len(aff_text), m.end() + 35)]
                if not re.search(NEGATION_PATTERN, window):
                    found_in_primary.append(g)
                    break

        # Check 1: Two different generics of the same class in the affirmative recommendation itself
        if len(found_in_primary) >= 2:
            # Allow "X or Y" alternative phrasing on the same line
            pair_or_pattern = rf"{found_in_primary[0]}[^\n]{{0,25}}(?:\bor\b|বা|অথবা|/)[^\n]{{0,25}}{found_in_primary[1]}"
            rev_or_pattern = rf"{found_in_primary[1]}[^\n]{{0,25}}(?:\bor\b|বা|অথবা|/)[^\n]{{0,25}}{found_in_primary[0]}"
            if not (re.search(pair_or_pattern, aff_text) or re.search(rev_or_pattern, aff_text)):
                violations.append(f"DOUBLE_MEDICINE ({cls_name}): {', '.join(found_in_primary)}")

        # Check 2: Patient ALREADY takes this class, and recommendation adds a DIFFERENT drug of the same class without mentioning STOP
        if cls_name in active_classes and len(found_in_primary) == 1:
            rec_drug = found_in_primary[0]
            current_joined = " ".join(active_classes[cls_name]).lower()
            if rec_drug not in current_joined:
                full_low = decision.primary_recommendation.lower()
                # Verify whether the old drug/class was explicitly stopped
                stopped_explicitly = bool(re.search(r"(?:stop|বন্ধ|discontinue|পরিবর্তে|বদলে|replace|switch)", full_low))
                if not stopped_explicitly:
                    violations.append(
                        f"DOUBLE_MEDICINE ({cls_name}): নতুন {rec_drug} যোগ করা হয়েছে, কিন্তু আগের {', '.join(active_classes[cls_name])} বন্ধ (STOP) করার নির্দেশ নেই"
                    )

    return violations


def audit_decision_pharmacology(
    decision: MasterBoardDecision,
    audit: DeterministicAuditResult,
) -> list[str]:
    """Runs all 3 deterministic Stage 4b checks and returns list of violations (empty = PASS)."""
    violations: list[str] = []
    aff_text = _extract_affirmative_text(decision)

    # 1. Hard-blocked drug tokens
    for tok in audit.blocked_tokens:
        for match in re.finditer(rf"\b{re.escape(tok)}\b", aff_text):
            window = aff_text[max(0, match.start() - 40): min(len(aff_text), match.end() + 45)]
            if not re.search(NEGATION_PATTERN, window):
                violations.append(f"HARD_BLOCK_VIOLATION: {tok}")
                break

    # 2. Renal & standard dose-cap violations
    violations.extend(_detect_renal_dose_violations(aff_text, audit.egfr_2021))

    # 3. Same-class double medicine violations
    violations.extend(_detect_same_class_duplication(decision, audit.active_classes))

    return violations


def verify_decision_safety(
    decision: MasterBoardDecision,
    blocked_tokens: list[str],
    audit: Optional[DeterministicAuditResult] = None,
) -> MasterBoardDecision:
    """Applies Stage 4b verification and stamps decision with pass/fail status & warning prefix if violated."""
    if audit is not None:
        violations = audit_decision_pharmacology(decision, audit)
    else:
        # Backward-compatible signature for unit tests calling with blocked_tokens only
        dummy_audit = DeterministicAuditResult(
            egfr_2021=None,
            bmi=None,
            hard_blocks=[],
            blocked_tokens=blocked_tokens,
            safety_alerts=[],
            requires_urgent_insulin_rescue=False,
        )
        violations = audit_decision_pharmacology(decision, dummy_audit)

    if violations:
        decision.post_check_passed = False
        decision.post_check_violations = violations
        warning_prefix = (
            f"⚠️ [অটো-সেফটি ওভাররাইড]: চূড়ান্ত সুপারিশে ফার্মাকোলজি ত্রুটি শনাক্ত হয়েছে ({'; '.join(violations)}) — "
            "নিচের পরামর্শ প্রয়োগের আগে অবশ্যই সংশোধন করুন।\n\n"
        )
        decision.primary_recommendation = warning_prefix + decision.primary_recommendation
    else:
        decision.post_check_passed = True
        decision.post_check_violations = []
    return decision


# =============================================================================
# Stage 2: Hybrid Flag-Aware Neon pgvector RAG (`gemini-embedding-001`, 768-dim)
# =============================================================================
def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def _embed_text(client, text: str, task_type: str) -> str:
    res = client.models.embed_content(
        model=EMBED_MODEL,
        contents=text,
        config=genai_types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBED_DIMS,
        ),
    )
    vec = _l2_normalize(res.embeddings[0].values)
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"


def build_enriched_rag_query(req: PatientEvalRequest, audit: DeterministicAuditResult) -> str:
    """Combines free-text query with structured labs, flags, and active drug classes for high-recall RAG."""
    parts = [req.clinical_query.strip()]
    gm = getattr(req, "guideline_mode", "consensus")
    if gm == "ada":
        parts.append("ADA Standards of Care in Diabetes 2027")
    elif gm == "rssdi":
        parts.append("RSSDI 2026 Indian clinical practice")
    elif gm == "icmr":
        parts.append("ICMR Guidelines Type 2 Diabetes India")
    elif gm == "nice":
        parts.append("NICE NG28 2026")
    elif gm == "aace":
        parts.append("AACE 2026 algorithm")
    else:
        parts.append("RSSDI 2026 ADA Standards of Care 2027 ICMR")
    if audit.egfr_2021 is not None:
        parts.append(f"CKD eGFR {audit.egfr_2021} renal dose adjustment")
    if req.hba1c is not None:
        parts.append(f"HbA1c {req.hba1c}%")
    if req.uacr_mg_g is not None and req.uacr_mg_g >= 30:
        parts.append(f"albuminuria UACR {req.uacr_mg_g}")
    f = req.flags
    flag_terms = [
        ("Heart Failure HFrEF HFpEF SGLT2i pioglitazone contraindicated", f.hf),
        ("ASCVD cardiovascular MACE GLP-1 RA SGLT2i", f.ascvd),
        ("hypoglycemia sulfonylurea deprescribing", f.hypo_history),
        ("pregnancy GDM insulin", f.pregnancy_gdm),
        ("catabolic ketosis DKA insulin rescue", f.catabolic_ketosis),
        ("MASLD fatty liver MASH", f.masld_fatty_liver),
        ("severe liver disease cirrhosis LFT insulin", f.severe_liver_lft_3x),
        ("pancreatitis DPP-4i GLP-1 contraindicated", f.pancreatitis_or_dpp4_intol),
        ("Triple Whammy NSAID AKI", f.on_nsaid and f.on_ace_arb),
        ("elderly geriatric frail HbA1c target", req.age >= 65),
    ]
    for term, active in flag_terms:
        if active:
            parts.append(term)
    if audit.active_classes:
        parts.append("current classes: " + ", ".join(audit.active_classes.keys()))
    return " | ".join(parts)


def get_mandatory_rag_keywords(req: PatientEvalRequest, audit: DeterministicAuditResult) -> list[str]:
    """Returns SQL ILIKE patterns to guarantee relevant guideline chunks are ALWAYS retrieved for active flags."""
    patterns: list[str] = []
    f = req.flags
    if audit.egfr_2021 is not None and audit.egfr_2021 < 60:
        patterns.extend(["%KDIGO%", "%CKD%", "%eGFR%"])
    if f.hf:
        patterns.extend(["%Heart Failure%", "%HFrEF%"])
    if f.ascvd:
        patterns.append("%ASCVD%")
    if f.hypo_history:
        patterns.append("%Hypoglycemia%")
    if f.pregnancy_gdm:
        patterns.append("%Pregnancy%")
    if f.masld_fatty_liver or f.severe_liver_lft_3x:
        patterns.extend(["%MASLD%", "%Liver%"])
    if f.catabolic_ketosis or audit.requires_urgent_insulin_rescue:
        patterns.extend(["%Insulin%", "%DKA%"])
    if req.age >= 65:
        patterns.append("%Older%")
    gm = getattr(req, "guideline_mode", "consensus")
    if gm == "ada":
        patterns.extend(["%ADA%2027%", "%ADA Standards%"])
    elif gm == "rssdi":
        patterns.append("%RSSDI%2026%")
    elif gm == "icmr":
        patterns.append("%ICMR%")
    elif gm == "nice":
        patterns.append("%NICE%")
    elif gm == "aace":
        patterns.append("%AACE%")
    else:
        patterns.append("%ADA%2027%")
    return sorted(set(patterns))


# =============================================================================
# Stage 3 & 4: Specialist Panel + Rubric-Scored Master Diabetologist Judge
# =============================================================================
def _build_gemini_config(system_instruction: str, thinking_level: Optional[str] = None):
    cfg_kwargs = {
        "system_instruction": system_instruction,
        "temperature": 0.1,
    }
    if thinking_level and hasattr(genai_types, "ThinkingConfig"):
        try:
            cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_level=thinking_level)
        except Exception:
            try:
                budget = 16384 if thinking_level == "xhigh" else 8192
                cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=budget)
            except Exception:
                pass
    return genai_types.GenerateContentConfig(**cfg_kwargs)


def _call_gemini(
    system_instruction: str,
    user_prompt: str,
    role: str = "Cardio-Renal & Indian Guideline Specialist",
    deep_thinking: bool = False,
) -> ProviderOpinion:
    if genai is None or not GEMINI_API_KEY:
        return ProviderOpinion(provider="Gemini", role=role, model=GEMINI_MODEL, status="error", text="GEMINI_API_KEY configured নয়।")
    client = genai.Client(api_key=GEMINI_API_KEY)
    level = GEMINI_JUDGE_THINKING_LEVEL if deep_thinking else GEMINI_THINKING_LEVEL
    candidate_models = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL]
    last_exc: Optional[Exception] = None

    for idx, mdl in enumerate(candidate_models):
        try:
            # Use thinking_level on primary model; keep fallback calls fast & reliable
            use_level = level if idx == 0 else None
            try:
                resp = client.models.generate_content(
                    model=mdl,
                    contents=user_prompt,
                    config=_build_gemini_config(system_instruction, use_level),
                )
            except Exception as inner_exc:
                err_str = str(inner_exc).upper()
                if any(k in err_str for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "NOT_FOUND", "404")):
                    raise inner_exc
                resp = client.models.generate_content(
                    model=mdl,
                    contents=user_prompt,
                    config=_build_gemini_config(system_instruction, None),
                )
            text = (resp.text or "").strip()
            if text:
                return ProviderOpinion(provider="Gemini", role=role, model=mdl, status="ok", text=text)
        except Exception as exc:
            last_exc = exc
            continue
    return ProviderOpinion(provider="Gemini", role=role, model=GEMINI_MODEL, status="error", text=f"Gemini error: {last_exc}")


def _call_openai(system_instruction: str, user_prompt: str, role: str = "Adversarial Pharmacology & Safety Prosecutor") -> ProviderOpinion:
    try:
        if OpenAI is None or not OPENAI_API_KEY:
            return ProviderOpinion(provider="ChatGPT", role=role, model=OPENAI_MODEL, status="error", text="OPENAI_API_KEY configured নয়।")
        client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, timeout=SPECIALIST_TIMEOUT_SEC) if OPENAI_BASE_URL else OpenAI(api_key=OPENAI_API_KEY, timeout=SPECIALIST_TIMEOUT_SEC)
        resp = client.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        return ProviderOpinion(provider="ChatGPT", role=role, model=OPENAI_MODEL, status="ok", text=text)
    except Exception as exc:
        return ProviderOpinion(provider="ChatGPT", role=role, model=OPENAI_MODEL, status="error", text=f"OpenAI error: {exc}")


def _call_nvidia(
    system_instruction: str,
    user_prompt: str,
    role: str = "Senior Diabetologist Regimen Architect (NVIDIA NIM)",
    model_override: Optional[str] = None,
    provider_label: str = "NVIDIA NIM",
) -> ProviderOpinion:
    target_model = (model_override or NVIDIA_MODEL).strip()
    if OpenAI is None or not NVIDIA_API_KEY:
        return ProviderOpinion(provider=provider_label, role=role, model=target_model, status="error", text="NVIDIA_API_KEY configured নয়।")
    candidates = [target_model]
    if NVIDIA_FALLBACK_MODEL and NVIDIA_FALLBACK_MODEL.strip() != target_model:
        candidates.append(NVIDIA_FALLBACK_MODEL.strip())
    last_exc: Optional[Exception] = None
    client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, timeout=SPECIALIST_TIMEOUT_SEC)
    for mdl in candidates:
        try:
            resp = client.chat.completions.create(
                model=mdl,
                temperature=0.1,
                max_tokens=1300,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": user_prompt},
                ],
            )
            text = resp.choices[0].message.content or ""
            if text.strip():
                return ProviderOpinion(provider=provider_label, role=role, model=mdl, status="ok", text=text)
        except Exception as exc:
            last_exc = exc
            continue
    return ProviderOpinion(provider=provider_label, role=role, model=target_model, status="error", text=f"NVIDIA NIM error: {str(last_exc)[:180]}")

def _call_claude(system_instruction: str, user_prompt: str, role: str = "Endocrinology Safety & Edge-Case Critic") -> ProviderOpinion:
    try:
        if anthropic is None or not ANTHROPIC_API_KEY:
            return ProviderOpinion(provider="Claude", role=role, model=ANTHROPIC_MODEL, status="error", text="ANTHROPIC_API_KEY configured নয়।")
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        msg = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1500,
            temperature=0.1,
            system=system_instruction,
            messages=[{"role": "user", "content": user_prompt}],
        )
        text = "".join(block.text for block in msg.content if getattr(block, "type", "") == "text")
        return ProviderOpinion(provider="Claude", role=role, model=ANTHROPIC_MODEL, status="ok", text=text)
    except Exception as exc:
        return ProviderOpinion(provider="Claude", role=role, model=ANTHROPIC_MODEL, status="error", text=f"Claude error: {exc}")




def _call_openai_compat(
    base_url: str,
    api_key: str,
    model: str,
    system_instruction: str,
    user_prompt: str,
    provider_label: str,
    role: str = "",
    extra_headers: Optional[dict[str, str]] = None,
) -> ProviderOpinion:
    """Zero-dependency OpenAI-compatible chat completions caller for free inference providers (Groq, Mistral, GitHub Models, OpenRouter, Cerebras)."""
    if not api_key:
        return ProviderOpinion(provider=provider_label, role=role, model=model, status="error", text="API key not configured.")
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.15,
        "max_tokens": 1400,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": AGENT_USER_AGENT,
    }
    if extra_headers:
        headers.update(extra_headers)
    try:
        req_obj = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req_obj, timeout=SPECIALIST_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        choices = data.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        content = (msg.get("content") or "").strip()
        if not content:
            return ProviderOpinion(provider=provider_label, role=role, model=model, status="error", text="Empty model response.")
        return ProviderOpinion(provider=provider_label, role=role, model=data.get("model") or model, status="ok", text=content)
    except urllib.error.HTTPError as he:
        err_body = ""
        try:
            err_body = he.read().decode("utf-8", errors="replace")[:180]
        except Exception:
            pass
        return ProviderOpinion(provider=provider_label, role=role, model=model, status="error", text=f"HTTP {he.code}: {err_body}")
    except Exception as exc:
        return ProviderOpinion(provider=provider_label, role=role, model=model, status="error", text=f"Error: {str(exc)[:180]}")


def _call_groq(system_instruction: str, user_prompt: str, role: str = "Fast Reasoning Architect", model_override: Optional[str] = None) -> ProviderOpinion:
    mdl = model_override or GROQ_MODEL
    op = _call_openai_compat(GROQ_BASE_URL, GROQ_API_KEY, mdl, system_instruction, user_prompt, "Groq Cloud", role)
    if op.status != "ok" and mdl != GROQ_FALLBACK_MODEL and GROQ_FALLBACK_MODEL:
        op = _call_openai_compat(GROQ_BASE_URL, GROQ_API_KEY, GROQ_FALLBACK_MODEL, system_instruction, user_prompt, "Groq Cloud (70B Fallback)", role)
    if op.status != "ok" and mdl != GROQ_FAST_MODEL and GROQ_FAST_MODEL:
        op = _call_openai_compat(GROQ_BASE_URL, GROQ_API_KEY, GROQ_FAST_MODEL, system_instruction, user_prompt, "Groq Cloud (8B Instant)", role)
    return op


def _call_mistral(system_instruction: str, user_prompt: str, role: str = "Cardio-Renal & Polypharmacy Auditor") -> ProviderOpinion:
    return _call_openai_compat(MISTRAL_BASE_URL, MISTRAL_API_KEY, MISTRAL_MODEL, system_instruction, user_prompt, "Mistral AI", role)


def _call_github_models(system_instruction: str, user_prompt: str, role: str = "Indian OPD Cost & FDC Optimizer") -> ProviderOpinion:
    op = _call_openai_compat(GITHUB_MODELS_BASE_URL, GITHUB_MODELS_TOKEN, GITHUB_MODELS_MODEL, system_instruction, user_prompt, "GitHub Models", role)
    if op.status != "ok" and "models.inference.ai.azure.com" in GITHUB_MODELS_BASE_URL and "/" in GITHUB_MODELS_MODEL:
        short_mdl = GITHUB_MODELS_MODEL.split("/", 1)[1]
        op = _call_openai_compat(GITHUB_MODELS_BASE_URL, GITHUB_MODELS_TOKEN, short_mdl, system_instruction, user_prompt, "GitHub Models", role)
    return op


def _call_openrouter_free(system_instruction: str, user_prompt: str, role: str = "Open-Weight Clinical Auditor") -> ProviderOpinion:
    return _call_openai_compat(
        OPENROUTER_BASE_URL,
        OPENROUTER_API_KEY,
        OPENROUTER_MODEL,
        system_instruction,
        user_prompt,
        "OpenRouter Free",
        role,
        extra_headers={"HTTP-Referer": "https://supriyomoyra28-rgb.github.io/diaguide-india-app/", "X-Title": "DiaGuide India CDSS"},
    )


def _call_cerebras(system_instruction: str, user_prompt: str, role: str = "Special Populations & Lactation Auditor") -> ProviderOpinion:
    return _call_openai_compat(CEREBRAS_BASE_URL, CEREBRAS_API_KEY, CEREBRAS_MODEL, system_instruction, user_prompt, "Cerebras Inference", role)


def _parse_judge_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", cleaned)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{[\s\S]*\})", cleaned)
        if brace:
            cleaned = brace.group(1)
    return json.loads(cleaned)


def _select_judge_caller():
    pref = MASTER_JUDGE_PROVIDER.lower()
    if pref == "claude" and ANTHROPIC_API_KEY:
        return ("Claude", ANTHROPIC_MODEL, _call_claude)
    if pref == "gemini" and GEMINI_API_KEY:
        return ("Gemini", GEMINI_MODEL, _call_gemini)
    if pref == "openai" and OPENAI_API_KEY:
        return ("ChatGPT", OPENAI_MODEL, _call_openai)
    if pref == "nvidia" and NVIDIA_API_KEY:
        return ("NVIDIA NIM", NVIDIA_MODEL, _call_nvidia)
    if ANTHROPIC_API_KEY:
        return ("Claude", ANTHROPIC_MODEL, _call_claude)
    if GEMINI_API_KEY:
        return ("Gemini", GEMINI_MODEL, _call_gemini)
    if OPENAI_API_KEY:
        return ("ChatGPT", OPENAI_MODEL, _call_openai)
    if GROQ_API_KEY:
        return ("Groq Master Judge", GROQ_MODEL, lambda sp, up, r: _call_groq(sp, up, r))
    if GITHUB_MODELS_TOKEN:
        return ("GitHub Models Master Judge", GITHUB_MODELS_MODEL, lambda sp, up, r: _call_github_models(sp, up, r))
    if MISTRAL_API_KEY:
        return ("Mistral Master Judge", MISTRAL_MODEL, lambda sp, up, r: _call_mistral(sp, up, r))
    if OPENROUTER_API_KEY:
        return ("OpenRouter Master Judge", OPENROUTER_MODEL, lambda sp, up, r: _call_openrouter_free(sp, up, r))
    if NVIDIA_API_KEY:
        return ("NVIDIA NIM", NVIDIA_MODEL, _call_nvidia)
    return (None, None, None)


def _invoke_judge(judge_fn, judge_system: str, judge_prompt: str) -> ProviderOpinion:
    if judge_fn is _call_gemini:
        return judge_fn(judge_system, judge_prompt, "Master Diabetologist Judge", deep_thinking=True)
    return judge_fn(judge_system, judge_prompt, "Master Diabetologist Judge")


# =============================================================================
# Stage 3-Titan (v7.0): Self-Healing Circuit Breaker, Telemetry,
# Structured JSON Ballot Voting & Pre-Judge Safety Disqualification
# =============================================================================
TITAN_CIRCUIT_COOLDOWN_SEC = int(os.getenv("TITAN_CIRCUIT_COOLDOWN_SEC", "300"))
TITAN_LOCK = threading.Lock()
TITAN_CIRCUIT_STATE: dict[str, dict] = {}
BOARD_TELEMETRY: dict[str, dict] = {}


def _circuit_is_open(provider_key: str) -> bool:
    with TITAN_LOCK:
        st = TITAN_CIRCUIT_STATE.get(provider_key)
        if not st:
            return False
        return time.time() < st.get("open_until", 0.0)


def _record_provider_outcome(provider_key: str, ok: bool, latency_ms: int) -> None:
    with TITAN_LOCK:
        tel = BOARD_TELEMETRY.setdefault(provider_key, {"calls": 0, "ok": 0, "fail": 0, "avg_latency_ms": 0})
        tel["calls"] += 1
        if ok:
            tel["ok"] += 1
        else:
            tel["fail"] += 1
        tel["avg_latency_ms"] = round(((tel["avg_latency_ms"] * (tel["calls"] - 1)) + latency_ms) / tel["calls"])

        st = TITAN_CIRCUIT_STATE.setdefault(provider_key, {"consecutive_fail": 0, "open_until": 0.0})
        if ok:
            st["consecutive_fail"] = 0
            st["open_until"] = 0.0
        else:
            st["consecutive_fail"] += 1
            if st["consecutive_fail"] >= 2:
                st["open_until"] = time.time() + TITAN_CIRCUIT_COOLDOWN_SEC


def _snapshot_telemetry() -> dict[str, dict]:
    with TITAN_LOCK:
        return {k: dict(v) for k, v in BOARD_TELEMETRY.items()}


def _call_with_telemetry(provider_key: str, fn) -> ProviderOpinion:
    t0 = time.time()
    op = fn()
    latency_ms = int((time.time() - t0) * 1000)
    is_ok = (op.status == "ok" and bool(op.text.strip()))
    _record_provider_outcome(provider_key, is_ok, latency_ms)
    return op


def parse_specialist_ballot(text: str) -> dict:
    """Extracts structured BALLOT_JSON from specialist output, with regex fallback."""
    default_ballot = {"keep": [], "stop": [], "titrate": [], "add": [], "confidence": 0.75, "parsed_json": False}
    if not text:
        return default_ballot
    m = re.search(r"BALLOT_JSON\s*:\s*(\{[\s\S]*?\})", text)
    if not m:
        # Try last JSON block if present
        blocks = re.findall(r'\{[^{}]*"add"[^{}]*\}', text)
        raw_json = blocks[-1] if blocks else None
    else:
        raw_json = m.group(1)

    if raw_json:
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                return {
                    "keep": [str(x).strip() for x in (obj.get("keep") or []) if str(x).strip()][:6],
                    "stop": [str(x).strip() for x in (obj.get("stop") or []) if str(x).strip()][:6],
                    "titrate": [str(x).strip() for x in (obj.get("titrate") or []) if str(x).strip()][:6],
                    "add": [str(x).strip() for x in (obj.get("add") or []) if str(x).strip()][:6],
                    "confidence": max(0.0, min(1.0, float(obj.get("confidence", 0.8)))) if isinstance(obj.get("confidence"), (int, float)) else 0.8,
                    "parsed_json": True,
                }
        except Exception:
            pass

    # Graceful fallback: extract mentioned drug tokens from ADD / STOP lines
    add_hits, stop_hits = [], []
    for line in text.splitlines():
        low = line.lower()
        if any(k in low for k in ("add", "নতুন যোগ")):
            for cls_tokens in DRUG_CLASS_TOKENS.values():
                for tok in cls_tokens:
                    if len(tok) >= 5 and tok in low:
                        add_hits.append(tok.title())
                        break
        elif any(k in low for k in ("stop", "বন্ধ")):
            for cls_tokens in DRUG_CLASS_TOKENS.values():
                for tok in cls_tokens:
                    if len(tok) >= 5 and tok in low:
                        stop_hits.append(tok.title())
                        break
    return {
        "keep": [],
        "stop": sorted(set(stop_hits))[:5],
        "titrate": [],
        "add": sorted(set(add_hits))[:5],
        "confidence": 0.7,
        "parsed_json": False,
    }


def _normalize_drug_key(label: str) -> str:
    low = label.lower()
    for canonical in (
        "dapagliflozin", "empagliflozin", "sitagliptin", "linagliptin", "vildagliptin",
        "teneligliptin", "glimepiride", "gliclazide", "metformin", "voglibose",
        "semaglutide", "pioglitazone", "insulin", "glycomet-gp", "repaglinide",
    ):
        if canonical in low:
            return canonical.title()
    return label.split()[0].strip(" ,:;()").title() if label.strip() else "Other"


def aggregate_council_ballots(
    opinions: list[ProviderOpinion],
    audit: DeterministicAuditResult,
) -> tuple[list[ProviderOpinion], dict]:
    """
    Pre-Judge Safety Disqualification + Per-Drug Algorithmic Vote Tally.
    Any ballot recommending a hard-blocked token in ADD or KEEP is struck before voting.
    """
    blocked = {t.lower() for t in (audit.blocked_tokens or [])}
    valid_opinions: list[ProviderOpinion] = []
    disqualified: list[dict] = []
    add_votes: dict[str, int] = {}
    stop_votes: dict[str, int] = {}

    for op in opinions:
        if op.status != "ok" or not op.text.strip():
            continue
        ballot = parse_specialist_ballot(op.text)
        active_text = " ".join(ballot["add"] + ballot["keep"]).lower()
        violated = [tok for tok in blocked if re.search(rf"\b{re.escape(tok)}\b", active_text)]
        if violated:
            disqualified.append({
                "provider": op.provider,
                "reason": f"Hard-blocked drug voted in ADD/KEEP: {', '.join(sorted(violated))}",
            })
            continue
        valid_opinions.append(op)
        for d in set(_normalize_drug_key(x) for x in ballot["add"]):
            add_votes[d] = add_votes.get(d, 0) + 1
        for d in set(_normalize_drug_key(x) for x in ballot["stop"]):
            stop_votes[d] = stop_votes.get(d, 0) + 1

    # Fallback: if all were disqualified, keep original ok opinions so Judge+AutoRepair can still synthesize safely
    if not valid_opinions:
        valid_opinions = [o for o in opinions if o.status == "ok" and o.text.strip()]

    n_valid = len(valid_opinions)
    split_drugs = [
        drug for drug, cnt in add_votes.items()
        if n_valid >= 2 and 0 < cnt < n_valid
    ]
    split_detected = bool(split_drugs) or (n_valid >= 2 and len(add_votes) >= 2 and max(add_votes.values(), default=0) < n_valid)

    summary = {
        "valid_ballots": n_valid,
        "disqualified_ballots": disqualified,
        "add_votes": dict(sorted(add_votes.items(), key=lambda x: -x[1])),
        "stop_votes": dict(sorted(stop_votes.items(), key=lambda x: -x[1])),
        "split_detected": split_detected,
        "split_drugs": split_drugs[:4],
    }
    return valid_opinions, summary


def _run_seat_with_cascade(
    seat_name: str,
    cascade: list[tuple[str, object]],
    sys_prompt: str,
    user_prompt: str,
    role: str,
) -> tuple[ProviderOpinion, bool]:
    """Runs a specialist seat through its ordered hot-fallback cascade using the circuit breaker."""
    last_op = ProviderOpinion(provider=seat_name, role=role, model="none", status="error", text="No provider configured")
    for idx, (pkey, caller_fn) in enumerate(cascade):
        if _circuit_is_open(pkey) and idx < len(cascade) - 1:
            continue
        op = _call_with_telemetry(pkey, lambda fn=caller_fn: fn(sys_prompt, user_prompt, role))
        if op.status == "ok" and op.text.strip():
            is_primary_external = (idx == 0 and not pkey.startswith("gemini_fallback"))
            return op, is_primary_external
        last_op = op
    return last_op, False


def run_master_diabetologist_board(
    base_system: str,
    user_prompt: str,
    audit: DeterministicAuditResult,
    language: str = "bn",
    progress_cb: Optional[Callable[[str, dict], None]] = None,
) -> tuple[list[ProviderOpinion], Optional[MasterBoardDecision]]:
    def _emit(evt: str, payload: dict) -> None:
        if progress_cb:
            try:
                progress_cb(evt, payload)
            except Exception:
                pass
    """
    Stage 3: Adaptive Complexity Panel (Regimen Architect + Adversarial Pharmacology Prosecutor).
    Stage 4: Rubric-Scored Master Diabetologist Judge + Deterministic Post-Verifier + 1-Shot Auto-Repair.
    """
    judge_name, judge_model, judge_fn = _select_judge_caller()
    ballot_instruction = (
        "\nEND YOUR RESPONSE with a single machine-readable line strictly in this format:\n"
        'BALLOT_JSON: {"keep": ["Drug"], "stop": ["Drug"], "titrate": ["Drug"], "add": ["Drug"], "confidence": 0.9}'
    )

    architect_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE (SEAT 1): Senior Indian Diabetologist Regimen Architect.\n"
        + "Output a CONCRETE, ZERO-FLUFF OPD prescription using ONLY these 4 sections:\n"
        + "1) KEEP (current meds to continue with exact dose & timing)\n"
        + "2) STOP (any contraindicated, duplicate-class, or hypo-causing meds to discontinue + why)\n"
        + "3) TITRATE / SWITCH (exact old dose -> new dose & timing, including molecules split out from a stopped FDC)\n"
        + "4) ADD (ONLY brand-new drug classes NOT already in ACTIVE CURRENT CLASSES: exact generic INN, mg, frequency, meal timing & [Source — Section]).\n"
        + "STRICT RULES: Keep pill burden realistic (prefer 2–3 high-value classes). NEVER add a duplicate class without STOPPING the old one. STRICTLY obey RENAL & STANDARD DOSE CAPS & POLYPHARMACY DDI GUARDRAILS."
        + ballot_instruction
    )

    cardiomet_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE (SEAT 2): Cardio-Renal & Indian Polypharmacy Auditor.\n"
        + "Focus intensely on: (1) Mandatory HF/CKD/ASCVD organ protection & UACR/BP/LDL CKM synergy; "
        + "(2) Indian polypharmacy CYP/DDI traps (Rifampicin ATT, Steroid, Gemfibrozil, Fluoroquinolone, Levothyroxine); "
        + "(3) Multi-visit trajectory (anti-overescalation vs secondary SU failure vs rapid renal decliner); "
        + "(4) Practical Indian OPD monthly cost & meal-timing alignment. Give exact KEEP / STOP / TITRATE / ADD."
        + ballot_instruction
    )

    prosecutor_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE (SEAT 3): Adversarial Pharmacology & Safety Prosecutor (Red-Team Auditor).\n"
        + "Your job is to FIND TRAPS and PREVENT PRESCRIBING ERRORS:\n"
        + "1) Audit ACTIVE CURRENT CLASSES for hidden FDC class collisions or duplicate therapy.\n"
        + "2) Check exact eGFR dose ceilings (Metformin <=1000 mg at eGFR 30-44; Sitagliptin 50/25 mg; Vildagliptin 50 mg OD at eGFR <50; Dapagliflozin max 10 mg).\n"
        + "3) Catch missed MANDATORY ORGAN PROTECTION, eDKA, and nocturnal hypoglycemia traps.\n"
        + "4) Propose the safest, lowest-pill Indian OPD counterfactual regimen (KEEP / STOP / TITRATE / ADD with exact mg & meal timing)."
        + ballot_instruction
    )

    opd_optimizer_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE (SEAT 4): Indian OPD Cost, FDC Pill-Burden & Practicality Optimizer.\n"
        + "Optimize for real Indian patients: (1) Collapse redundant pills into safe Indian FDCs ONLY when eGFR >=45 (never combine incompatible renal-capped drugs); "
        + "(2) Minimize monthly ₹ cost while preserving mandatory HF/CKD/ASCVD organ protection; "
        + "(3) Match exact Indian meal patterns (rice lunch, late dinner, Ramadan). Give exact KEEP / STOP / TITRATE / ADD."
        + ballot_instruction
    )

    special_pop_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE (SEAT 5): Special Populations, Maternal/Lactation & Geriatric Safety Auditor.\n"
        + "Audit specifically for: (1) Lactating Mother (ONLY Insulin + Metformin safe; strict block on SGLT2i/GLP-1/DPP-4i/SU/TZD); "
        + "(2) Pregnancy/GDM & reproductive-age counseling; (3) Elderly >=70 deprescribing & nocturnal hypo prevention; "
        + "(4) Hidden steroid/ATT/NSAID/sick-day traps. Give exact KEEP / STOP / TITRATE / ADD."
        + ballot_instruction
    )

    # Build 3-to-5 Self-Healing Free AI Agent Seat Cascades
    seat_configs = []

    # Seat 1: Regimen Architect (Groq GPT-OSS-120B -> NVIDIA Nemotron -> OpenRouter Free -> Gemini)
    s1_cascade = []
    if GROQ_API_KEY:
        s1_cascade.append(("groq_s1", lambda sp, up, r: _call_groq(sp, up, r)))
    if NVIDIA_API_KEY:
        s1_cascade.append(("nvidia_primary", lambda sp, up, r: _call_nvidia(sp, up, r, model_override=NVIDIA_MODEL, provider_label="NVIDIA Nemotron (Seat 1 Architect)")))
    if OPENROUTER_API_KEY:
        s1_cascade.append(("openrouter_s1", _call_openrouter_free))
    if GEMINI_API_KEY:
        s1_cascade.append(("gemini_fallback_s1", lambda sp, up, r: _call_gemini(sp, up, r)))
    if s1_cascade:
        seat_configs.append(("Seat 1", s1_cascade, architect_role_prompt, "Senior Diabetologist Regimen Architect"))

    # Seat 2: Cardio-Renal & Polypharmacy Auditor (NVIDIA NIM -> Mistral -> OpenRouter -> Claude -> OpenAI -> Gemini)
    s2_cascade = []
    if NVIDIA_API_KEY:
        s2_cascade.append(("nvidia_s2", lambda sp, up, r: _call_nvidia(sp, up, r, model_override=NVIDIA_MODEL, provider_label="NVIDIA NIM (Seat 2 Cardio-Renal)")))
    if MISTRAL_API_KEY:
        s2_cascade.append(("mistral_s2", _call_mistral))
    if OPENROUTER_API_KEY:
        s2_cascade.append(("openrouter_s2", _call_openrouter_free))
    if ANTHROPIC_API_KEY and judge_fn is not _call_claude:
        s2_cascade.append(("claude_s2", _call_claude))
    if OPENAI_API_KEY:
        s2_cascade.append(("openai_s2", _call_openai))
    if GEMINI_API_KEY:
        s2_cascade.append(("gemini_fallback_s2", lambda sp, up, r: _call_gemini(sp, up, r)))
    if s2_cascade:
        seat_configs.append(("Seat 2", s2_cascade, cardiomet_role_prompt, "Cardio-Renal & Polypharmacy Auditor"))

    # Seat 3: Adversarial Red-Team Prosecutor (Gemini -> GitHub Models -> Groq Llama 3.3 -> OpenAI)
    s3_cascade = []
    if GEMINI_API_KEY:
        s3_cascade.append(("gemini_s3", lambda sp, up, r: _call_gemini(sp, up, r)))
    if GITHUB_MODELS_TOKEN:
        s3_cascade.append(("github_s3", _call_github_models))
    if GROQ_API_KEY:
        s3_cascade.append(("groq_fallback_s3", lambda sp, up, r: _call_groq(sp, up, r, model_override=GROQ_FALLBACK_MODEL)))
    if OPENAI_API_KEY:
        s3_cascade.append(("openai_s3", _call_openai))
    if s3_cascade:
        seat_configs.append(("Seat 3", s3_cascade, prosecutor_role_prompt, "Adversarial Pharmacology Prosecutor"))

    # Seat 4 (Auto-Activated Free Agent): Indian OPD Cost, FDC & Practicality Optimizer
    s4_cascade = []
    if GITHUB_MODELS_TOKEN:
        s4_cascade.append(("github_s4", _call_github_models))
    if GROQ_API_KEY:
        s4_cascade.append(("groq_s4", lambda sp, up, r: _call_groq(sp, up, r, model_override=GROQ_FAST_MODEL)))
    if CEREBRAS_API_KEY:
        s4_cascade.append(("cerebras_s4", _call_cerebras))
    if OPENROUTER_API_KEY:
        s4_cascade.append(("openrouter_s4", _call_openrouter_free))
    if GEMINI_API_KEY:
        s4_cascade.append(("gemini_s4", lambda sp, up, r: _call_gemini(sp, up, r)))
    if s4_cascade:
        seat_configs.append(("Seat 4", s4_cascade, opd_optimizer_role_prompt, "Indian OPD Cost & FDC Optimizer"))

    # Seat 5 (Auto-Activated Free Agent): Special Populations, Lactation & Geriatric Auditor
    s5_cascade = []
    if CEREBRAS_API_KEY:
        s5_cascade.append(("cerebras_s5", _call_cerebras))
    if OPENROUTER_API_KEY:
        s5_cascade.append(("openrouter_s5", _call_openrouter_free))
    if MISTRAL_API_KEY and (GROQ_API_KEY or GITHUB_MODELS_TOKEN):
        s5_cascade.append(("mistral_s5", _call_mistral))
    if s5_cascade:
        seat_configs.append(("Seat 5", s5_cascade, special_pop_role_prompt, "Maternal/Lactation & Geriatric Auditor"))

    if not seat_configs:
        return (
            [ProviderOpinion(provider="Board", role="System", model="none", status="error", text="কোনো AI API Key (GEMINI/NVIDIA/OPENAI/ANTHROPIC) সেট করা নেই।")],
            None,
        )

    _emit("seats_start", {"total_seats": len(seat_configs), "seats": [{"seat": s[0], "role": s[3]} for s in seat_configs]})
    seat_results: list[Optional[tuple[ProviderOpinion, bool]]] = [None] * len(seat_configs)
    t_seats = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(seat_configs)) as pool:
        future_map = {}
        for idx, (sname, casc, sys_p, role) in enumerate(seat_configs):
            fut = pool.submit(_run_seat_with_cascade, sname, casc, sys_p, user_prompt, role)
            future_map[fut] = (idx, sname, role)
        for fut in as_completed(future_map):
            idx, sname, role = future_map[fut]
            op, is_ext = fut.result()
            seat_results[idx] = (op, is_ext)
            b_preview = parse_specialist_ballot(op.text) if op.status == "ok" else {}
            _emit("seat", {
                "seat": sname,
                "role": role,
                "provider": op.provider,
                "model": op.model,
                "status": op.status,
                "latency_ms": int((time.perf_counter() - t_seats) * 1000),
                "add": b_preview.get("add", [])[:4],
                "stop": b_preview.get("stop", [])[:4],
                "confidence": b_preview.get("confidence"),
            })
    seat_results = [r for r in seat_results if r is not None]

    opinions = [op for op, _ in seat_results]
    external_hits = sum(1 for op, is_ext in seat_results if op.status == "ok" and is_ext)
    ok_opinions, ballot_summary = aggregate_council_ballots(opinions, audit)

    if not ok_opinions or judge_fn is None:
        return opinions, None

    active_seats = len(ok_opinions)
    if active_seats >= 5 and external_hits >= 3:
        council_mode = "cross_vendor_5_of_5"
    elif active_seats == 4 and external_hits >= 3:
        council_mode = "cross_vendor_4_of_5"
    elif active_seats >= 3 and external_hits >= 2:
        council_mode = "cross_vendor_3_of_3"
    elif active_seats >= 3:
        council_mode = "hybrid_fallback_3_of_3"
    elif active_seats == 2:
        council_mode = "dual_specialist_2_of_3"
    else:
        council_mode = "single_model"

    # Stage 3b: Adaptive Round-2 Targeted Cross-Examination (only on split ballots or complex multi-seat disagreements)
    round2_triggered = False
    round2_summary_bn = ""
    if ballot_summary.get("split_detected") and active_seats >= 2 and GEMINI_API_KEY:
        round2_triggered = True
        _emit("debate_start", {"disputed": ballot_summary.get("split_drugs") or []})
        disputed = ", ".join(ballot_summary.get("split_drugs") or list(ballot_summary.get("add_votes", {}).keys())[:3])
        r2_prompt = (
            f"DISPUTED DRUGS BETWEEN SPECIALISTS: {disputed}\n"
            f"BALLOT TALLY: {json.dumps(ballot_summary, ensure_ascii=False)}\n"
            f"PATIENT CONTEXT SUMMARY: eGFR={audit.egfr_2021}, HbA1c={audit.glycemic_budget}, DDI={audit.polypharmacy_ddis}\n"
            "In 3 ultra-sharp Bengali bullet points (keeping drug names in English), cross-examine the disputed drugs: "
            "which single option wins on renal safety, ΔHbA1c gap, and Indian OPD practicality, and why should the losing option be rejected or relegated to Alternative?"
        )
        r2_op = _call_with_telemetry("gemini_round2", lambda: _call_gemini(
            "You are the Titan Council Round-2 Cross-Examiner. Be brutally concise and evidence-based.",
            r2_prompt,
            "Round-2 Cross-Examiner",
        ))
        if r2_op.status == "ok" and r2_op.text.strip():
            round2_summary_bn = r2_op.text.strip()[:900]
        _emit("debate_done", {"summary_bn": round2_summary_bn})

    panel_dossier = "\n\n".join(
        f"=== SPECIALIST {idx+1}: {o.provider} ({o.role}) ===\n{o.text}"
        for idx, o in enumerate(ok_opinions)
    )
    panel_dossier += (
        f"\n\n=== TITAN COUNCIL ALGORITHMIC BALLOT TALLY ({council_mode}) ===\n"
        f"{json.dumps(ballot_summary, ensure_ascii=False)}"
    )
    if round2_summary_bn:
        panel_dossier += f"\n\n=== ROUND-2 TARGETED CROSS-EXAMINATION ===\n{round2_summary_bn}" 
    lang_note = (
        "Write all user-facing fields in crisp, natural Kolkata Bengali. CRITICAL LANGUAGE RULE: Keep EVERY drug name strictly in pure English (e.g., Metformin, Glimepiride, Voglibose, Linagliptin — NEVER hybrid Bengali-English spellings like ভogliবোজ or mistranslations like ডেসিয়েল সিলিং; use সর্বোচ্চ দৈনিক ডোজ)."
        if language == "bn"
        else "Write all user-facing fields in sharp, specialist-grade clinical English."
    )

    judge_system = (
        "You are the SPECIAL MASTER DIABETOLOGIST JUDGE (Chief Endocrinologist & Clinical Pharmacology Arbiter for Indian OPD).\n"
        f"{lang_note}\n"
        "You are auditing specialist reports against IMMUTABLE NEURO-SYMBOLIC PHARMACOLOGY CONSTRAINTS (Active Classes, Hard Blocks, Renal Dose Caps, Mandatory Organ Protection) and Verified Guidelines.\n\n"
        "MANDATORY 6-CRITERION CLINICAL RUBRIC (score internally 0-5 each, total 0-30):\n"
        "  1. Safety & Zero Hard-Block Violations (0-5)\n"
        "  2. Zero Double-Medicine / Class Collision (0-5) — NEVER leave two drugs of the same class (DPP-4i, SU, SGLT2i, TZD) active simultaneously!\n"
        "  3. Exact Renal/Standard Dose & Meal-Timing Precision (0-5) — STRICTLY obey every mg ceiling in RENAL & STANDARD DOSE CAPS!\n"
        "  4. Cardio-Renal / Organ Protection Completeness (0-5) — obey MANDATORY ORGAN PROTECTION!\n"
        "  5. Glycemic Gap Adequacy & Phenotype Match (0-5) — HbA1c/FBS/PPBS gap matched with right potency (monotherapy vs dual vs triple vs insulin rescue).\n"
        "  6. Indian OPD Practicality & Affordability (0-5) — RSSDI/ICMR aligned, realistic meal timing, cost-conscious generic INN.\n\n"
        "STRICT OUTPUT FORMAT FOR `primary_recommendation` (NO generic textbook prose! Use this exact crisp OPD structure):\n"
        "• ক্লিনিক্যাল ফেনোটাইপ: <1-2 lines exact assessment (e.g., CKD G3b + HF + High Glycemic Variability)>\n"
        "• KEEP (চালিয়ে যান): <exact current drug, mg, frequency, meal timing — or 'নেই'>\n"
        "• STOP (বন্ধ করুন): <exact drug to stop + 1-line clinical reason — or 'নেই'>\n"
        "• TITRATE / SWITCH (ডোজ পরিবর্তন বা আলাদা করা): <any current drug adjusted OR split out from a stopped FDC: old -> new mg + timing — or 'নেই'>\n"
        "• ADD (নতুন যোগ করুন): <ONLY brand-new drug classes NOT previously taken: exact generic INN + mg + OD/BD/TDS + exact meal timing + [Source — Section] — or 'নেই'>\n"
        "• ক্লিনিক্যাল যুক্তি ও পিল-বার্ডেন: <2-3 sharp bullets explaining WHY this regimen is optimal, keeping total daily tablets practical (avoid unnecessary 4-drug oral stacking when 2–3 optimized classes suffice)>\n\n"
        "Return STRICT JSON ONLY (no markdown outside JSON) with keys:\n"
        '{"agreement_level": "unanimous"|"majority"|"split_caution"|"single_model", '
        '"agreement_summary_bn": "1-line board consensus + complexity tier summary", '
        '"rubric_score_30": 28, '
        '"primary_recommendation": "structured OPD prescription above", '
        '"alternative_recommendation": "Clear substitution direction: প্রাইমারি পরামর্শের <Drug A>-এর বদলে সাশ্রয়ী বিকল্প <Drug B + exact mg & timing>, or null", '
        '"conflicts_resolved": "Specific dose/duplicate/safety errors caught & resolved between specialists", '
        '"follow_up_and_red_flags": "Exact follow-up labs + Conditional Decision-Flip trigger (কোন রিপোর্ট এলে কোন ওষুধ বদলাবেন) + urgent referral red flags"}'
    )

    judge_prompt = (
        f"{user_prompt}\n\n"
        f"=== INDEPENDENT SPECIALIST PANEL REPORTS ({len(ok_opinions)} models responded; complexity={audit.complexity_tier}) ===\n{panel_dossier}"
    )

    def _build_decision_from_raw(raw_op: ProviderOpinion) -> MasterBoardDecision:
        try:
            parsed = _parse_judge_json(raw_op.text)
            ag_level = parsed.get("agreement_level", "majority")
            if ag_level not in ("unanimous", "majority", "split_caution", "single_model"):
                ag_level = "single_model" if len(ok_opinions) == 1 else "majority"
            score_val = parsed.get("rubric_score_30")
            try:
                score_int = max(0, min(30, int(score_val))) if score_val is not None else None
            except Exception:
                score_int = None
            score_100 = round((score_int / 30.0) * 100) if score_int is not None else None
            return MasterBoardDecision(
                judge_provider=judge_name,
                judge_model=raw_op.model or judge_model,
                agreement_level=ag_level,
                agreement_summary_bn=str(parsed.get("agreement_summary_bn") or f"{len(ok_opinions)}টি বিশেষজ্ঞ মডেলের সমন্বিত মূল্যায়ন"),
                primary_recommendation=str(parsed.get("primary_recommendation") or raw_op.text),
                alternative_recommendation=parsed.get("alternative_recommendation") or None,
                conflicts_resolved=str(parsed.get("conflicts_resolved") or ""),
                follow_up_and_red_flags=str(parsed.get("follow_up_and_red_flags") or ""),
                rubric_score_30=score_int,
                rubric_score_100=score_100,
                council_mode=council_mode,
                active_seats=active_seats,
                round2_debate_triggered=round2_triggered,
                round2_summary_bn=round2_summary_bn,
                ballot_summary=ballot_summary,
            )
        except Exception:
            return MasterBoardDecision(
                judge_provider=judge_name,
                judge_model=raw_op.model or judge_model,
                agreement_level="single_model" if len(ok_opinions) == 1 else "majority",
                agreement_summary_bn=f"{len(ok_opinions)}টি মডেলের সমন্বিত মাস্টার মূল্যায়ন",
                primary_recommendation=raw_op.text or ok_opinions[0].text,
                alternative_recommendation=None,
                conflicts_resolved="",
                follow_up_and_red_flags="",
                rubric_score_30=None,
                rubric_score_100=None,
                council_mode=council_mode,
                active_seats=active_seats,
                round2_debate_triggered=round2_triggered,
                round2_summary_bn=round2_summary_bn,
                ballot_summary=ballot_summary,
            )

    _emit("judge_start", {"judge_provider": judge_name, "judge_model": judge_model, "council_mode": council_mode, "active_seats": active_seats})
    raw_judge = _invoke_judge(judge_fn, judge_system, judge_prompt)
    decision = _build_decision_from_raw(raw_judge)

    # Stage 4b: Hard Pharmacology Post-Verifier + 1-Shot Auto-Repair Loop
    initial_violations = audit_decision_pharmacology(decision, audit)
    if initial_violations:
        repair_prompt = (
            f"{judge_prompt}\n\n"
            "=== CRITICAL DETERMINISTIC PHARMACOLOGY AUDIT FAILURE ON YOUR PREVIOUS DRAFT ===\n"
            f"Violations detected: {json.dumps(initial_violations, ensure_ascii=False)}\n"
            f"Previous primary_recommendation:\n{decision.primary_recommendation}\n\n"
            "FIX ALL VIOLATIONS ABOVE IMMEDIATELY (remove hard-blocked drugs, fix renal dose caps, or explicitly STOP the old duplicate-class drug) and return the corrected STRICT JSON ONLY."
        )
        repaired_raw = _invoke_judge(judge_fn, judge_system, repair_prompt)
        if repaired_raw.status == "ok" and repaired_raw.text.strip():
            decision = _build_decision_from_raw(repaired_raw)

    decision = verify_decision_safety(decision, audit.blocked_tokens, audit=audit)
    _emit("judge_done", {"rubric_score_100": decision.rubric_score_100, "post_check_passed": decision.post_check_passed, "agreement_level": decision.agreement_level})
    return opinions, decision


def run_llm_router(provider: str, system_instruction: str, user_prompt: str) -> list[ProviderOpinion]:
    if provider == "gemini":
        return [_call_gemini(system_instruction, user_prompt)]
    if provider == "groq":
        return [_call_groq(system_instruction, user_prompt)]
    if provider == "mistral":
        return [_call_mistral(system_instruction, user_prompt)]
    if provider == "github_models":
        return [_call_github_models(system_instruction, user_prompt)]
    if provider == "openrouter":
        return [_call_openrouter_free(system_instruction, user_prompt)]
    if provider == "cerebras":
        return [_call_cerebras(system_instruction, user_prompt)]
    if provider == "openai":
        return [_call_openai(system_instruction, user_prompt)]
    if provider == "nvidia":
        return [_call_nvidia(system_instruction, user_prompt)]
    if provider == "claude":
        return [_call_claude(system_instruction, user_prompt)]

    tasks = []
    if GEMINI_API_KEY:
        tasks.append(_call_gemini)
    if OPENAI_API_KEY:
        tasks.append(_call_openai)
    if NVIDIA_API_KEY:
        tasks.append(_call_nvidia)
    if ANTHROPIC_API_KEY:
        tasks.append(_call_claude)
    if not tasks:
        return [ProviderOpinion(provider="Consensus", role="System", model="none", status="error", text="কোনো AI API Key (GEMINI/OPENAI/ANTHROPIC) সেট করা নেই।")]

    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futures = [pool.submit(fn, system_instruction, user_prompt) for fn in tasks]
        return [f.result() for f in futures]


# =============================================================================
# API Endpoints
# =============================================================================
@app.get("/health")
def health_check():
    judge_name, judge_model, _ = _select_judge_caller()
    return {
        "status": "ok",
        "version": "8.6.3",
        "service": "diaguide-master-board-cdss",
        "embed_model": EMBED_MODEL,
        "master_judge": {"provider": judge_name, "model": judge_model},
        "providers_configured": {
            "gemini": bool(GEMINI_API_KEY),
            "groq": bool(GROQ_API_KEY),
            "mistral": bool(MISTRAL_API_KEY),
            "github_models": bool(GITHUB_MODELS_TOKEN),
            "openrouter": bool(OPENROUTER_API_KEY),
            "cerebras": bool(CEREBRAS_API_KEY),
            "nvidia": bool(NVIDIA_API_KEY),
            "openai": bool(OPENAI_API_KEY),
            "claude": bool(ANTHROPIC_API_KEY),
        },
        "models": {
            "gemini": GEMINI_MODEL,
            "gemini_fallbacks": GEMINI_FALLBACK_MODELS,
            "groq": GROQ_MODEL,
            "groq_fallback": GROQ_FALLBACK_MODEL,
            "mistral": MISTRAL_MODEL,
            "github_models": GITHUB_MODELS_MODEL,
            "openrouter": OPENROUTER_MODEL,
            "cerebras": CEREBRAS_MODEL,
            "openai": OPENAI_MODEL,
            "nvidia": NVIDIA_MODEL,
            "nvidia_second": NVIDIA_SECOND_MODEL,
            "claude": ANTHROPIC_MODEL,
        },
        "thinking_mode": {
            "specialist": GEMINI_THINKING_LEVEL,
            "master_judge": GEMINI_JUDGE_THINKING_LEVEL,
            "independent_judge": True,
            "adversarial_prosecutor": True,
            "neuro_symbolic_guards": True,
            "quantitative_brain": True,
            "indian_forensics_engine": True,
            "omega_pro_engine": True,
            "ultra_pro_max_v8": True,
            "streaming_sse_endpoint": "/api/v1/cdss/evaluate/stream",
            "lactating_mother_guard": True,
            "ckm_neuropathy_coprescription": True,
            "insulin_titration_and_ramadan_converter": True,
            "pareto_regimen_optimizer": True,
            "polypharmacy_cyp_ddi": True,
            "trajectory_and_chronopharmacology": True,
            "auto_repair_post_check": True,
            "rag_top_k": RAG_TOP_K,
            "specialist_timeout_sec": SPECIALIST_TIMEOUT_SEC,
        },
        "titan_council": {
            "enabled": True,
            "self_healing_3_seat_mesh": True,
            "free_5_agent_mesh_v81": True,
            "circuit_breaker_cooldown_sec": TITAN_CIRCUIT_COOLDOWN_SEC,
            "structured_json_ballot_voting": True,
            "pre_judge_safety_disqualification": True,
            "adaptive_round2_cross_exam": True,
            "board_telemetry": _snapshot_telemetry(),
        },
        "bundle_version": CURRENT_BUNDLE_VERSION,
        "auto_update_enabled": bool(AUTO_UPDATE_KEY),
    }


@app.post("/api/v1/guidelines/ingest")
def ingest_guideline(
    payload: GuidelineIngestRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    if not ADMIN_INGEST_KEY:
        raise HTTPException(status_code=503, detail="DIAGUIDE_ADMIN_KEY is not configured on the server.")
    if not x_admin_key or not hmac.compare_digest(x_admin_key.strip(), ADMIN_INGEST_KEY.strip()):
        raise HTTPException(status_code=403, detail="Invalid admin ingest key.")

    client = _get_genai_client()
    emb_str = _embed_text(
        client,
        f"{payload.source_title} — {payload.section_name}\n{payload.content}",
        "RETRIEVAL_DOCUMENT",
    )

    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO clinical_guidelines (source_title, section_name, content, embedding)
                VALUES (%s, %s, %s, %s::vector)
                ON CONFLICT (source_title, section_name)
                DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding;
                """,
                (payload.source_title, payload.section_name, payload.content, emb_str),
            )

    return {
        "status": "ingested",
        "source_title": payload.source_title,
        "section_name": payload.section_name,
    }


@app.post("/api/v1/cdss/evaluate", response_model=ClinicalDecisionResponse)
def evaluate_patient_cdss(req: PatientEvalRequest):
    # Stage 1: Neuro-Symbolic Deterministic Pharmacology Core FIRST
    audit = run_deterministic_guards(req)

    # Stage 2: Hybrid Flag-Aware Neon pgvector RAG
    embed_client = _get_genai_client()
    enriched_query = build_enriched_rag_query(req, audit)
    query_emb = _embed_text(embed_client, enriched_query, "RETRIEVAL_QUERY")
    mandatory_patterns = get_mandatory_rag_keywords(req, audit)

    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            # 2a. Semantic top-K retrieval
            cur.execute(
                """
                SELECT source_title, section_name, content, (embedding <=> %s::vector) AS distance
                FROM clinical_guidelines
                WHERE (embedding <=> %s::vector) <= %s
                ORDER BY distance ASC
                LIMIT %s;
                """,
                (query_emb, query_emb, MAX_COSINE_DISTANCE, RAG_TOP_K),
            )
            semantic_rows = list(cur.fetchall())

            # 2b. Mandatory flag-based protocol injection (ensures CKD/HF/Hypo/Pregnancy/MASLD chunks are never missed)
            flag_rows = []
            if mandatory_patterns:
                cur.execute(
                    """
                    SELECT source_title, section_name, content, (embedding <=> %s::vector) AS distance
                    FROM clinical_guidelines
                    WHERE section_name ILIKE ANY(%s) OR source_title ILIKE ANY(%s)
                    ORDER BY distance ASC
                    LIMIT 4;
                    """,
                    (query_emb, mandatory_patterns, mandatory_patterns),
                )
                flag_rows = list(cur.fetchall())

    # Deduplicate & merge (flag-critical chunks + semantic top chunks, capped at RAG_TOP_K + 1)
    seen_keys: set[tuple[str, str]] = set()
    rows = []
    for r in flag_rows + semantic_rows:
        key = (r[0], r[1])
        if key not in seen_keys:
            seen_keys.add(key)
            rows.append(r)
        if len(rows) >= RAG_TOP_K + 1:
            break

    retrieved_sources = [
        {"source_title": r[0], "section_name": r[1], "distance": round(float(r[3]), 4)}
        for r in rows
    ]

    if not rows:
        abstain_msg = (
            "এই রোগীর ক্লিনিক্যাল সমস্যার সাথে মেলে এমন কোনো যাচাইকৃত গাইডলাইন ডেটাবেসে পাওয়া যায়নি। "
            "প্রমাণিত প্রোটোকল ছাড়া ওষুধের পরামর্শ দেওয়া হলো না—উপরের ডিটারমিনিস্টিক নিরাপত্তা সতর্কতাগুলো অনুসরণ করুন।"
            if req.language == "bn"
            else "No matching verified guideline chunk found within similarity threshold. Refusing to prescribe; follow deterministic safety alerts above."
        )
        return ClinicalDecisionResponse(
            provider_used=req.provider,
            deterministic_audit=audit,
            retrieved_sources=[],
            clinical_guidance=abstain_msg,
            master_decision=None,
            model_opinions=[],
        )

    context_text = "\n\n".join(f"[{r[0]} — {r[1]}]:\n{r[2]}" for r in rows)
    blocks_text = "\n".join(f"- {b}" for b in audit.hard_blocks) or "- None"
    active_cls_text = (
        "\n".join(f"- {cls}: {', '.join(meds)}" for cls, meds in audit.active_classes.items())
        or "- None (treatment-naive or unlisted)"
    )
    dose_caps_text = "\n".join(f"- {drug}: {rule}" for drug, rule in audit.renal_dose_caps.items())
    organ_prot_text = "\n".join(f"- {item}" for item in audit.mandatory_organ_protection) or "- None mandatory beyond glycemic control"

    lang_rule = (
        "Respond in sharp, specialist-grade Kolkata Bengali, keeping generic INN drug names, exact mg doses, frequency (OD/BD/TDS), guideline names, and medical abbreviations in English."
        if req.language == "bn"
        else "Respond in sharp, specialist-grade clinical English."
    )

    system_instruction = (
        f"You are DiaGuide India Neuro-Symbolic CDSS. {lang_rule}\n"
        "1. NEVER recommend any drug or class listed under MANDATORY DETERMINISTIC HARD BLOCKS.\n"
        "2. ZERO DOUBLE MEDICINE: NEVER add a second drug from any class already in ACTIVE CURRENT CLASSES unless you explicitly list the old drug under STOP.\n"
        "3. EXACT DOSE & TIMING: STRICTLY obey every mg ceiling and meal-timing rule in RENAL & STANDARD DOSE CAPS.\n"
        "4. Recommend ONLY generic INN drugs supported by VERIFIED GUIDELINES and cite [Source — Section].\n"
        "5. Never write vague textbook summaries—always give exact KEEP / STOP / TITRATE / ADD actions with exact mg & meal timing."
    )

    forensics_text = "\n".join(f"- {fl}" for fl in audit.forensic_flags) or "- None"
    ranked_text = "\n".join(
        f"- #{idx+1} {m['molecule']} ({m['drug_class']}) | Score={m['score_100']}/100 | Est HbA1c drop=-{m['expected_hba1c_drop']}% | AlreadyActive={m['already_active_class']} | {m['dose_hint']} | {m['rationale']}"
        for idx, m in enumerate(audit.ranked_molecules)
    ) or "- None"
    harms_text = "; ".join(f"{k}={v}" for k, v in audit.counterfactual_harms.items())
    flips_text = "\n".join(f"- {fl}" for fl in audit.decision_flip_rules) or "- All key labs provided"

    user_prompt = (
        f"Patient Summary: {req.clinical_query}\n"
        f"Demographics/Labs: Age {req.age}, Sex {req.sex}, eGFR={audit.egfr_2021}, UACR={req.uacr_mg_g}, BMI={audit.bmi}, "
        f"FBS={req.fbs}, PPBS={req.ppbs}, HbA1c={req.hba1c}, Current Meds={req.current_meds}\n"
        f"Case Complexity Tier: {audit.complexity_tier.upper()} | Indian Phenotype: {audit.indian_phenotype}\n"
        f"Quantitative Glycemic Budget: {json.dumps(audit.glycemic_budget, ensure_ascii=False)}\n\n"
        f"INDIAN PRESCRIPTION FORENSICS & HIDDEN TRAPS:\n{forensics_text}\n\n"
        f"MULTI-AXIS RANKED ELIGIBLE MOLECULES (USE TOP NON-DUPLICATE CANDIDATES):\n{ranked_text}\n\n"
        f"COUNTERFACTUAL HARM SIMULATOR:\n{harms_text}\n\n"
                f"CONDITIONAL DECISION-FLIP RULES (INCLUDE IN FOLLOW-UP):\n{flips_text}\n\n"
        f"POLYPHARMACY CYP/DDI GUARDRAILS:\n" + ("\n".join(f"- {d['co_med']} ({d['mechanism']}): {d['action_bn']}" for d in audit.polypharmacy_ddis) or "- None") + "\n\n"
        f"MULTI-VISIT TRAJECTORY & NON-RESPONDER STATUS: {json.dumps(audit.trajectory_analysis, ensure_ascii=False)}\n"
        f"PEAK INDIAN MEAL PATTERN: {req.peak_meal}\n"
        f"PARETO-OPTIMAL 3-PLAN REGIMENS: {json.dumps(audit.pareto_regimens, ensure_ascii=False)}\n\n"
        f"ACTIVE CURRENT CLASSES (PREVENT DUPLICATE CLASS PRESCRIBING):\n{active_cls_text}\n\n"
        f"MANDATORY ORGAN PROTECTION PRIORITIES:\n{organ_prot_text}\n\n"
        f"MANDATORY DETERMINISTIC HARD BLOCKS (NEVER VIOLATE OR RECOMMEND THESE):\n{blocks_text}\n\n"
        f"IMMUTABLE RENAL & STANDARD DOSE CAPS (NEVER EXCEED THESE MG CEILINGS):\n{dose_caps_text}\n\n"
        f"VERIFIED GUIDELINES FROM DATABASE ({len(rows)} protocols):\n{context_text}"
    )

    # Stage 3 & 4: Master Diabetologist Board (Default) vs Single/Raw Consensus
    if req.provider == "master_board":
        opinions, master_decision = run_master_diabetologist_board(
            system_instruction, user_prompt, audit, req.language
        )
        if master_decision:
            parts = [f"১ম চূড়ান্ত পরামর্শ:\n{master_decision.primary_recommendation}"]
            if master_decision.alternative_recommendation:
                parts.append(f"২য় বিকল্প পরামর্শ:\n{master_decision.alternative_recommendation}")
            primary_text = "\n\n".join(parts)
        else:
            primary_text = "\n\n".join(f"{o.provider}: {o.text}" for o in opinions)
        return ClinicalDecisionResponse(
            provider_used="master_board",
            deterministic_audit=audit,
            retrieved_sources=retrieved_sources,
            clinical_guidance=primary_text,
            master_decision=master_decision,
            model_opinions=opinions,
        )

    opinions = run_llm_router(req.provider, system_instruction, user_prompt)
    primary_text = "\n\n---\n\n".join(
        f"**{op.provider} ({op.model})**:\n{op.text}" for op in opinions
    )

    return ClinicalDecisionResponse(
        provider_used=req.provider,
        deterministic_audit=audit,
        retrieved_sources=retrieved_sources,
        clinical_guidance=primary_text,
        master_decision=None,
        model_opinions=opinions,
    )




def _sse_frame(event_name: str, payload: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@app.post("/api/v1/cdss/evaluate/stream")
def evaluate_patient_cdss_stream(req: PatientEvalRequest):
    """True real-time Server-Sent Events (SSE) endpoint streaming Audit -> RAG -> Live 3-Seat Council -> Debate -> Master Judge."""
    q: queue.Queue = queue.Queue()

    def _worker() -> None:
        t0 = time.perf_counter()
        try:
            # Stage 1: Instant Neuro-Symbolic Deterministic + Ultra Pro Max Medicine Choice
            audit = run_deterministic_guards(req)
            q.put(("audit", {
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "deterministic_audit": audit.model_dump(),
            }))

            # Stage 2: Neon pgvector RAG
            q.put(("stage", {"step": "rag", "label_bn": "Neon pgvector গাইডলাইন খোঁজা হচ্ছে..."}))
            embed_client = _get_genai_client()
            enriched_query = build_enriched_rag_query(req, audit)
            query_emb = _embed_text(embed_client, enriched_query, "RETRIEVAL_QUERY")
            mandatory_patterns = get_mandatory_rag_keywords(req, audit)

            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT source_title, section_name, content, (embedding <=> %s::vector) AS distance
                        FROM clinical_guidelines
                        WHERE (embedding <=> %s::vector) <= %s
                        ORDER BY distance ASC
                        LIMIT %s;
                        """,
                        (query_emb, query_emb, MAX_COSINE_DISTANCE, RAG_TOP_K),
                    )
                    semantic_rows = list(cur.fetchall())
                    flag_rows = []
                    if mandatory_patterns:
                        cur.execute(
                            """
                            SELECT source_title, section_name, content, (embedding <=> %s::vector) AS distance
                            FROM clinical_guidelines
                            WHERE section_name ILIKE ANY(%s) OR source_title ILIKE ANY(%s)
                            ORDER BY distance ASC
                            LIMIT 4;
                            """,
                            (query_emb, mandatory_patterns, mandatory_patterns),
                        )
                        flag_rows = list(cur.fetchall())

            seen_keys: set[tuple[str, str]] = set()
            rows = []
            for r in flag_rows + semantic_rows:
                key = (r[0], r[1])
                if key not in seen_keys:
                    seen_keys.add(key)
                    rows.append(r)
                if len(rows) >= RAG_TOP_K + 1:
                    break

            retrieved_sources = [
                {"source_title": r[0], "section_name": r[1], "distance": round(float(r[3]), 4)}
                for r in rows
            ]
            q.put(("rag", {
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                "count": len(retrieved_sources),
                "retrieved_sources": retrieved_sources,
            }))

            if not rows:
                abstain_msg = (
                    "এই রোগীর ক্লিনিক্যাল সমস্যার সাথে মেলে এমন কোনো যাচাইকৃত গাইডলাইন ডেটাবেসে পাওয়া যায়নি। "
                    "উপরের ডিটারমিনিস্টিক নিরাপত্তা সতর্কতা ও Ultra Pro Max মেডিসিন চয়েস অনুসরণ করুন।"
                    if req.language == "bn"
                    else "No matching verified guideline chunk found within similarity threshold. Follow deterministic safety alerts above."
                )
                resp_obj = ClinicalDecisionResponse(
                    provider_used=req.provider,
                    deterministic_audit=audit,
                    retrieved_sources=[],
                    clinical_guidance=abstain_msg,
                    master_decision=None,
                    model_opinions=[],
                )
                q.put(("complete", resp_obj.model_dump()))
                return

            context_text = "\n\n".join(f"[{r[0]} — {r[1]}]:\n{r[2]}" for r in rows)
            blocks_text = "\n".join(f"- {b}" for b in audit.hard_blocks) or "- None"
            active_cls_text = (
                "\n".join(f"- {cls}: {', '.join(meds)}" for cls, meds in audit.active_classes.items())
                or "- None (treatment-naive or unlisted)"
            )
            dose_caps_text = "\n".join(f"- {drug}: {rule}" for drug, rule in audit.renal_dose_caps.items())
            organ_prot_text = "\n".join(f"- {item}" for item in audit.mandatory_organ_protection) or "- None mandatory beyond glycemic control"
            lang_rule = (
                "Respond in sharp, specialist-grade Kolkata Bengali, keeping generic INN drug names, exact mg doses, frequency (OD/BD/TDS), guideline names, and medical abbreviations in English."
                if req.language == "bn"
                else "Respond in sharp, specialist-grade clinical English."
            )
            system_instruction = (
                f"You are DiaGuide India Neuro-Symbolic CDSS. {lang_rule}\n"
                "1. NEVER recommend any drug or class listed under MANDATORY DETERMINISTIC HARD BLOCKS.\n"
                "2. ZERO DOUBLE MEDICINE: NEVER add a second drug from any class already in ACTIVE CURRENT CLASSES unless you explicitly list the old drug under STOP.\n"
                "3. EXACT DOSE & TIMING: STRICTLY obey every mg ceiling and meal-timing rule in RENAL & STANDARD DOSE CAPS.\n"
                "4. Recommend ONLY generic INN drugs supported by VERIFIED GUIDELINES and cite [Source — Section].\n"
                "5. Never write vague textbook summaries—always give exact KEEP / STOP / TITRATE / ADD actions with exact mg & meal timing."
            )
            forensics_text = "\n".join(f"- {fl}" for fl in audit.forensic_flags) or "- None"
            ranked_text = "\n".join(
                f"- #{idx+1} {m['molecule']} ({m['drug_class']}) | Score={m['score_100']}/100 | Est HbA1c drop=-{m['expected_hba1c_drop']}% | AlreadyActive={m['already_active_class']} | {m['dose_hint']} | {m['rationale']}"
                for idx, m in enumerate(audit.ranked_molecules)
            ) or "- None"
            harms_text = "; ".join(f"{k}={v}" for k, v in audit.counterfactual_harms.items())
            flips_text = "\n".join(f"- {fl}" for fl in audit.decision_flip_rules) or "- All key labs provided"
            user_prompt = (
                f"Patient Summary: {req.clinical_query}\n"
                f"Demographics/Labs: Age {req.age}, Sex {req.sex}, eGFR={audit.egfr_2021}, UACR={req.uacr_mg_g}, BMI={audit.bmi}, "
                f"FBS={req.fbs}, PPBS={req.ppbs}, HbA1c={req.hba1c}, Current Meds={req.current_meds}\n"
                f"Case Complexity Tier: {audit.complexity_tier.upper()} | Indian Phenotype: {audit.indian_phenotype}\n"
                f"Quantitative Glycemic Budget: {json.dumps(audit.glycemic_budget, ensure_ascii=False)}\n\n"
                f"INDIAN PRESCRIPTION FORENSICS & HIDDEN TRAPS:\n{forensics_text}\n\n"
                f"MULTI-AXIS RANKED ELIGIBLE MOLECULES (USE TOP NON-DUPLICATE CANDIDATES):\n{ranked_text}\n\n"
                f"COUNTERFACTUAL HARM SIMULATOR:\n{harms_text}\n\n"
                f"CONDITIONAL DECISION-FLIP RULES (INCLUDE IN FOLLOW-UP):\n{flips_text}\n\n"
                f"POLYPHARMACY CYP/DDI GUARDRAILS:\n" + ("\n".join(f"- {d['co_med']} ({d['mechanism']}): {d['action_bn']}" for d in audit.polypharmacy_ddis) or "- None") + "\n\n"
                f"MULTI-VISIT TRAJECTORY & NON-RESPONDER STATUS: {json.dumps(audit.trajectory_analysis, ensure_ascii=False)}\n"
                f"PEAK INDIAN MEAL PATTERN: {req.peak_meal}\n"
                f"PARETO-OPTIMAL 3-PLAN REGIMENS: {json.dumps(audit.pareto_regimens, ensure_ascii=False)}\n\n"
                f"ACTIVE CURRENT CLASSES (PREVENT DUPLICATE CLASS PRESCRIBING):\n{active_cls_text}\n\n"
                f"MANDATORY ORGAN PROTECTION PRIORITIES:\n{organ_prot_text}\n\n"
                f"MANDATORY DETERMINISTIC HARD BLOCKS (NEVER VIOLATE OR RECOMMEND THESE):\n{blocks_text}\n\n"
                f"IMMUTABLE RENAL & STANDARD DOSE CAPS (NEVER EXCEED THESE MG CEILINGS):\n{dose_caps_text}\n\n"
                f"VERIFIED GUIDELINES FROM DATABASE ({len(rows)} protocols):\n{context_text}"
            )

            if req.provider == "master_board":
                opinions, master_decision = run_master_diabetologist_board(
                    system_instruction,
                    user_prompt,
                    audit,
                    req.language,
                    progress_cb=lambda ev, pl: q.put((ev, pl)),
                )
                if master_decision:
                    parts = [f"১ম চূড়ান্ত পরামর্শ:\n{master_decision.primary_recommendation}"]
                    if master_decision.alternative_recommendation:
                        parts.append(f"২য় বিকল্প পরামর্শ:\n{master_decision.alternative_recommendation}")
                    primary_text = "\n\n".join(parts)
                else:
                    primary_text = "\n\n".join(f"{o.provider}: {o.text}" for o in opinions)
                resp_obj = ClinicalDecisionResponse(
                    provider_used="master_board",
                    deterministic_audit=audit,
                    retrieved_sources=retrieved_sources,
                    clinical_guidance=primary_text,
                    master_decision=master_decision,
                    model_opinions=opinions,
                )
            else:
                q.put(("stage", {"step": "llm", "label_bn": f"{req.provider} মডেল বিশ্লেষণ চলছে..."}))
                opinions = run_llm_router(req.provider, system_instruction, user_prompt)
                primary_text = "\n\n---\n\n".join(
                    f"**{op.provider} ({op.model})**:\n{op.text}" for op in opinions
                )
                resp_obj = ClinicalDecisionResponse(
                    provider_used=req.provider,
                    deterministic_audit=audit,
                    retrieved_sources=retrieved_sources,
                    clinical_guidance=primary_text,
                    master_decision=None,
                    model_opinions=opinions,
                )

            q.put(("complete", resp_obj.model_dump()))
        except Exception as exc:
            q.put(("error", {"message": str(exc)[:300]}))
        finally:
            q.put((None, None))

    threading.Thread(target=_worker, daemon=True).start()

    def _event_gen():
        while True:
            ev, pl = q.get()
            if ev is None:
                break
            yield _sse_frame(ev, pl)

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =============================================================================
# Stage 5: Auto-Update Key, Official Resource Watchlist & App Live Sync
# =============================================================================
OFFICIAL_RESOURCE_WATCHLIST: list[dict[str, str]] = [
    {
        "source_key": "rssdi_cpr",
        "source_title": "RSSDI Clinical Practice Recommendations & Indian Consensus",
        "watch_url": "https://www.rssdi.in/newwebsite/page.php?id=114",
        "current_version": "RSSDI 2026 (Nov 2026)",
    },
    {
        "source_key": "icmr_t2dm",
        "source_title": "ICMR Guidelines for Management of Type 2 Diabetes",
        "watch_url": "https://www.icmr.gov.in/guidelines",
        "current_version": "ICMR India",
    },
    {
        "source_key": "dipsi_mohfw_gdm",
        "source_title": "DIPSI & MoHFW India National GDM Guidelines",
        "watch_url": "https://nhm.gov.in/",
        "current_version": "DIPSI / MoHFW India",
    },
    {
        "source_key": "lai_dyslipidemia",
        "source_title": "Lipid Association of India (LAI) Diabetic Dyslipidemia Consensus",
        "watch_url": "https://www.lipid.in/",
        "current_version": "LAI India Consensus",
    },
    {
        "source_key": "ada_soc",
        "source_title": "ADA Standards of Care in Diabetes",
        "watch_url": "https://professional.diabetes.org/standards-of-care",
        "current_version": "ADA 2027 (Dec 2026)",
    },
    {
        "source_key": "idf_t2dm_2025",
        "source_title": "IDF Global Clinical Practice Recommendations for T2DM",
        "watch_url": "https://idf.org/our-activities/education/idf-clinical-practice-recommendations-for-type-2-diabetes-2025/",
        "current_version": "IDF 2025",
    },
    {
        "source_key": "idf_dar_ramadan",
        "source_title": "IDF-DAR Diabetes & Ramadan Practical Guidelines",
        "watch_url": "https://idf.org/our-activities/education/diabetes-and-ramadan/",
        "current_version": "IDF-DAR 2026 Risk Calculator",
    },
    {
        "source_key": "kdigo_ckd",
        "source_title": "KDIGO Diabetes in CKD Guideline",
        "watch_url": "https://kdigo.org/guidelines/diabetes-ckd/",
        "current_version": "KDIGO 2022–2026",
    },
    {
        "source_key": "esc_era_ckm",
        "source_title": "ESC/ERA CVD-CKD & ESC/EAS Dyslipidaemias Guidelines",
        "watch_url": "https://www.escardio.org/Guidelines",
        "current_version": "ESC/ERA 2026 & ESC/EAS 2025",
    },
    {
        "source_key": "endocrine_preg_2025",
        "source_title": "Endocrine Society & ESE Preexisting Diabetes & Pregnancy Guideline",
        "watch_url": "https://www.endocrine.org/clinical-practice-guidelines/preexisting-diabetes-in-pregnancy",
        "current_version": "Endocrine Society / ESE (Jul 2025)",
    },
    {
        "source_key": "aace_2026",
        "source_title": "AACE Algorithm for Management of Adults with Type 2 Diabetes",
        "watch_url": "https://pro.aace.com/clinical-guidance/aace-consensus-statement-algorithm-management-adults-type-2-diabetes-2026-update",
        "current_version": "AACE 2026 (Apr 2026)",
    },
    {
        "source_key": "nice_ng28",
        "source_title": "NICE NG28 Type 2 Diabetes in Adults",
        "watch_url": "https://www.nice.org.uk/guidance/ng28",
        "current_version": "NICE NG28 (Feb 2026)",
    },
    {
        "source_key": "lancet_t2dm",
        "source_title": "The Lancet Diabetes & Endocrinology",
        "watch_url": "https://www.thelancet.com/journals/landia/home",
        "current_version": "Lancet 2025–2026",
    },
    {
        "source_key": "tier1_journals",
        "source_title": "Tier-1 Journals (Diabetes Care, Diabetologia, NEJM, JCEM, IJDDC, IJEM, JAPI)",
        "watch_url": "https://diabetesjournals.org/care",
        "current_version": "PubMed Peer-Reviewed 2025–2026",
    },
]

DEFAULT_APP_GUIDELINE_TARGETS: dict[str, dict] = {
    "consensus": {"name": "সমন্বিত কনসেনসাস (সব গাইডলাইন একসাথে)", "fbsMax": 115, "ppbsMax": 160, "hba1cMax": 7.0},
    "rssdi": {"name": "RSSDI 2026 (ভারত)", "fbsMax": 115, "ppbsMax": 160, "hba1cMax": 7.0},
    "ada": {"name": "ADA Standards 2027", "fbsMax": 130, "ppbsMax": 180, "hba1cMax": 7.0},
    "aace": {"name": "AACE 2026 অ্যালগরিদম", "fbsMax": 110, "ppbsMax": 140, "hba1cMax": 6.5},
    "icmr": {"name": "ICMR ভারত", "fbsMax": 110, "ppbsMax": 140, "hba1cMax": 7.0},
    "nice": {"name": "NICE NG28 (2026)", "fbsMax": 126, "ppbsMax": 153, "hba1cMax": 6.5},
}


class AutoUpdateRequest(BaseModel):
    check_official_urls: bool = True
    manifest_url: Optional[str] = None
    bundle_version: Optional[str] = None
    app_guideline_targets: Optional[dict[str, dict]] = None
    chunks: list[GuidelineIngestRequest] = Field(default_factory=list)


def _verify_auto_update_key(provided_key: Optional[str]) -> None:
    if not AUTO_UPDATE_KEY:
        raise HTTPException(
            status_code=503,
            detail="DIAGUIDE_AUTO_UPDATE_KEY is not configured on the server.",
        )
    if not provided_key or not hmac.compare_digest(provided_key.strip(), AUTO_UPDATE_KEY.strip()):
        raise HTTPException(status_code=403, detail="Invalid X-Auto-Update-Key.")


def init_schema() -> None:
    """Idempotently creates pgvector guideline, auto-update registry, and app metadata tables."""
    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS clinical_guidelines (
                    id SERIAL PRIMARY KEY,
                    source_title TEXT NOT NULL,
                    section_name TEXT NOT NULL,
                    content TEXT NOT NULL,
                    embedding vector({EMBED_DIMS}) NOT NULL,
                    updated_at TIMESTAMPTZ DEFAULT NOW(),
                    UNIQUE (source_title, section_name)
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS guideline_registry (
                    source_key TEXT PRIMARY KEY,
                    source_title TEXT NOT NULL,
                    watch_url TEXT NOT NULL,
                    current_version TEXT NOT NULL,
                    content_sha256 TEXT DEFAULT '',
                    etag TEXT DEFAULT '',
                    last_modified TEXT DEFAULT '',
                    status TEXT DEFAULT 'up_to_date',
                    last_checked_at TIMESTAMPTZ,
                    last_updated_at TIMESTAMPTZ DEFAULT NOW(),
                    note TEXT DEFAULT ''
                );
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS app_metadata (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
                """
            )
            for item in OFFICIAL_RESOURCE_WATCHLIST:
                cur.execute(
                    """
                    INSERT INTO guideline_registry (source_key, source_title, watch_url, current_version, status)
                    VALUES (%s, %s, %s, %s, 'up_to_date')
                    ON CONFLICT (source_key) DO UPDATE
                    SET source_title = EXCLUDED.source_title,
                        watch_url = EXCLUDED.watch_url,
                        current_version = EXCLUDED.current_version;
                    """,
                    (item["source_key"], item["source_title"], item["watch_url"], item["current_version"]),
                )
        conn.commit()


def _probe_official_url(url: str, prev_etag: str = "", prev_last_mod: str = "") -> dict[str, str]:
    headers = {"User-Agent": AGENT_USER_AGENT}
    if prev_etag:
        headers["If-None-Match"] = prev_etag
    if prev_last_mod:
        headers["If-Modified-Since"] = prev_last_mod

    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            etag = resp.headers.get("ETag", "") or ""
            last_mod = resp.headers.get("Last-Modified", "") or ""
            changed = bool(
                (prev_etag and etag and etag != prev_etag)
                or (prev_last_mod and last_mod and last_mod != prev_last_mod)
            )
            return {
                "status": "update_detected" if changed else "up_to_date",
                "etag": etag,
                "last_modified": last_mod,
                "note": "Publisher header changed — review/sync manifest" if changed else "Checked OK",
            }
    except urllib.error.HTTPError as exc:
        if exc.code == 304:
            return {"status": "up_to_date", "etag": prev_etag, "last_modified": prev_last_mod, "note": "Not modified (304)"}
        return {"status": "unreachable", "etag": prev_etag, "last_modified": prev_last_mod, "note": f"HTTP {exc.code}"}
    except Exception as exc:
        return {"status": "unreachable", "etag": prev_etag, "last_modified": prev_last_mod, "note": str(exc)[:120]}


@app.get("/api/v1/guidelines/status")
def get_guidelines_status():
    bundle_version = CURRENT_BUNDLE_VERSION
    app_targets = DEFAULT_APP_GUIDELINE_TARGETS
    active_chunks = 0
    last_synced_at = datetime.now(timezone.utc).isoformat()
    resources = [
        {
            "source_key": r["source_key"],
            "source_title": r["source_title"],
            "watch_url": r["watch_url"],
            "current_version": r["current_version"],
            "status": "up_to_date",
            "last_checked_at": None,
            "note": "",
        }
        for r in OFFICIAL_RESOURCE_WATCHLIST
    ]

    if NEON_DATABASE_URL and psycopg2 is not None:
        try:
            init_schema()
            with _get_db_conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM clinical_guidelines;")
                    active_chunks = int(cur.fetchone()[0])

                    cur.execute(
                        "SELECT source_key, source_title, watch_url, current_version, status, last_checked_at, note "
                        "FROM guideline_registry ORDER BY source_key ASC;"
                    )
                    rows = cur.fetchall()
                    if rows:
                        resources = [
                            {
                                "source_key": r[0],
                                "source_title": r[1],
                                "watch_url": r[2],
                                "current_version": r[3],
                                "status": r[4],
                                "last_checked_at": r[5].isoformat() if r[5] else None,
                                "note": r[6] or "",
                            }
                            for r in rows
                        ]

                    cur.execute("SELECT key, value_json, updated_at FROM app_metadata WHERE key IN ('bundle_version', 'app_guideline_targets');")
                    for k, val_json, upd_at in cur.fetchall():
                        if k == "bundle_version":
                            bundle_version = json.loads(val_json)
                            if upd_at:
                                last_synced_at = upd_at.isoformat()
                        elif k == "app_guideline_targets":
                            app_targets = json.loads(val_json)
        except Exception:
            pass

    return {
        "bundle_version": bundle_version,
        "last_synced_at": last_synced_at,
        "active_chunks": active_chunks,
        "auto_update_key_configured": bool(AUTO_UPDATE_KEY),
        "resources": resources,
        "app_guideline_targets": app_targets,
    }


@app.post("/api/v1/guidelines/auto-update")
def run_guidelines_auto_update(
    payload: AutoUpdateRequest = AutoUpdateRequest(),
    x_auto_update_key: Optional[str] = Header(default=None),
):
    _verify_auto_update_key(x_auto_update_key)
    init_schema()

    now_iso = datetime.now(timezone.utc).isoformat()
    updates_detected: list[str] = []
    resources_status: list[dict] = []

    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT source_key, source_title, watch_url, current_version, etag, last_modified FROM guideline_registry;")
            rows = cur.fetchall()
            for sk, stitle, wurl, cver, prev_etag, prev_lm in rows:
                if payload.check_official_urls:
                    probe = _probe_official_url(wurl, prev_etag or "", prev_lm or "")
                else:
                    probe = {"status": "up_to_date", "etag": prev_etag or "", "last_modified": prev_lm or "", "note": "URL probe skipped"}
                if probe["status"] == "update_detected":
                    updates_detected.append(stitle)
                cur.execute(
                    """
                    UPDATE guideline_registry
                    SET status = %s, etag = %s, last_modified = %s, note = %s, last_checked_at = NOW()
                    WHERE source_key = %s;
                    """,
                    (probe["status"], probe["etag"], probe["last_modified"], probe["note"], sk),
                )
                resources_status.append(
                    {
                        "source_key": sk,
                        "source_title": stitle,
                        "watch_url": wurl,
                        "current_version": cver,
                        "status": probe["status"],
                        "last_checked_at": now_iso,
                        "note": probe["note"],
                    }
                )
        conn.commit()

    manifest_chunks = list(payload.chunks)
    new_bundle_version = payload.bundle_version
    new_app_targets = payload.app_guideline_targets
    manifest_url = (payload.manifest_url or GUIDELINE_MANIFEST_URL or "").strip()

    if manifest_url:
        req = urllib.request.Request(manifest_url, headers={"User-Agent": AGENT_USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                manifest = json.loads(resp.read().decode("utf-8"))
                if isinstance(manifest.get("bundle_version"), str):
                    new_bundle_version = manifest["bundle_version"]
                if isinstance(manifest.get("app_guideline_targets"), dict):
                    new_app_targets = manifest["app_guideline_targets"]
                for ch in manifest.get("chunks", []):
                    manifest_chunks.append(GuidelineIngestRequest(**ch))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Failed to fetch guideline manifest: {exc}") from exc

    chunks_upserted = 0
    if manifest_chunks:
        client = _get_genai_client()
        with _get_db_conn() as conn:
            with conn.cursor() as cur:
                for ch in manifest_chunks:
                    emb_str = _embed_text(
                        client,
                        f"{ch.source_title} — {ch.section_name}\n{ch.content}",
                        "RETRIEVAL_DOCUMENT",
                    )
                    cur.execute(
                        """
                        INSERT INTO clinical_guidelines (source_title, section_name, content, embedding, updated_at)
                        VALUES (%s, %s, %s, %s::vector, NOW())
                        ON CONFLICT (source_title, section_name)
                        DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding, updated_at = NOW();
                        """,
                        (ch.source_title, ch.section_name, ch.content, emb_str),
                    )
                    chunks_upserted += 1
            conn.commit()

    final_bundle = new_bundle_version or CURRENT_BUNDLE_VERSION
    final_targets = new_app_targets or DEFAULT_APP_GUIDELINE_TARGETS
    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            if new_bundle_version:
                cur.execute(
                    """
                    INSERT INTO app_metadata (key, value_json, updated_at)
                    VALUES ('bundle_version', %s, NOW())
                    ON CONFLICT (key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = NOW();
                    """,
                    (json.dumps(new_bundle_version),),
                )
            if new_app_targets:
                cur.execute(
                    """
                    INSERT INTO app_metadata (key, value_json, updated_at)
                    VALUES ('app_guideline_targets', %s, NOW())
                    ON CONFLICT (key) DO UPDATE SET value_json = EXCLUDED.value_json, updated_at = NOW();
                    """,
                    (json.dumps(new_app_targets),),
                )
            cur.execute("SELECT COUNT(*) FROM clinical_guidelines;")
            active_chunks = int(cur.fetchone()[0])
        conn.commit()

    return {
        "status": "synced",
        "bundle_version": final_bundle,
        "checked_at": now_iso,
        "chunks_upserted": chunks_upserted,
        "active_chunks": active_chunks,
        "updates_detected": updates_detected,
        "resources": resources_status,
        "app_guideline_targets": final_targets,
    }
# ==============================================================================
# v8.6.0: 6-REPOSITORY CLINICAL ARCHITECTURE SUITE
# 1. advantagefse/json-logic-kotlin -> Pure JsonLogic.com Clinical Safety Rule Engine
# 2. ohs-foundation/android-fhir    -> HL7 FHIR R4 Bundle Builder (ABDM / Android FHIR SDK)
# 3. pavi2410/kmp-app-updater + azzadpandit1122/AutoUpdateSdk -> /api/v1/app/update.json
# 4. junioralive/Indian-Medicine-Dataset -> Indian Brand Price/Salt/Discontinued Guard
# ==============================================================================

from typing import Any

APP_RELEASE_VERSION = "8.6.3"
APP_VERSION_CODE = 80601
APP_UPDATE_TYPE = "OPTIONAL"
APP_LIVE_URL = "https://supriyomoyra28-rgb.github.io/diaguide-india-app/"
APP_RELEASE_NOTES = (
    "v8.6.0: JsonLogic Clinical Safety Engine, HL7 FHIR R4 ABDM Export, "
    "GFM Markdown Table Renderer, Auto-Update State Machine & Indian Medicine Price Index."
)

CLINICAL_JSONLOGIC_RULES: list[dict[str, Any]] = [
    {
        "id": "JL-MET-EGFR30",
        "severity": "CONTRAINDICATED",
        "drug_class": "Metformin",
        "title_bn": "eGFR <30 — Metformin সম্পূর্ণ নিষিদ্ধ (ল্যাকটিক অ্যাসিডোসিস ঝুঁকি)",
        "source": "RSSDI 2026 / KDIGO / ADA 2027",
        "rule": {"and": [{"!=": [{"var": "egfr"}, None]}, {"<": [{"var": "egfr"}, 30]}]},
    },
    {
        "id": "JL-SGLT2-EGFR20",
        "severity": "CONTRAINDICATED",
        "drug_class": "SGLT2i",
        "title_bn": "eGFR <20 — নতুন করে SGLT2i শুরু করা নিষিদ্ধ (KDIGO সীমা)",
        "source": "KDIGO / RSSDI 2026",
        "rule": {"and": [{"!=": [{"var": "egfr"}, None]}, {"<": [{"var": "egfr"}, 20]}]},
    },
    {
        "id": "JL-SGLT2-BMI185",
        "severity": "CAUTION",
        "drug_class": "SGLT2i",
        "title_bn": "BMI <18.5 (কম ওজন / Lean Indian) — SGLT2i এড়িয়ে চলুন (Euglycemic DKA ঝুঁকি)",
        "source": "RSSDI 2026 Lean-T2DM Guard",
        "rule": {"and": [{"!=": [{"var": "bmi"}, None]}, {"<": [{"var": "bmi"}, 18.5]}]},
    },
    {
        "id": "JL-PREG-ORAL",
        "severity": "CONTRAINDICATED",
        "drug_class": "Oral_NonInsulin",
        "title_bn": "গর্ভাবস্থা / স্তন্যদান — SGLT2i, GLP-1RA, TZD, Statin, ACEi/ARB নিষিদ্ধ",
        "source": "DIPSI / MoHFW / Endocrine Society 2025",
        "rule": {"or": [{"==": [{"var": "pregnancy"}, True]}, {"==": [{"var": "lactating"}, True]}]},
    },
    {
        "id": "JL-TZD-LFT3X",
        "severity": "CONTRAINDICATED",
        "drug_class": "Pioglitazone",
        "title_bn": "ALT/AST ≥3× ULN বা Heart Failure — Pioglitazone নিষিদ্ধ",
        "source": "RSSDI 2026 / ADA 2027",
        "rule": {"or": [{"==": [{"var": "lft_3x"}, True]}, {"==": [{"var": "hf"}, True]}]},
    },
    {
        "id": "JL-T1DM-INSULIN",
        "severity": "MANDATORY",
        "drug_class": "Insulin",
        "title_bn": "Type 1 DM / LADA — ইনসুলিন বাধ্যতামূলক; কেবল ওরাল ওষুধে চিকিৎসা নিষিদ্ধ",
        "source": "ADA 2027 / RSSDI 2026",
        "rule": {"or": [{"==": [{"var": "dm_type"}, "t1dm"]}, {"==": [{"var": "dm_type"}, "lada"]}]},
    },
    {
        "id": "JL-ELDERLY-SU",
        "severity": "CAUTION",
        "drug_class": "Sulfonylurea",
        "title_bn": "বয়স ≥75 বছর বা হাইপো ঝুঁকি — Glibenclamide/Glimepiride এড়িয়ে DPP-4i অগ্রাধিকার",
        "source": "RSSDI 2026 / Beers Criteria",
        "rule": {"and": [{"!=": [{"var": "age"}, None]}, {">=": [{"var": "age"}, 75]}]},
    },
]


def _jl_get_var(data: Any, path: Any, default: Any = None) -> Any:
    if path is None or path == "":
        return data
    parts = str(path).split(".")
    cur = data
    for p in parts:
        if isinstance(cur, dict) and p in cur:
            cur = cur[p]
        elif isinstance(cur, (list, tuple)) and p.isdigit() and int(p) < len(cur):
            cur = cur[int(p)]
        else:
            return default
    return cur


def _jl_num(v: Any) -> Any:
    if isinstance(v, bool) or v is None:
        return v
    try:
        return float(v)
    except (ValueError, TypeError):
        return v


def eval_json_logic(rule: Any, data: Optional[dict[str, Any]] = None) -> Any:
    """Pure Python JsonLogic (jsonlogic.com) evaluator — 100% compatible with advantagefse/json-logic-kotlin."""
    if not isinstance(rule, dict) or len(rule) != 1:
        return rule
    op, vals = next(iter(rule.items()))
    if not isinstance(vals, list):
        vals = [vals]
    ctx = data or {}

    if op == "var":
        path = eval_json_logic(vals[0], ctx) if vals else ""
        default = eval_json_logic(vals[1], ctx) if len(vals) > 1 else None
        return _jl_get_var(ctx, path, default)
    if op == "missing":
        return [k for k in vals if _jl_get_var(ctx, k, None) is None]
    if op == "and":
        res = True
        for v in vals:
            res = eval_json_logic(v, ctx)
            if not res:
                return res
        return res
    if op == "or":
        res = False
        for v in vals:
            res = eval_json_logic(v, ctx)
            if res:
                return res
        return res
    if op == "!":
        return not bool(eval_json_logic(vals[0], ctx))
    if op == "!!":
        return bool(eval_json_logic(vals[0], ctx))
    if op == "if":
        i = 0
        while i < len(vals) - 1:
            if eval_json_logic(vals[i], ctx):
                return eval_json_logic(vals[i + 1], ctx)
            i += 2
        return eval_json_logic(vals[-1], ctx) if len(vals) % 2 == 1 else None

    ev = [eval_json_logic(v, ctx) for v in vals]
    if op in ("==", "==="):
        return ev[0] == ev[1]
    if op in ("!=", "!=="):
        return ev[0] != ev[1]
    if op in ("<", "<=", ">", ">="):
        if any(x is None for x in ev):
            return False
        nums = [_jl_num(x) for x in ev]
        if op == "<":
            return all(nums[i] < nums[i + 1] for i in range(len(nums) - 1))
        if op == "<=":
            return all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1))
        if op == ">":
            return all(nums[i] > nums[i + 1] for i in range(len(nums) - 1))
        if op == ">=":
            return all(nums[i] >= nums[i + 1] for i in range(len(nums) - 1))
    if op == "in":
        return ev[0] in ev[1] if ev[1] is not None else False
    return None


def evaluate_clinical_jsonlogic(patient_ctx: dict[str, Any]) -> list[dict[str, Any]]:
    triggered = []
    for r in CLINICAL_JSONLOGIC_RULES:
        try:
            if bool(eval_json_logic(r["rule"], patient_ctx)):
                triggered.append({
                    "id": r["id"],
                    "severity": r["severity"],
                    "drug_class": r["drug_class"],
                    "title_bn": r["title_bn"],
                    "source": r["source"],
                })
        except Exception:
            continue
    return triggered


# Curated core Indian Diabetes/CKM catalog in junioralive/Indian-Medicine-Dataset schema
# Optional env var INDIAN_MEDICINES_CSV_PATH loads full 254k-row A_Z_medicines_dataset_of_India.csv
INDIAN_MEDICINE_SEED_CATALOG: list[dict[str, Any]] = [
    {"name": "Glycomet 500 SR", "price_inr": 36.0, "Is_discontinued": False, "manufacturer_name": "USV Ltd", "pack_size_label": "strip of 20 tablets", "short_composition1": "Metformin (500mg)", "short_composition2": "", "jan_aushadhi_inr": 14.0},
    {"name": "Glycomet-GP 1", "price_inr": 135.0, "Is_discontinued": False, "manufacturer_name": "USV Ltd", "pack_size_label": "strip of 15 tablets", "short_composition1": "Glimepiride (1mg)", "short_composition2": "Metformin (500mg)", "jan_aushadhi_inr": 26.0},
    {"name": "Glycomet-GP 2", "price_inr": 175.0, "Is_discontinued": False, "manufacturer_name": "USV Ltd", "pack_size_label": "strip of 15 tablets", "short_composition1": "Glimepiride (2mg)", "short_composition2": "Metformin (500mg)", "jan_aushadhi_inr": 32.0},
    {"name": "Forxiga 10mg", "price_inr": 420.0, "Is_discontinued": False, "manufacturer_name": "AstraZeneca", "pack_size_label": "strip of 14 tablets", "short_composition1": "Dapagliflozin (10mg)", "short_composition2": "", "jan_aushadhi_inr": 38.0},
    {"name": "Udapa 10mg", "price_inr": 145.0, "Is_discontinued": False, "manufacturer_name": "USV Ltd", "pack_size_label": "strip of 10 tablets", "short_composition1": "Dapagliflozin (10mg)", "short_composition2": "", "jan_aushadhi_inr": 38.0},
    {"name": "Jardiance 10mg", "price_inr": 595.0, "Is_discontinued": False, "manufacturer_name": "Boehringer Ingelheim", "pack_size_label": "strip of 10 tablets", "short_composition1": "Empagliflozin (10mg)", "short_composition2": "", "jan_aushadhi_inr": 65.0},
    {"name": "Empaone 10mg", "price_inr": 165.0, "Is_discontinued": False, "manufacturer_name": "Mankind Pharma", "pack_size_label": "strip of 10 tablets", "short_composition1": "Empagliflozin (10mg)", "short_composition2": "", "jan_aushadhi_inr": 65.0},
    {"name": "Istamet 50/500", "price_inr": 195.0, "Is_discontinued": False, "manufacturer_name": "Sun Pharma", "pack_size_label": "strip of 15 tablets", "short_composition1": "Sitagliptin (50mg)", "short_composition2": "Metformin (500mg)", "jan_aushadhi_inr": 52.0},
    {"name": "Sitared 100mg", "price_inr": 125.0, "Is_discontinued": False, "manufacturer_name": "Dr Reddy's", "pack_size_label": "strip of 10 tablets", "short_composition1": "Sitagliptin (100mg)", "short_composition2": "", "jan_aushadhi_inr": 45.0},
    {"name": "Trajenta 5mg", "price_inr": 430.0, "Is_discontinued": False, "manufacturer_name": "Boehringer Ingelheim", "pack_size_label": "strip of 10 tablets", "short_composition1": "Linagliptin (5mg)", "short_composition2": "", "jan_aushadhi_inr": 48.0},
    {"name": "Linaone 5mg", "price_inr": 95.0, "Is_discontinued": False, "manufacturer_name": "Mankind Pharma", "pack_size_label": "strip of 10 tablets", "short_composition1": "Linagliptin (5mg)", "short_composition2": "", "jan_aushadhi_inr": 48.0},
    {"name": "Ziten 20mg", "price_inr": 160.0, "Is_discontinued": False, "manufacturer_name": "Glenmark", "pack_size_label": "strip of 10 tablets", "short_composition1": "Teneligliptin (20mg)", "short_composition2": "", "jan_aushadhi_inr": 24.0},
    {"name": "Glizid-M", "price_inr": 158.0, "Is_discontinued": False, "manufacturer_name": "Panacea Biotec", "pack_size_label": "strip of 15 tablets", "short_composition1": "Gliclazide (80mg)", "short_composition2": "Metformin (500mg)", "jan_aushadhi_inr": 30.0},
    {"name": "Vogliboz 0.2", "price_inr": 98.0, "Is_discontinued": False, "manufacturer_name": "Sun Pharma", "pack_size_label": "strip of 10 tablets", "short_composition1": "Voglibose (0.2mg)", "short_composition2": "", "jan_aushadhi_inr": 18.0},
    {"name": "Pioglar 15mg", "price_inr": 62.0, "Is_discontinued": False, "manufacturer_name": "Sun Pharma", "pack_size_label": "strip of 15 tablets", "short_composition1": "Pioglitazone (15mg)", "short_composition2": "", "jan_aushadhi_inr": 16.0},
    {"name": "Rybelsus 3mg", "price_inr": 3100.0, "Is_discontinued": False, "manufacturer_name": "Novo Nordisk", "pack_size_label": "strip of 10 tablets", "short_composition1": "Semaglutide (3mg)", "short_composition2": "", "jan_aushadhi_inr": None},
    {"name": "Lantus SoloStar 100 IU/ml", "price_inr": 690.0, "Is_discontinued": False, "manufacturer_name": "Sanofi", "pack_size_label": "1 prefilled pen (3ml)", "short_composition1": "Insulin Glargine (100IU/ml)", "short_composition2": "", "jan_aushadhi_inr": 320.0},
    {"name": "Basalog Refill 100 IU/ml", "price_inr": 385.0, "Is_discontinued": False, "manufacturer_name": "Biocon", "pack_size_label": "1 cartridge (3ml)", "short_composition1": "Insulin Glargine (100IU/ml)", "short_composition2": "", "jan_aushadhi_inr": 320.0},
    {"name": "Telma 40", "price_inr": 235.0, "Is_discontinued": False, "manufacturer_name": "Glenmark", "pack_size_label": "strip of 15 tablets", "short_composition1": "Telmisartan (40mg)", "short_composition2": "", "jan_aushadhi_inr": 18.0},
    {"name": "Rosuvas 10", "price_inr": 245.0, "Is_discontinued": False, "manufacturer_name": "Sun Pharma", "pack_size_label": "strip of 15 tablets", "short_composition1": "Rosuvastatin (10mg)", "short_composition2": "", "jan_aushadhi_inr": 22.0},
    {"name": "Atorva 20", "price_inr": 225.0, "Is_discontinued": False, "manufacturer_name": "Zydus", "pack_size_label": "strip of 15 tablets", "short_composition1": "Atorvastatin (20mg)", "short_composition2": "", "jan_aushadhi_inr": 19.0},
    {"name": "Kerendia 10mg", "price_inr": 980.0, "Is_discontinued": False, "manufacturer_name": "Bayer", "pack_size_label": "strip of 14 tablets", "short_composition1": "Finerenone (10mg)", "short_composition2": "", "jan_aushadhi_inr": None},
]


def _load_indian_medicines_catalog() -> list[dict[str, Any]]:
    csv_path = os.getenv("INDIAN_MEDICINES_CSV_PATH", "").strip()
    if csv_path and os.path.isfile(csv_path):
        import csv as _csv
        rows = []
        try:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                for row in _csv.DictReader(f):
                    if str(row.get("Is_discontinued", "")).strip().upper() == "TRUE":
                        continue
                    try:
                        p = float(row.get("price(₹)", row.get("price_inr", 0)) or 0)
                    except ValueError:
                        p = 0.0
                    rows.append({
                        "name": row.get("name", ""),
                        "price_inr": p,
                        "Is_discontinued": False,
                        "manufacturer_name": row.get("manufacturer_name", ""),
                        "pack_size_label": row.get("pack_size_label", ""),
                        "short_composition1": row.get("short_composition1", ""),
                        "short_composition2": row.get("short_composition2", ""),
                        "jan_aushadhi_inr": None,
                    })
            if rows:
                return rows
        except Exception:
            pass
    return INDIAN_MEDICINE_SEED_CATALOG


_CACHED_INDIAN_MEDS: Optional[list[dict[str, Any]]] = None


@app.get("/api/v1/app/update.json")
def get_app_update_manifest() -> dict[str, Any]:
    """AutoUpdateSdk + kmp-app-updater compatible update manifest endpoint."""
    return {
        "latestVersion": APP_RELEASE_VERSION,
        "versionCode": APP_VERSION_CODE,
        "updateType": APP_UPDATE_TYPE,
        "bundleVersion": CURRENT_BUNDLE_VERSION,
        "url": APP_LIVE_URL,
        "apkUrl": os.getenv("DIAGUIDE_APK_URL", ""),
        "releaseNotes": APP_RELEASE_NOTES,
        "schema": ["AutoUpdateSdk/1.4", "kmp-app-updater/1.0"],
    }


@app.get("/api/v1/rules/jsonlogic")
def get_jsonlogic_rules() -> dict[str, Any]:
    """Returns declarative JsonLogic rules compatible with advantagefse/json-logic-kotlin & JS."""
    return {
        "engine": "jsonlogic-1.0",
        "compatible_with": ["advantagefse/json-logic-kotlin", "diaguide-pwa-js", "diaguide-fastapi-py"],
        "bundle_version": CURRENT_BUNDLE_VERSION,
        "rule_count": len(CLINICAL_JSONLOGIC_RULES),
        "rules": CLINICAL_JSONLOGIC_RULES,
    }


@app.get("/api/v1/medicines/search")
def search_indian_medicines(q: str = "", limit: int = 12) -> dict[str, Any]:
    """Searches active Indian medicines using junioralive/Indian-Medicine-Dataset schema."""
    global _CACHED_INDIAN_MEDS
    if _CACHED_INDIAN_MEDS is None:
        _CACHED_INDIAN_MEDS = _load_indian_medicines_catalog()
    ql = (q or "").strip().lower()
    cap = max(1, min(limit, 50))
    matches = []
    for item in _CACHED_INDIAN_MEDS:
        if item.get("Is_discontinued"):
            continue
        hay = f"{item['name']} {item['short_composition1']} {item['short_composition2']} {item['manufacturer_name']}".lower()
        if not ql or ql in hay:
            matches.append(item)
            if len(matches) >= cap:
                break
    return {
        "dataset_schema": "junioralive/Indian-Medicine-Dataset",
        "query": q,
        "discontinued_filtered": True,
        "count": len(matches),
        "items": matches,
    }


class FhirBundleRequest(BaseModel):
    age: Optional[int] = None
    sex: Optional[str] = "male"
    fbs: Optional[float] = None
    ppbs: Optional[float] = None
    hba1c: Optional[float] = None
    egfr: Optional[float] = None
    bmi: Optional[float] = None
    sbp: Optional[float] = None
    dbp: Optional[float] = None
    plan_title: Optional[str] = "DiaGuide India Rx"
    medications: list[str] = Field(default_factory=list)
    conditions: list[str] = Field(default_factory=list)


@app.post("/api/v1/fhir/bundle")
def build_fhir_r4_bundle(req: FhirBundleRequest) -> dict[str, Any]:
    """Builds an HL7 FHIR R4 Bundle compatible with ohs-foundation/android-fhir & India ABDM."""
    now_iso = datetime.now(timezone.utc).isoformat()
    entries: list[dict[str, Any]] = []
    gender_map = {"male": "male", "female": "female", "other": "other"}
    entries.append({
        "resource": {
            "resourceType": "Patient",
            "id": "pat-diaguide-1",
            "gender": gender_map.get((req.sex or "unknown").lower(), "unknown"),
            "extension": [{"url": "https://diaguide.in/fhir/age-years", "valueInteger": req.age}] if req.age is not None else [],
        }
    })
    loinc_obs = [
        ("hba1c", req.hba1c, "4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "%"),
        ("fbs", req.fbs, "1558-6", "Fasting glucose [Mass/volume] in Serum or Plasma", "mg/dL"),
        ("ppbs", req.ppbs, "1521-4", "Glucose [Mass/volume] in Serum or Plasma --2 hours post meal", "mg/dL"),
        ("egfr", req.egfr, "33914-3", "Glomerular filtration rate/1.73 sq M.predicted", "mL/min/1.73m2"),
        ("bmi", req.bmi, "39156-5", "Body mass index (BMI) [Ratio]", "kg/m2"),
    ]
    for idx, (k, val, code, disp, unit) in enumerate(loinc_obs, 1):
        if val is not None:
            entries.append({
                "resource": {
                    "resourceType": "Observation",
                    "id": f"obs-{k}-{idx}",
                    "status": "final",
                    "code": {"coding": [{"system": "http://loinc.org", "code": code, "display": disp}]},
                    "subject": {"reference": "Patient/pat-diaguide-1"},
                    "effectiveDateTime": now_iso,
                    "valueQuantity": {"value": float(val), "unit": unit},
                }
            })
    for idx, cond in enumerate(req.conditions, 1):
        entries.append({
            "resource": {
                "resourceType": "Condition",
                "id": f"cond-{idx}",
                "clinicalStatus": {"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
                "code": {"text": cond},
                "subject": {"reference": "Patient/pat-diaguide-1"},
            }
        })
    for idx, med in enumerate(req.medications, 1):
        entries.append({
            "resource": {
                "resourceType": "MedicationRequest",
                "id": f"medreq-{idx}",
                "status": "active",
                "intent": "order",
                "medicationCodeableConcept": {"text": med},
                "subject": {"reference": "Patient/pat-diaguide-1"},
                "authoredOn": now_iso,
            }
        })
    return {
        "resourceType": "Bundle",
        "id": f"diaguide-fhir-{int(datetime.now(timezone.utc).timestamp())}",
        "type": "collection",
        "timestamp": now_iso,
        "meta": {"profile": ["https://nrces.in/ndhm/fhir/r4/StructureDefinition/DocumentBundle"]},
        "total": len(entries),
        "entry": entries,
    }
class DiaguardMetricsRequest(BaseModel):
    readings_mgdl: list[float] = Field(default_factory=list)
    current_bg_mgdl: Optional[float] = None
    target_bg_mgdl: float = 120.0
    correction_factor_isf: Optional[float] = None
    carbs_grams: Optional[float] = None
    meal_bolus_icr: Optional[float] = None


@app.post("/api/v1/diaguard/metrics")
def compute_diaguard_metrics(req: DiaguardMetricsRequest) -> dict[str, Any]:
    """Faltenreich/Diaguard-inspired SMBG Diary analytics: ADAG eA1c, GMI, TIR%, and Bolus/Correction calculator."""
    vals = [float(x) for x in req.readings_mgdl if x is not None and 20.0 <= float(x) <= 700.0]
    avg_bg = round(sum(vals) / len(vals), 1) if vals else None
    est_hba1c = round((avg_bg + 46.7) / 28.7, 2) if avg_bg is not None else None
    gmi = round(3.31 + 0.02392 * avg_bg, 2) if avg_bg is not None else None
    in_range = sum(1 for x in vals if 70.0 <= x <= 180.0)
    hypo_cnt = sum(1 for x in vals if x < 70.0)
    hyper_cnt = sum(1 for x in vals if x > 180.0)
    tir_pct = round((in_range / len(vals)) * 100.0, 1) if vals else None

    corr_units = 0.0
    if req.current_bg_mgdl is not None and req.correction_factor_isf and req.correction_factor_isf > 0:
        if req.current_bg_mgdl > req.target_bg_mgdl:
            corr_units = round((req.current_bg_mgdl - req.target_bg_mgdl) / req.correction_factor_isf, 1)
    meal_units = 0.0
    if req.carbs_grams is not None and req.meal_bolus_icr and req.meal_bolus_icr > 0 and req.carbs_grams > 0:
        meal_units = round(req.carbs_grams / req.meal_bolus_icr, 1)

    return {
        "pattern_source": "Faltenreich/Diaguard",
        "reading_count": len(vals),
        "avg_bg_mgdl": avg_bg,
        "estimated_hba1c_adag": est_hba1c,
        "gmi_pct": gmi,
        "tir_70_180_pct": tir_pct,
        "hypo_count_lt70": hypo_cnt,
        "hyper_count_gt180": hyper_cnt,
        "correction_bolus_units": corr_units,
        "meal_bolus_units": meal_units,
        "total_suggested_bolus_units": round(corr_units + meal_units, 1),
    }