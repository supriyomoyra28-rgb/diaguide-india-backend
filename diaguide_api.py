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

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hmac
import json
import math
import os
import re
import urllib.error
import urllib.request
from typing import Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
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
NEON_DATABASE_URL = os.getenv("NEON_DATABASE_URL", "")
ADMIN_INGEST_KEY = os.getenv("DIAGUIDE_ADMIN_KEY", "")
AUTO_UPDATE_KEY = os.getenv("DIAGUIDE_AUTO_UPDATE_KEY", "") or ADMIN_INGEST_KEY
GUIDELINE_MANIFEST_URL = os.getenv("GUIDELINE_MANIFEST_URL", "")
CURRENT_BUNDLE_VERSION = os.getenv("DIAGUIDE_BUNDLE_VERSION", "2027.1")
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
NVIDIA_SECOND_MODEL = os.getenv("NVIDIA_SECOND_MODEL", "moonshotai/kimi-k3.1-pro")
ENABLE_SECOND_NVIDIA = os.getenv("ENABLE_SECOND_NVIDIA", "false").lower() == "true"
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-6")
MASTER_JUDGE_PROVIDER = os.getenv("MASTER_JUDGE_PROVIDER", "auto")  # auto | claude | gemini | openai | nvidia
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "medium")  # minimal | low | medium | high | xhigh
GEMINI_JUDGE_THINKING_LEVEL = os.getenv("GEMINI_JUDGE_THINKING_LEVEL", "high")
SPECIALIST_TIMEOUT_SEC = float(os.getenv("SPECIALIST_TIMEOUT_SEC", "38.0"))

EMBED_DIMS = 768
MAX_COSINE_DISTANCE = 0.55
RAG_TOP_K = 5

app = FastAPI(
    title="DiaGuide India Neuro-Symbolic Master Diabetologist Board API",
    version="4.0.2",
    description="Neuro-Symbolic Pharmacology Guards + Hybrid Flag-Aware RAG + Adversarial Red-Team Panel + Rubric-Scored Master Judge",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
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
    current_meds: list[str] = Field(default_factory=list)
    flags: PatientFlags = Field(default_factory=PatientFlags)
    provider: Literal["master_board", "gemini", "openai", "claude", "consensus"] = "master_board"
    language: Literal["bn", "en"] = "bn"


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
# Stage 1a: Deterministic Clinical Safety Engine + Complexity Scoring
# =============================================================================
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
    try:
        if OpenAI is None or not NVIDIA_API_KEY:
            return ProviderOpinion(provider=provider_label, role=role, model=target_model, status="error", text="NVIDIA_API_KEY configured নয়।")
        client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, timeout=SPECIALIST_TIMEOUT_SEC)
        resp = client.chat.completions.create(
            model=target_model,
            temperature=0.1,
            max_tokens=1300,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        return ProviderOpinion(provider=provider_label, role=role, model=target_model, status="ok", text=text)
    except Exception as exc:
        return ProviderOpinion(provider=provider_label, role=role, model=target_model, status="error", text=f"{provider_label} error: {exc}")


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
    if NVIDIA_API_KEY:
        return ("NVIDIA NIM", NVIDIA_MODEL, _call_nvidia)
    return (None, None, None)


def _invoke_judge(judge_fn, judge_system: str, judge_prompt: str) -> ProviderOpinion:
    if judge_fn is _call_gemini:
        return judge_fn(judge_system, judge_prompt, "Master Diabetologist Judge", deep_thinking=True)
    return judge_fn(judge_system, judge_prompt, "Master Diabetologist Judge")


def run_master_diabetologist_board(
    base_system: str,
    user_prompt: str,
    audit: DeterministicAuditResult,
    language: str = "bn",
) -> tuple[list[ProviderOpinion], Optional[MasterBoardDecision]]:
    """
    Stage 3: Adaptive Complexity Panel (Regimen Architect + Adversarial Pharmacology Prosecutor).
    Stage 4: Rubric-Scored Master Diabetologist Judge + Deterministic Post-Verifier + 1-Shot Auto-Repair.
    """
    judge_name, judge_model, judge_fn = _select_judge_caller()
    has_external_specialists = bool(
        NVIDIA_API_KEY
        or ANTHROPIC_API_KEY
        or (OPENAI_API_KEY and OPENAI_MODEL.strip() != "openrouter/free")
    )
    specialist_jobs = []

    architect_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE: Senior Indian Diabetologist Regimen Architect.\n"
        + "Output a CONCRETE, ZERO-FLUFF OPD prescription using ONLY these 4 sections:\n"
        + "1) KEEP (current meds to continue with exact dose & timing)\n"
        + "2) STOP (any contraindicated, duplicate-class, or hypo-causing meds to discontinue + why)\n"
        + "3) TITRATE / SWITCH (exact old dose -> new dose & timing, including molecules split out from a stopped FDC)\n"
        + "4) ADD (ONLY brand-new drug classes NOT already in ACTIVE CURRENT CLASSES: exact generic INN, mg, frequency, meal timing & [Source — Section]).\n"
        + "STRICT RULES: Keep pill burden realistic for Indian OPD (prefer 2–3 high-value classes over 4-drug 7-pill regimens; drop low-value Voglibose rather than stacking 4 oral classes for HbA1c <9%). NEVER give vague advice without exact molecule & mg. "
        + "NEVER add a second drug from a class already in ACTIVE CURRENT CLASSES unless you explicitly STOP the old one. "
        + "STRICTLY obey every ceiling in RENAL & STANDARD DOSE CAPS."
    )

    prosecutor_role_prompt = (
        base_system
        + "\nYOUR SPECIALIST ROLE: Adversarial Pharmacology & Safety Prosecutor (Red-Team Auditor).\n"
        + "Your job is to FIND TRAPS and PREVENT PRESCRIBING ERRORS:\n"
        + "1) Audit ACTIVE CURRENT CLASSES for hidden FDC class collisions or duplicate therapy.\n"
        + "2) Check exact eGFR dose ceilings (Metformin <=1000 mg at eGFR 30-44; Sitagliptin 50/25 mg; Vildagliptin 50 mg OD at eGFR <50; Dapagliflozin max 10 mg).\n"
        + "3) Catch missed MANDATORY ORGAN PROTECTION (HF/CKD/ASCVD) and high-variability hypoglycemia or euglycemic DKA traps.\n"
        + "4) Propose the safest, most cost-effective Indian OPD counterfactual regimen (KEEP / STOP / TITRATE / ADD with exact mg & meal timing)."
    )

    if NVIDIA_API_KEY:
        specialist_jobs.append((
            lambda sp, up, r: _call_nvidia(sp, up, r, model_override=NVIDIA_MODEL, provider_label="NVIDIA Nemotron (Architect)"),
            architect_role_prompt,
            "Senior Diabetologist Regimen Architect",
        ))
        # On complex cases, also run Adversarial Prosecutor in parallel (MDAgents adaptive routing)
        if ENABLE_SECOND_NVIDIA and audit.complexity_tier == "complex" and NVIDIA_SECOND_MODEL and NVIDIA_SECOND_MODEL.strip() != NVIDIA_MODEL.strip():
            specialist_jobs.append((
                lambda sp, up, r: _call_nvidia(sp, up, r, model_override=NVIDIA_SECOND_MODEL, provider_label="Kimi K3.1 (Red-Team Prosecutor)"),
                prosecutor_role_prompt,
                "Adversarial Pharmacology & Safety Prosecutor",
            ))

    if OPENAI_API_KEY and OPENAI_MODEL.strip() != "openrouter/free":
        specialist_jobs.append((
            _call_openai,
            prosecutor_role_prompt,
            "Adversarial Pharmacology & Safety Prosecutor",
        ))

    if ANTHROPIC_API_KEY and judge_fn is not _call_claude:
        specialist_jobs.append((
            _call_claude,
            prosecutor_role_prompt,
            "Endocrinology Safety & Edge-Case Prosecutor",
        ))

    if GEMINI_API_KEY and (judge_fn is not _call_gemini or not has_external_specialists):
        specialist_jobs.append((
            _call_gemini,
            architect_role_prompt,
            "Senior Diabetologist Regimen Architect",
        ))

    if not specialist_jobs:
        return (
            [ProviderOpinion(provider="Board", role="System", model="none", status="error", text="কোনো AI API Key (GEMINI/NVIDIA/OPENAI/ANTHROPIC) সেট করা নেই।")],
            None,
        )

    with ThreadPoolExecutor(max_workers=len(specialist_jobs)) as pool:
        futures = [pool.submit(fn, sys_p, user_prompt, role) for fn, sys_p, role in specialist_jobs]
        opinions = [f.result() for f in futures]

    ok_opinions = [o for o in opinions if o.status == "ok" and o.text.strip()]
    if not ok_opinions and GEMINI_API_KEY and judge_fn is _call_gemini:
        fallback_op = _call_gemini(architect_role_prompt, user_prompt, "Senior Diabetologist Fallback")
        opinions.append(fallback_op)
        if fallback_op.status == "ok" and fallback_op.text.strip():
            ok_opinions = [fallback_op]
    if not ok_opinions and OPENAI_API_KEY:
        emergency_op = _call_openai(architect_role_prompt, user_prompt, "Emergency Fallback Specialist")
        opinions.append(emergency_op)
        if emergency_op.status == "ok" and emergency_op.text.strip():
            ok_opinions = [emergency_op]
    if not ok_opinions or judge_fn is None:
        return opinions, None

    panel_dossier = "\n\n".join(
        f"=== SPECIALIST {idx+1}: {o.provider} ({o.role}) ===\n{o.text}"
        for idx, o in enumerate(ok_opinions)
    )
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
        '"follow_up_and_red_flags": "Exact follow-up labs (e.g., eGFR/K+ in 2-4 wks, SMBG, HbA1c in 3 mo) & urgent referral red flags"}'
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
            )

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
    return opinions, decision


def run_llm_router(provider: str, system_instruction: str, user_prompt: str) -> list[ProviderOpinion]:
    if provider == "gemini":
        return [_call_gemini(system_instruction, user_prompt)]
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
        "version": "4.0.2",
        "service": "diaguide-master-board-cdss",
        "embed_model": EMBED_MODEL,
        "master_judge": {"provider": judge_name, "model": judge_model},
        "providers_configured": {
            "gemini": bool(GEMINI_API_KEY),
            "openai": bool(OPENAI_API_KEY),
            "nvidia": bool(NVIDIA_API_KEY),
            "claude": bool(ANTHROPIC_API_KEY),
        },
        "models": {
            "gemini": GEMINI_MODEL,
            "gemini_fallbacks": GEMINI_FALLBACK_MODELS,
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
            "auto_repair_post_check": True,
            "rag_top_k": RAG_TOP_K,
            "specialist_timeout_sec": SPECIALIST_TIMEOUT_SEC,
        },
        "bundle_version": CURRENT_BUNDLE_VERSION,
        "auto_update_enabled": bool(AUTO_UPDATE_KEY),
    }


@app.post("/api/v1/guidelines/ingest")
def ingest_guideline(
    payload: GuidelineIngestRequest,
    x_admin_key: Optional[str] = Header(default=None),
):
    if ADMIN_INGEST_KEY and x_admin_key != ADMIN_INGEST_KEY:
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

    user_prompt = (
        f"Patient Summary: {req.clinical_query}\n"
        f"Demographics/Labs: Age {req.age}, Sex {req.sex}, eGFR={audit.egfr_2021}, UACR={req.uacr_mg_g}, BMI={audit.bmi}, "
        f"FBS={req.fbs}, PPBS={req.ppbs}, HbA1c={req.hba1c}, Current Meds={req.current_meds}\n"
        f"Case Complexity Tier: {audit.complexity_tier.upper()}\n\n"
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


# =============================================================================
# Stage 5: Auto-Update Key, Official Resource Watchlist & App Live Sync
# =============================================================================
OFFICIAL_RESOURCE_WATCHLIST: list[dict[str, str]] = [
    {
        "source_key": "ada_soc",
        "source_title": "ADA Standards of Care in Diabetes",
        "watch_url": "https://professional.diabetes.org/standards-of-care",
        "current_version": "ADA 2027 (Dec 2026)",
    },
    {
        "source_key": "nice_ng28",
        "source_title": "NICE NG28 Type 2 Diabetes in Adults",
        "watch_url": "https://www.nice.org.uk/guidance/ng28",
        "current_version": "NICE NG28 (Feb 2026)",
    },
    {
        "source_key": "kdigo_ckd",
        "source_title": "KDIGO Diabetes in CKD Guideline",
        "watch_url": "https://kdigo.org/guidelines/diabetes-ckd/",
        "current_version": "KDIGO 2022–2026",
    },
    {
        "source_key": "icmr_t2dm",
        "source_title": "ICMR Guidelines for Management of Type 2 Diabetes",
        "watch_url": "https://www.icmr.gov.in/guidelines",
        "current_version": "ICMR India",
    },
    {
        "source_key": "rssdi_cpr",
        "source_title": "RSSDI Clinical Practice Recommendations",
        "watch_url": "https://www.rssdi.in/",
        "current_version": "RSSDI 2026",
    },
    {
        "source_key": "lancet_t2dm",
        "source_title": "The Lancet Diabetes & Endocrinology",
        "watch_url": "https://www.thelancet.com/journals/landia/home",
        "current_version": "Lancet 2025–2026",
    },
]

DEFAULT_APP_GUIDELINE_TARGETS: dict[str, dict] = {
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
                    ON CONFLICT (source_key) DO NOTHING;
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