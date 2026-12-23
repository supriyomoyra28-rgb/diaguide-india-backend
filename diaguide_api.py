"""
DiaGuide India — 4-Stage Master Diabetologist Clinical Board FastAPI Backend
Architecture:
  Stage 1 (Deterministic Pre-Guards): Hard renal, HF, DKA, pancreatitis, pregnancy,
          liver, plausibility, and Triple Whammy guards + blocked drug tokens.
  Stage 2 (Neon pgvector RAG): Grounded ICMR / RSSDI / ADA / KDIGO protocol retrieval
          using `gemini-embedding-001` (768-dim L2-normalized MRL vectors + cosine threshold).
  Stage 3 (3-Specialist Parallel Panel): Independent blind reviews from:
          - Gemini (Cardio-Renal & Indian Guideline Specialist)
          - ChatGPT (Clinical Pharmacology & Interaction Auditor)
          - Claude (Endocrinology Safety & Edge-Case Critic)
  Stage 4 (Master Diabetologist Judge + Deterministic Post-Verifier):
          Synthesizes all 3 specialist reports into 1 Primary + at most 1 Alternative
          recommendation in Bengali, reports model agreement, resolves conflicts,
          and runs a deterministic post-check against all hard-blocked drugs.

Install:
  pip install -r requirements.txt

Run:
  uvicorn diaguide_api:app --host 0.0.0.0 --port 8000 --reload
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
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
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-6.1-sol")
NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-6")
MASTER_JUDGE_PROVIDER = os.getenv("MASTER_JUDGE_PROVIDER", "auto")  # auto | claude | gemini | openai | nvidia

EMBED_DIMS = 768
MAX_COSINE_DISTANCE = 0.38

app = FastAPI(
    title="DiaGuide India Master Diabetologist Board API",
    version="3.2.0",
    description="Deterministic Guards + Neon pgvector RAG + 3-Model Panel + Master Diabetologist Judge",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict to your Cloudflare Pages / PWA domain in production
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
# Pydantic Schemas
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
# Stage 1: Deterministic Clinical Safety Engine + Blocked Token Registry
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
    f = req.flags
    meds_lower = " ".join(req.current_meds).lower()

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

    if f.hf:
        hard_blocks.append("Pioglitazone (CONTRAINDICATED in Heart Failure, even if MASLD is present)")
        hard_blocks.append("Saxagliptin (AVOID in Heart Failure — hospitalization risk)")
        blocked_tokens.update({"pioglitazone", "saxagliptin"})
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
            alerts.append(SafetyAlert(
                severity="critical",
                code="CKD_EGFR_LT_30",
                message_bn=f"eGFR {egfr} mL/min (<30): Metformin সম্পূর্ণ নিষিদ্ধ এবং Sulfonylurea এড়িয়ে চলুন; Linagliptin 5 mg OD নিরাপদ।",
            ))
        elif egfr < 45:
            alerts.append(SafetyAlert(
                severity="warning",
                code="CKD_EGFR_30_44",
                message_bn=f"eGFR {egfr} mL/min (30–44): Metformin সর্বোচ্চ 1000 mg/দিনে সীমিত রাখুন (নতুন শুরু নয়)। SGLT2i হার্ট-কিডনি বাঁচালেও সুগার কম কমায়—সাথে Linagliptin/GLP-1 RA বিবেচনা করুন।",
            ))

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
            "linagliptin", "pioglitazone", "glimepiride", "gliclazide", "glibenclamide"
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

    on_sglt2 = any(k in meds_lower for k in ("dapa", "empa", "forxiga", "jardiance", "udapa", "oxra"))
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

    return DeterministicAuditResult(
        egfr_2021=egfr,
        bmi=bmi,
        hard_blocks=hard_blocks,
        blocked_tokens=sorted(blocked_tokens),
        safety_alerts=alerts,
        requires_urgent_insulin_rescue=urgent_rescue,
    )


def verify_decision_safety(decision: MasterBoardDecision, blocked_tokens: list[str]) -> MasterBoardDecision:
    """Deterministic Stage 4b post-verifier: flags any hard-blocked drug appearing in affirmative recommendations."""
    violations: list[str] = []
    rec_text = f"{decision.primary_recommendation}\n{decision.alternative_recommendation or ''}".lower()
    # Ignore mentions explicitly paired with Bengali/English negation words right next to the drug
    negation_pattern = r"(?:বন্ধ|নিষিদ্ধ|বাদ|এড়িয়ে|এড়িয়ে|নয়|নয়|avoid|stop|contraindicated|do not)"
    for tok in blocked_tokens:
        for match in re.finditer(rf"\b{re.escape(tok)}\b", rec_text):
            window = rec_text[max(0, match.start() - 40): min(len(rec_text), match.end() + 45)]
            if not re.search(negation_pattern, window):
                violations.append(tok)
                break

    if violations:
        decision.post_check_passed = False
        decision.post_check_violations = violations
        warning_prefix = (
            f"⚠️ [অটো-সেফটি ওভাররাইড]: চূড়ান্ত সুপারিশে নিষিদ্ধ ওষুধ ({', '.join(violations)}) শনাক্ত হয়েছে—"
            "Layer 1 হার্ড-ব্লক অনুযায়ী এগুলো প্রয়োগ করবেন না।\n\n"
        )
        decision.primary_recommendation = warning_prefix + decision.primary_recommendation
    else:
        decision.post_check_passed = True
        decision.post_check_violations = []
    return decision


# =============================================================================
# Stage 2: Neon pgvector RAG (`gemini-embedding-001`, 768-dim L2-normalized)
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


# =============================================================================
# Stage 3 & 4: Specialist Panel + Master Diabetologist Judge
# =============================================================================
def _call_gemini(system_instruction: str, user_prompt: str, role: str = "Cardio-Renal & Indian Guideline Specialist") -> ProviderOpinion:
    try:
        if genai is None or not GEMINI_API_KEY:
            return ProviderOpinion(provider="Gemini", role=role, model=GEMINI_MODEL, status="error", text="GEMINI_API_KEY configured নয়।")
        client = genai.Client(api_key=GEMINI_API_KEY)
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.1,
            ),
        )
        return ProviderOpinion(provider="Gemini", role=role, model=GEMINI_MODEL, status="ok", text=resp.text or "")
    except Exception as exc:
        return ProviderOpinion(provider="Gemini", role=role, model=GEMINI_MODEL, status="error", text=f"Gemini error: {exc}")


def _call_openai(system_instruction: str, user_prompt: str, role: str = "Clinical Pharmacology & Interaction Auditor") -> ProviderOpinion:
    try:
        if OpenAI is None or not OPENAI_API_KEY:
            return ProviderOpinion(provider="ChatGPT", role=role, model=OPENAI_MODEL, status="error", text="OPENAI_API_KEY configured নয়।")
        client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL) if OPENAI_BASE_URL else OpenAI(api_key=OPENAI_API_KEY)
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



def _call_nvidia(system_instruction: str, user_prompt: str, role: str = "Clinical Pharmacology & Interaction Auditor (NVIDIA NIM)") -> ProviderOpinion:
    try:
        if OpenAI is None or not NVIDIA_API_KEY:
            return ProviderOpinion(provider="NVIDIA NIM", role=role, model=NVIDIA_MODEL, status="error", text="NVIDIA_API_KEY configured নয়।")
        client = OpenAI(api_key=NVIDIA_API_KEY, base_url=NVIDIA_BASE_URL, timeout=45.0)
        resp = client.chat.completions.create(
            model=NVIDIA_MODEL,
            temperature=0.1,
            max_tokens=1400,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
        )
        text = resp.choices[0].message.content or ""
        return ProviderOpinion(provider="NVIDIA NIM", role=role, model=NVIDIA_MODEL, status="ok", text=text)
    except Exception as exc:
        return ProviderOpinion(provider="NVIDIA NIM", role=role, model=NVIDIA_MODEL, status="error", text=f"NVIDIA NIM error: {exc}")

def _call_claude(system_instruction: str, user_prompt: str, role: str = "Endocrinology Safety & Edge-Case Critic") -> ProviderOpinion:
    try:
        if anthropic is None or not ANTHROPIC_API_KEY:
            return ProviderOpinion(provider="Claude", role=role, model=ANTHROPIC_MODEL, status="error", text="ANTHROPIC_API_KEY configured নয়।")
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        msg = client.messages.create(
            model=ANTHROPIC_MODEL,
            max_tokens=1400,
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
    # Auto priority: Claude -> Gemini -> OpenAI -> NVIDIA NIM
    if ANTHROPIC_API_KEY:
        return ("Claude", ANTHROPIC_MODEL, _call_claude)
    if GEMINI_API_KEY:
        return ("Gemini", GEMINI_MODEL, _call_gemini)
    if OPENAI_API_KEY:
        return ("ChatGPT", OPENAI_MODEL, _call_openai)
    if NVIDIA_API_KEY:
        return ("NVIDIA NIM", NVIDIA_MODEL, _call_nvidia)
    return (None, None, None)


def run_master_diabetologist_board(
    base_system: str,
    user_prompt: str,
    audit: DeterministicAuditResult,
    language: str = "bn",
) -> tuple[list[ProviderOpinion], Optional[MasterBoardDecision]]:
    """
    Stage 3: Run up to 3 independent specialist models in parallel (blind to each other).
    Stage 4: Pass all specialist reports to the Master Diabetologist Judge to synthesize
             1 Primary + at most 1 Alternative recommendation, then run deterministic post-check.
    """
    specialist_jobs = []
    if GEMINI_API_KEY:
        specialist_jobs.append((
            _call_gemini,
            base_system + "\nYour Specialist Role: Cardio-Renal & Indian Guideline Specialist (RSSDI 2026, KDIGO 2026, ICMR, Indian diet & cost-effectiveness). Be concise.",
            "Cardio-Renal & Indian Guideline Specialist",
        ))
    if OPENAI_API_KEY:
        specialist_jobs.append((
            _call_openai,
            base_system + "\nYour Specialist Role: Clinical Pharmacology & Drug-Interaction Auditor (KD Tripathi, exact renal dose caps, meal timing, FDC collisions). Be concise.",
            "Clinical Pharmacology & Interaction Auditor",
        ))
    if NVIDIA_API_KEY:
        nv_role = (
            "Independent Second-Opinion Diabetologist (NVIDIA NIM)"
            if OPENAI_API_KEY
            else "Clinical Pharmacology & Interaction Auditor (NVIDIA NIM)"
        )
        specialist_jobs.append((
            _call_nvidia,
            base_system + "\nYour Specialist Role: Clinical Pharmacology, Drug-Interaction & Safety Auditor (KD Tripathi, exact renal dose caps, meal timing, FDC collisions, hypo/DKA risks). Be concise.",
            nv_role,
        ))
    if ANTHROPIC_API_KEY:
        specialist_jobs.append((
            _call_claude,
            base_system + "\nYour Specialist Role: Endocrinology Safety & Edge-Case Critic (ADA 2026/27, Euglycemic DKA, high-variability hypo traps, geriatric deprescribing, hepatic/pregnancy safety). Be concise.",
            "Endocrinology Safety & Edge-Case Critic",
        ))

    if not specialist_jobs:
        return (
            [ProviderOpinion(provider="Board", role="System", model="none", status="error", text="কোনো AI API Key (GEMINI/OPENAI/ANTHROPIC) সেট করা নেই।")],
            None,
        )

    with ThreadPoolExecutor(max_workers=len(specialist_jobs)) as pool:
        futures = [pool.submit(fn, sys_p, user_prompt, role) for fn, sys_p, role in specialist_jobs]
        opinions = [f.result() for f in futures]

    ok_opinions = [o for o in opinions if o.status == "ok" and o.text.strip()]
    judge_name, judge_model, judge_fn = _select_judge_caller()
    if not ok_opinions or judge_fn is None:
        return opinions, None

    panel_dossier = "\n\n".join(
        f"=== SPECIALIST {idx+1}: {o.provider} ({o.role}) ===\n{o.text}"
        for idx, o in enumerate(ok_opinions)
    )
    lang_note = (
        "Write all user-facing fields in clear Kolkata Bengali, keeping generic INN drug names, guideline names, and medical abbreviations in English."
        if language == "bn"
        else "Write all user-facing fields in concise clinical English."
    )

    judge_system = (
        "You are the MASTER OF DIABETES MANAGEMENT (Senior Chief Endocrinologist & Clinical Arbiter).\n"
        f"{lang_note}\n"
        "You are auditing independent reports from 3 specialist models alongside immutable Deterministic Hard Blocks and Verified Guidelines.\n"
        "Your job:\n"
        "1. Cross-check every specialist recommendation against MANDATORY DETERMINISTIC HARD BLOCKS and VERIFIED GUIDELINES.\n"
        "2. Reject any hallucinated, ungrounded, or contraindicated drug.\n"
        "3. Synthesize into EXACTLY ONE best primary recommendation (`primary_recommendation`) and at most ONE secondary/budget alternative (`alternative_recommendation`, or null if only one safe option exists).\n"
        "4. Return STRICT JSON ONLY (no extra text outside JSON) with keys:\n"
        '   {"agreement_level": "unanimous"|"majority"|"split_caution"|"single_model", '
        '"agreement_summary_bn": "short 1-line agreement summary", '
        '"primary_recommendation": "1st choice generic INN regimen, exact dose, meal timing, rationale & [Source — Section] citation", '
        '"alternative_recommendation": "Optional 2nd/budget choice or null", '
        '"conflicts_resolved": "Brief note on any specialist disagreement resolved or safety check confirmed", '
        '"follow_up_and_red_flags": "Concise follow-up labs & urgent referral triggers"}'
    )

    judge_prompt = (
        f"{user_prompt}\n\n"
        f"=== INDEPENDENT SPECIALIST PANEL REPORTS ({len(ok_opinions)} models responded) ===\n{panel_dossier}"
    )

    raw_judge = judge_fn(judge_system, judge_prompt, "Master Diabetologist Judge")
    try:
        parsed = _parse_judge_json(raw_judge.text)
        ag_level = parsed.get("agreement_level", "majority")
        if ag_level not in ("unanimous", "majority", "split_caution", "single_model"):
            ag_level = "single_model" if len(ok_opinions) == 1 else "majority"
        decision = MasterBoardDecision(
            judge_provider=judge_name,
            judge_model=judge_model,
            agreement_level=ag_level,
            agreement_summary_bn=str(parsed.get("agreement_summary_bn") or f"{len(ok_opinions)}টি বিশেষজ্ঞ মডেলের সমন্বিত মূল্যায়ন"),
            primary_recommendation=str(parsed.get("primary_recommendation") or raw_judge.text),
            alternative_recommendation=parsed.get("alternative_recommendation") or None,
            conflicts_resolved=str(parsed.get("conflicts_resolved") or ""),
            follow_up_and_red_flags=str(parsed.get("follow_up_and_red_flags") or ""),
        )
    except Exception:
        # Graceful fallback if judge returned prose instead of strict JSON
        decision = MasterBoardDecision(
            judge_provider=judge_name,
            judge_model=judge_model,
            agreement_level="single_model" if len(ok_opinions) == 1 else "majority",
            agreement_summary_bn=f"{len(ok_opinions)}টি মডেলের সমন্বিত মাস্টার মূল্যায়ন",
            primary_recommendation=raw_judge.text or ok_opinions[0].text,
            alternative_recommendation=None,
            conflicts_resolved="",
            follow_up_and_red_flags="",
        )

    # Stage 4b: Deterministic post-check against blocked_tokens
    decision = verify_decision_safety(decision, audit.blocked_tokens)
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
            "openai": OPENAI_MODEL,
            "nvidia": NVIDIA_MODEL,
            "claude": ANTHROPIC_MODEL,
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
    # Stage 1: Deterministic Safety Guards FIRST
    audit = run_deterministic_guards(req)

    # Stage 2: Retrieve verified clinical guidelines from Neon pgvector
    embed_client = _get_genai_client()
    query_emb = _embed_text(embed_client, req.clinical_query, "RETRIEVAL_QUERY")

    with _get_db_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT source_title, section_name, content, (embedding <=> %s::vector) AS distance
                FROM clinical_guidelines
                WHERE (embedding <=> %s::vector) <= %s
                ORDER BY distance ASC
                LIMIT 3;
                """,
                (query_emb, query_emb, MAX_COSINE_DISTANCE),
            )
            rows = cur.fetchall()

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
    lang_rule = (
        "Respond in clear Kolkata Bengali, keeping generic INN drug names, guideline names, and medical abbreviations in English."
        if req.language == "bn"
        else "Respond in concise clinical English."
    )

    system_instruction = (
        f"You are DiaGuide India CDSS. {lang_rule}\n"
        "1. NEVER recommend any drug or class listed under MANDATORY DETERMINISTIC HARD BLOCKS.\n"
        "2. Recommend ONLY generic INN drugs explicitly supported by the VERIFIED GUIDELINES.\n"
        "3. Cite [Source — Section] next to every clinical recommendation.\n"
        "4. If the retrieved guidelines do not cover the patient's main presentation, explicitly refuse to prescribe.\n"
        "5. End with concise follow-up labs and red-flag referral signs."
    )

    user_prompt = (
        f"Patient Summary: {req.clinical_query}\n"
        f"Demographics/Labs: Age {req.age}, Sex {req.sex}, eGFR={audit.egfr_2021}, BMI={audit.bmi}, "
        f"FBS={req.fbs}, PPBS={req.ppbs}, HbA1c={req.hba1c}, Current Meds={req.current_meds}\n\n"
        f"MANDATORY DETERMINISTIC HARD BLOCKS (NEVER VIOLATE OR RECOMMEND THESE):\n{blocks_text}\n\n"
        f"VERIFIED GUIDELINES FROM DATABASE:\n{context_text}"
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
# Stage 5: Auto-Update Key, Official Resource Watchlist & App Live Sync (v3.1.0)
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
    """Conditional HTTP check against official guideline publisher URL to detect new releases."""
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
    """Public read-only sync endpoint for DiaGuide India app to check latest versions & targets."""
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
    """Protected by X-Auto-Update-Key: probes official sources, syncs verified manifest chunks, and updates app targets."""
    _verify_auto_update_key(x_auto_update_key)
    init_schema()

    now_iso = datetime.now(timezone.utc).isoformat()
    updates_detected: list[str] = []
    resources_status: list[dict] = []

    # 1. Probe official resource URLs for release changes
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

    # 2. Pull optional verified remote manifest JSON (if configured or supplied)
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

    # 3. Upsert changed/new guideline chunks with gemini-embedding-001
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

    # 4. Persist updated bundle_version & app_guideline_targets for automatic frontend sync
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
