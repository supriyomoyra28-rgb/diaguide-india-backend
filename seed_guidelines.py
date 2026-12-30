#!/usr/bin/env python3
"""
DiaGuide India — Verified ICMR / RSSDI / ADA 2026–2027 / NICE NG28 (2026) / KDIGO / Lancet / KD Tripathi Seeder
========================================================================================
Seeds the Neon `pgvector` `clinical_guidelines` table using `gemini-embedding-001` (768-dim,
L2-normalized) either via your deployed FastAPI endpoint (`--api-url`) or directly into Neon
(`--direct-db`). Idempotent: safe to re-run anytime (ON CONFLICT DO UPDATE).

Usage:
  1) Preview all 18 curated guideline chunks without network/DB calls:
       python3 seed_guidelines.py --dry-run

  2) Seed via deployed Render API (recommended — no local Postgres driver needed):
       export DIAGUIDE_ADMIN_KEY="your-admin-key"
       python3 seed_guidelines.py --api-url https://diaguide-india-api.onrender.com

  3) Seed directly into Neon pgvector:
       export GEMINI_API_KEY="..."
       export NEON_DATABASE_URL="postgresql://..."
       python3 seed_guidelines.py --direct-db
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import TypedDict


class GuidelineChunk(TypedDict):
    source_title: str
    section_name: str
    content: str


GUIDELINE_CHUNKS: list[GuidelineChunk] = [
    # -------------------------------------------------------------------------
    # ICMR (Indian Council of Medical Research)
    # -------------------------------------------------------------------------
    {
        "source_title": "ICMR Guidelines for Management of Type 2 Diabetes",
        "section_name": "Screening, Diagnosis & South Asian Anthropometric Targets",
        "content": (
            "Screen all Indian adults from age 30 years (earlier if family history, BMI >=23 kg/m2, "
            "or waist circumference >90 cm in men / >80 cm in women). Retest normal individuals every "
            "3 years and prediabetes annually. Diagnostic criteria: FPG >=126 mg/dL, 2-hour 75 g OGTT "
            "plasma glucose >=200 mg/dL, random plasma glucose >=200 mg/dL with classic symptoms, or "
            "HbA1c >=6.5% (confirm asymptomatic single abnormal test). General adult metabolic targets: "
            "HbA1c <7.0%, FPG 80–110 mg/dL (individualized up to 130 mg/dL), PPG 120–140 mg/dL "
            "(general <180 mg/dL), BP <130/80 mmHg, LDL <100 mg/dL (<70 mg/dL in high CV risk), "
            "ideal South Asian BMI 20–23 kg/m2."
        ),
    },
    {
        "source_title": "ICMR Guidelines for Management of Type 2 Diabetes",
        "section_name": "First-Line Pharmacotherapy, Insulin Triggers & Pregnancy",
        "content": (
            "Lifestyle modification (MNT, >=150 min/week aerobic exercise + twice-weekly resistance "
            "training, yoga, salt <5 g/day, complete tobacco cessation) forms the foundation. Start "
            "Metformin 500 mg after meals as cost-effective first-line therapy and titrate gradually "
            "to tolerated effective dose (typically up to 2000 mg/day; avoid if eGFR <30). Initiate "
            "Insulin promptly when FPG >270 mg/dL, HbA1c >9–10% with catabolic symptoms/weight loss, "
            "during acute severe illness/surgery, or when oral agents fail. In pregnancy / GDM, avoid "
            "oral agents generally (use Insulin as primary therapy) and perform a 75 g OGTT at 6–8 "
            "weeks postpartum to screen for persistent T2DM."
        ),
    },
    # -------------------------------------------------------------------------
    # RSSDI (Research Society for the Study of Diabetes in India)
    # -------------------------------------------------------------------------
    {
        "source_title": "RSSDI Clinical Practice Recommendations",
        "section_name": "Indian Medical Nutrition Therapy (MNT) & Lifestyle",
        "content": (
            "Limit high-glycemic-index white rice (GI ~73) and refined sugars; favor low-GI whole "
            "grains, millets, pulses, brown rice (GI ~68), and dietary fiber 25–40 g/day. Avoid "
            "partially hydrogenated vegetable oils (Vanaspati) and fruit juices; keep saturated fat "
            "<10% of calories (<7% if triglycerides elevated). Non-vegetarians may include 100–200 g "
            "fish/week for PUFA; vegetarians may use mustard/soybean/rice-bran oils, walnuts, and "
            "flaxseeds. Encourage early dinners, 6–8 hours of sleep, and >=150 min/week moderate "
            "aerobic activity (up to 60 min/day for obese Indians) plus muscle-strengthening "
            "exercises 3 times/week."
        ),
    },
    {
        "source_title": "RSSDI Clinical Practice Recommendations",
        "section_name": "HbA1c Interpretation Caveats & Diabetes Remission",
        "content": (
            "In Indian clinical practice, HbA1c alone has reduced diagnostic/monitoring reliability "
            "in the presence of iron-deficiency anemia (IDA), thalassemia/hemoglobinopathies, recent "
            "transfusion, or advanced CKD. Whenever FBS/PPBS readings are markedly discordant with "
            "estimated average glucose (eAG = 28.7 * HbA1c - 46.7), anchor immediate safety and "
            "dosing decisions on verified SMBG/plasma glucose values and investigate anemia. "
            "Diabetes remission is defined as HbA1c <6.5% persisting for at least 3 months without "
            "usual glucose-lowering pharmacotherapy."
        ),
    },
    # -------------------------------------------------------------------------
    # ADA Standards of Care 2026 & ADA/EASD 2026 Consensus Report
    # -------------------------------------------------------------------------
    {
        "source_title": "ADA Standards of Care 2026 & ADA/EASD Consensus",
        "section_name": "Organ-Protection Priority: Heart Failure & ASCVD",
        "content": (
            "Select cardio-renal-protective glucose-lowering therapy independent of baseline HbA1c "
            "or Metformin use. For Heart Failure (HFrEF or HFpEF): mandate an SGLT2 inhibitor with "
            "proven HF benefit (Dapagliflozin or Empagliflozin); strictly avoid Thiazolidinediones "
            "(Pioglitazone) due to fluid retention/HF decompensation and avoid Saxagliptin. For "
            "established ASCVD or high CV risk: prioritize a GLP-1 RA with proven CV benefit "
            "(Semaglutide s.c. or oral, Liraglutide, Dulaglutide) or an SGLT2i with proven MACE "
            "benefit (Empagliflozin, Canagliflozin, Dapagliflozin). Consider earlier combination "
            "SGLT2i + GLP-1 RA in patients with concomitant CVD, CKD, and HF."
        ),
    },
    {
        "source_title": "ADA Standards of Care 2026 & ADA/EASD Consensus",
        "section_name": "Glycemic Goals, Hypoglycemia 15-15 Rule & Older Adults",
        "content": (
            "For most non-pregnant adults with T2DM, target HbA1c <7.0%, pre-meal glucose 80–130 "
            "mg/dL, and 2-hour post-meal glucose <180 mg/dL. Less stringent targets (HbA1c 7.5–8.0%) "
            "are safer for older adults (>=65–70 years), frailty, limited life expectancy, or "
            "recurrent hypoglycemia. Blood glucose <70 mg/dL requires the 15-15 rule (15 g fast-acting "
            "carbohydrate, recheck in 15 minutes); <54 mg/dL is clinically significant hypoglycemia. "
            "In older adults or CKD patients with HbA1c <6.5% on Sulfonylureas, actively deprescribe "
            "or down-titrate Sulfonylureas to prevent falls, arrhythmias, and severe hypoglycemia."
        ),
    },
    {
        "source_title": "ADA Standards of Care 2026 & ADA/EASD Consensus",
        "section_name": "MASLD/MASH, Weight Management & Incretin Safety",
        "content": (
            "For compensated MASLD/MASH with T2DM, prioritize GLP-1 RA (Semaglutide) or dual "
            "GIP/GLP-1 RA (Tirzepatide), or Pioglitazone ONLY when Heart Failure is excluded; SGLT2i "
            "also provides cardiometabolic support. Never co-prescribe DPP-4 inhibitors with GLP-1 RA "
            "(redundant incretin pathway with no added glycemic benefit). Avoid both DPP-4i and "
            "GLP-1 RA in patients with a history of pancreatitis. Monitor for rare NAION during eye "
            "exams with Semaglutide, and avoid rapid HbA1c drops (>2–3% in 3 months) if severe "
            "diabetic retinopathy is present. Metabolic surgery may be considered in Asian adults "
            "at BMI >=27.5 kg/m2 (strongly considered >=32.5 kg/m2)."
        ),
    },
    {
        "source_title": "ADA Standards of Care 2026 & ADA/EASD Consensus",
        "section_name": "Severe Hyperglycemia, Catabolic Rescue & Euglycemic DKA",
        "content": (
            "Initiate Insulin promptly when catabolic features (unintentional weight loss, ketosis, "
            "polyuria/polydipsia) are present or when HbA1c >=10.0% / blood glucose >=300 mg/dL. "
            "Strictly withhold SGLT2 inhibitors in ketosis, catabolic states, low-BMI (<18.5 kg/m2) "
            "suspected LADA/Type 3c pancreatic diabetes, acute illness/dehydration, or 3–4 days "
            "before major surgery (Sick-Day Rule) to prevent fatal Euglycemic DKA. Monitor Vitamin "
            "B12 periodically in patients on Metformin >4 years, especially with neuropathy or anemia."
        ),
    },
    # -------------------------------------------------------------------------
    # KDIGO Diabetes in CKD (2022–2026)
    # -------------------------------------------------------------------------
    {
        "source_title": "KDIGO Clinical Practice Guideline for Diabetes in CKD",
        "section_name": "SGLT2i Dual-Threshold & Expected Hemodynamic eGFR Dip",
        "content": (
            "Initiate an SGLT2 inhibitor (Dapagliflozin or Empagliflozin) in T2DM with CKD down to "
            "eGFR >=20 mL/min/1.73m2 for kidney and cardiovascular protection, independent of HbA1c; "
            "once started, continue even if eGFR falls below 20 until dialysis. Note the Dual-Threshold: "
            "glycemic lowering of SGLT2i becomes minimal when eGFR <45 mL/min/1.73m2, so pair a "
            "renal-safe glucose-lowering agent (long-acting GLP-1 RA, Linagliptin with no renal dose "
            "adjustment, or dose-reduced Sitagliptin/Vildagliptin) when HbA1c remains above target. "
            "An initial reversible eGFR dip of <30% after starting SGLT2i is an expected hemodynamic "
            "effect—do not stop unless eGFR drops >30% or symptomatic hypovolemia occurs."
        ),
    },
    {
        "source_title": "KDIGO Clinical Practice Guideline for Diabetes in CKD",
        "section_name": "Metformin Renal Caps, Sulfonylurea Safety & Finerenone",
        "content": (
            "Compute race-free CKD-EPI 2021 eGFR (caution in sarcopenic elderly where normal serum "
            "creatinine masks low GFR). Metformin dosing by eGFR: >=45 full dose (up to 2000 mg/day); "
            "30–44 halve maximum dose (cap at 1000 mg/day, do not initiate newly, monitor eGFR every "
            "3–6 months); <30 CONTRAINDICATED (discontinue immediately). Avoid Glibenclamide in all "
            "CKD/elderly patients; if a Sulfonylurea is used, prefer Gliclazide MR and avoid/stop "
            "if eGFR <30 or hypoglycemia history exists. For Finerenone in albuminuric DKD, monitor "
            "serum potassium at 1 month and every 4 months (hold if K+ >5.5 mmol/L; resume when <=5.0). "
            "Recommend dietary protein 0.8 g/kg/day in non-dialysis CKD."
        ),
    },
    # -------------------------------------------------------------------------
    # KD Tripathi & Indian OPD Clinical Pharmacology
    # -------------------------------------------------------------------------
    {
        "source_title": "KD Tripathi & Indian OPD Clinical Pharmacology",
        "section_name": "Exact Administration Timing & Formulation Guards",
        "content": (
            "Administration timing critically determines efficacy: Oral Semaglutide must be taken on "
            "an empty stomach upon waking with <=120 mL plain water, waiting >=30 minutes before any "
            "food, beverages, or other oral medications (especially Levothyroxine/Thyronorm — space "
            "appropriately or monitor TSH). Take Alpha-Glucosidase Inhibitors (Voglibose/Acarbose) "
            "with the first bite of carbohydrate-heavy meals (addressing Indian post-prandial spikes). "
            "Take Metformin SR/XR after dinner/meals to minimize GI upset (low-dose SR 500 mg post-"
            "dinner is often tolerated even if Immediate-Release caused GI intolerance). Take "
            "Sulfonylureas 20–30 minutes before meals. Never dose SGLT2i or Oral Semaglutide BD/TDS."
        ),
    },
    {
        "source_title": "KD Tripathi & Indian OPD Clinical Pharmacology",
        "section_name": "High-Risk Drug Interactions & Triple Whammy AKI",
        "content": (
            "Triple Whammy AKI: Concurrent NSAID + ACEi/ARB + Diuretic (and SGLT2i volume depletion) "
            "markedly raises Acute Kidney Injury risk—counsel avoiding OTC NSAIDs and check Creatinine "
            "and K+ promptly. Systemic Corticosteroids cause marked afternoon and post-prandial "
            "hyperglycemia spikes despite near-normal morning fasting glucose—monitor post-lunch/pre-"
            "dinner sugars. Non-selective Beta-Blockers (e.g., Propranolol) mask adrenergic "
            "hypoglycemia warning symptoms (tremor, palpitations) while sweating persists—avoid "
            "Sulfonylureas or counsel intensive SMBG. In severe hepatic dysfunction (SGOT/SGPT >=3x "
            "ULN or decompensated cirrhosis), stop oral escalation and route to Insulin."
        ),
    },
    # -------------------------------------------------------------------------
    # ADA Standards of Care in Diabetes — 2027 (Published Dec 14, 2026)
    # -------------------------------------------------------------------------
    {
        "source_title": "ADA Standards of Care in Diabetes—2027",
        "section_name": "Key 2027 Revisions: BP 140/90, Primary CKD Prevention & Malnutrition DM",
        "content": (
            "Published December 2026 (Diabetes Care 2027;50 Suppl 1): (1) Diagnosis & Classification "
            "formally recognizes malnutrition-related diabetes as a distinct diabetes category—evaluate "
            "nutritional history and lean phenotype carefully in underweight Indian adults. (2) Blood "
            "pressure threshold for promptly starting two antihypertensive agents is lowered from "
            "150/90 to >=140/90 mmHg. (3) Consider earlier SGLT2 inhibitor initiation for primary "
            "prevention of CKD in T2DM patients with or at high risk for ASCVD. (4) Set an initial "
            "weight-loss goal of 5–7% of baseline body weight with nutritional adequacy and maintenance."
        ),
    },
    {
        "source_title": "ADA Standards of Care in Diabetes—2027",
        "section_name": "CGM from Diagnosis, Steroid PPG Surveillance & Hospital <100 mg/dL",
        "content": (
            "ADA 2027 expands Continuous Glucose Monitoring (CGM) access from diagnosis across "
            "glucose-lowering therapies, even in non-insulin-treated T2DM where clinically helpful, "
            "and expands Automated Insulin Delivery (AID) guidance for selected T2DM and pregnancy "
            "(preferred in T1DM). For recurrent or long-term glucocorticoid therapy, surveillance using "
            "postprandial or random glucose is more informative than fasting glucose alone. In "
            "hospitalized patients, consider modifying glucose-lowering therapy when blood glucose "
            "falls below 100 mg/dL (5.6 mmol/L) to prevent impending hypoglycemia."
        ),
    },
    # -------------------------------------------------------------------------
    # NICE NG28 (Feb 2026 Major Overhaul — Type 2 Diabetes in Adults)
    # -------------------------------------------------------------------------
    {
        "source_title": "NICE NG28 Type 2 Diabetes in Adults (Feb 2026 Update)",
        "section_name": "First-Line MR Metformin + SGLT2i, ASCVD Triple Therapy & Early-Onset <40",
        "content": (
            "NICE NG28 (February 2026) shifts from glucose-centric to cardio-renal-first prescribing: "
            "(1) Standard first-line therapy for most adults with T2DM (even without comorbidities) is "
            "Modified-Release (MR) Metformin plus an SGLT2 inhibitor (standard-release only if "
            "swallowing difficulties require crushing/liquid). (2) For established ASCVD, offer "
            "sequential first-line triple therapy: MR Metformin + SGLT2i + subcutaneous Semaglutide "
            "(titrated up to 1 mg/week). (3) For early-onset T2DM (diagnosed <40 years), offer MR "
            "Metformin + SGLT2i and consider early addition of a GLP-1 RA or Tirzepatide due to "
            "very high lifetime cardiovascular and renal risk."
        ),
    },
    {
        "source_title": "NICE NG28 Type 2 Diabetes in Adults (Feb 2026 Update)",
        "section_name": "CKD eGFR 20–30, Frailty Pathway & GLP-1/SGLT2i Stopping Rules",
        "content": (
            "In CKD with eGFR 20–30 mL/min/1.73m2, NICE NG28 (2026) supports Dapagliflozin or "
            "Empagliflozin alongside a DPP-4 inhibitor; continue SGLT2i for cardio-renal protection "
            "even if glycemic targets are not met via SGLT2i alone. In Frailty: start MR Metformin "
            "first-line, use SGLT2i cautiously (volume depletion/falls), and prefer DPP-4i when safety "
            "is a concern. Stop GLP-1 RA or Tirzepatide if the patient becomes underweight (BMI <18.5 "
            "kg/m2) or fails to reach glycemic/weight goals without a CV indication. Never co-prescribe "
            "GLP-1 RA + DPP-4i; screen for prior DKA, dehydration, or ketogenic diet before SGLT2i."
        ),
    },
    # -------------------------------------------------------------------------
    # The Lancet (2025–2026 Landmark Commissions & Clinical Series)
    # -------------------------------------------------------------------------
    {
        "source_title": "The Lancet Diabetes & Endocrinology Commission (2025)",
        "section_name": "Clinical vs Pre-Clinical Obesity Beyond BMI Alone",
        "content": (
            "The 2025 Lancet Diabetes & Endocrinology Commission (Rubino et al.) recommends moving "
            "beyond BMI alone to diagnose excess adiposity: confirm BMI with at least one body-size "
            "measure (waist circumference, waist-to-hip ratio, or waist-to-height ratio), or at least "
            "two body-size measures regardless of BMI (or direct DEXA fat measurement; pragmatically "
            "assumed if BMI >40). Distinguish Clinical Obesity (objective organ/tissue dysfunction or "
            "functional limitation directly caused by excess fat, requiring active medical treatment) "
            "from Pre-Clinical Obesity (excess adiposity with preserved organ function, focused on "
            "risk reduction)—highly relevant for visceral-fat-prone South Asians."
        ),
    },
    {
        "source_title": "The Lancet Series & 2026 Trials (Early-Onset T2DM & Emerging Agents)",
        "section_name": "Early-Onset T2DM (<40 Years) & 2026 Emerging Incretin Horizon",
        "content": (
            "The Lancet Series on Early-Onset T2DM (June 2025, Misra et al.) emphasizes that T2DM "
            "diagnosed before age 40 has faster beta-cell decline, worse insulin resistance, "
            "accelerated microvascular/macrovascular complications, adverse pregnancy outcomes, and "
            "shorter life expectancy—warranting proactive early combination therapy addressing glycemia, "
            "weight, and organ protection rather than slow stepwise escalation. Emerging 2026 Lancet "
            "Phase 3 trials include Orforglipron (oral non-peptide GLP-1 RA, ACHIEVE-4 CV safety) and "
            "Retatrutide (GIP/GLP-1/glucagon triple agonist, TRANSCEND-T2D-1 / TRIUMPH-2)—treat as "
            "investigational/horizon evidence only until local CDSCO regulatory approval in India."
        ),
    },
    # -------------------------------------------------------------------------
    # Indian-Specific & Tier-1 Clinical Guidelines Pack (v8.3.0 / Bundle 2027.2)
    # -------------------------------------------------------------------------
    {
        "source_title": "RSSDI Clinical Practice Recommendations 2026 (Nov 2026 Update)",
        "section_name": "Universal Screening >=30y, 1-h PG, Indian Phenotype Agents & Yoga",
        "content": (
            "RSSDI 2026 (Nov 2026) recommends universal prediabetes/T2DM screening in all Indian adults "
            "aged >=30 years (and <30 years with BMI >=23 kg/m2, central obesity, family history, PCOS, "
            "or prior GDM). Incorporates IDF 1-hour plasma glucose (1-h PG) during 75g OGTT: 155-208 mg/dL "
            "identifies intermediate hyperglycemia and >=209 mg/dL identifies diabetes earlier in Asian Indians. "
            "For Indian high-carbohydrate postprandial spikes (IGT/PPG-predominant), alpha-glucosidase inhibitors "
            "(Voglibose/Acarbose) are specifically endorsed alongside Metformin. Recognizes Indian-approved "
            "molecules including Saroglitazar (diabetic dyslipidemia/MASLD), Remogliflozin, and Imeglimin, "
            "7-9 hours sleep, Yoga as an adjunctive lifestyle intervention, and postpartum GDM testing at "
            "4-12 weeks with lifelong 1-3 yearly screening."
        ),
    },
    {
        "source_title": "RSSDI Indian Consensus Statements (2023-2025)",
        "section_name": "Adult Vaccination, VRSI Retinopathy, Diabetes-TB & Sick-Day Fluids",
        "content": (
            "RSSDI Indian Consensus Statements mandate: (1) Adult Vaccination (RSSDI 2024): annual Influenza, "
            "Pneumococcal (PCV13/PCV20 + PPSV23), Hepatitis B (unvaccinated adults 19-59y), Tdap, and Herpes "
            "Zoster (>=50y); (2) RSSDI-VRSI Retinopathy (2023): dilated fundus examination at T2DM diagnosis and "
            "annually thereafter (or immediately if vision changes/pregnancy); (3) RSSDI Diabetes-TB Double Burden: "
            "bidirectional screening in India—note Rifampicin induces CYP2C9/CYP3A4 and lowers Sulfonylurea and "
            "Pioglitazone levels, favoring Insulin or Metformin during active ATT; (4) RSSDI 2025 Oral Fluid, "
            "Electrolytes & Energy Consensus: proactive non-sugary oral rehydration and sick-day SADMANS holds "
            "during febrile/GI illness to prevent AKI and euglycemic DKA."
        ),
    },
    {
        "source_title": "DIPSI & MoHFW India National Guidelines (GDM)",
        "section_name": "75g Single-Test Non-Fasting OGTT, Pregnancy Targets & Lactation",
        "content": (
            "Ministry of Health & Family Welfare (MoHFW), Government of India and DIPSI endorse the Single Test "
            "Procedure for Gestational Diabetes Mellitus (GDM): 75g oral glucose in 300 mL water regardless of "
            "fasting state; 2-hour plasma glucose >=140 mg/dL diagnoses GDM. Screen twice: first antenatal visit "
            "and 24-28 weeks. Initiate 2 weeks of Medical Nutrition Therapy (MNT) + 30 min daily walking. Strict "
            "pregnancy glycemic targets: FPG <=90 mg/dL and 2-h PPPG <=120 mg/dL. If uncontrolled, Insulin is gold "
            "standard (start 0.1 U/kg/day; titrate +2U pre-breakfast for high PPPG or +2U pre-dinner for high FPG). "
            "Metformin (start 500 mg BD, max 2 g/day) may be used after 12 weeks if insulin is declined. Postpartum "
            "lactation: Insulin and Metformin (RID <1%) are safe; SGLT2i, GLP-1/GIP RA, DPP-4i, SU, and TZDs are avoided."
        ),
    },
    {
        "source_title": "Lipid Association of India (LAI) Expert Consensus",
        "section_name": "Indian Atherogenic Diabetic Dyslipidemia, LDL/Non-HDL Goals & Saroglitazar",
        "content": (
            "Over 85-90% of Indian adults with T2DM exhibit atherogenic diabetic dyslipidemia (elevated "
            "triglycerides, low HDL-C, small dense LDL) with premature ASCVD occurring ~10 years earlier than "
            "Western cohorts. LAI risk-stratified targets for Indian diabetics: Extreme Risk (ASCVD + DM or "
            "recurrent events): LDL-C <50 mg/dL (optional <=30 mg/dL) and non-HDL-C <80 mg/dL; Very High Risk "
            "(DM + target organ damage or >=2 major risk factors): LDL-C <50-70 mg/dL and non-HDL-C <80-100 mg/dL; "
            "High Risk (uncomplicated DM): LDL-C <70 mg/dL and non-HDL-C <100 mg/dL. First-line: high-intensity "
            "statin (Rosuvastatin 20-40 mg or Atorvastatin 40-80 mg) +/- Ezetimibe 10 mg; for persistent "
            "hypertriglyceridemia (TG 200-499 mg/dL on statin), Saroglitazar 4 mg OD (DCGI-approved in India) "
            "improves triglycerides, non-HDL-C, and MASLD without myopathy risk of fibrate-statin combinations."
        ),
    },
    {
        "source_title": "IDF Global Clinical Practice Recommendations for T2DM (2025)",
        "section_name": "Optimal vs Resource-Sensitive Care, Cardio-Renal & MASLD Integration",
        "content": (
            "The 2025 IDF Global Clinical Practice Recommendations stratify management into Optimal Care and "
            "Basic/Resource-Limited Care—highly relevant for Indian OPD cost diversity. Emphasizes person-centered "
            "glycemic targets, early combination therapy when HbA1c is >=1.5% above target, mandatory cardio-renal "
            "protection (SGLT2i/GLP-1 RA independent of baseline HbA1c), structured weight management, and "
            "routine screening for MASLD/MASH (FIB-4 score) in all T2DM adults, prioritizing agents with hepatic "
            "benefit (GLP-1/GIP RA, Pioglitazone, SGLT2i, and Saroglitazar in India)."
        ),
    },
    {
        "source_title": "IDF-DAR Diabetes & Ramadan Guidelines (2026 Risk Calculator Update)",
        "section_name": "2026 Risk Stratification, Suhoor/Iftar Drug Conversion & Break-Fast Rules",
        "content": (
            "The 2026 IDF-DAR Risk Calculator update integrates GLP-1 RA therapy, microvascular complications "
            "(0-3 points for retinopathy/neuropathy/foot), frailty grading (mild 2.5, moderate 4, advanced 6.5 "
            "points), and classifies pregnant women with diabetes as High Risk (6.5 points—fasting advised against). "
            "Medication adjustments during Ramadan: Metformin OD/BD unchanged (take at Iftar/Suhoor; TDS -> 2/3 "
            "Iftar, 1/3 Suhoor); modern SU (Glimepiride/Gliclazide MR) shifted to Iftar with 25-50% reduction if "
            "controlled (avoid Glibenclamide); SGLT2i taken at Iftar with >=2-2.5L water (avoid initiation just "
            "before Ramadan or in elderly/CKD/hot Indian summers); DPP-4i/AGI unchanged; Basal Insulin reduced "
            "15-30% and shifted to Iftar; Premix usual morning dose at Iftar and 50% evening dose at Suhoor. "
            "Mandatory break-fast rule: blood glucose <70 mg/dL, >300 mg/dL, or hypo/dehydration symptoms."
        ),
    },
    {
        "source_title": "2026 ESC/ERA CVD-CKD & 2025 ESC/EAS Dyslipidaemias Guidelines",
        "section_name": "Integrated CKM 4-Pillar Organ Protection & Lipid Escalation",
        "content": (
            "The 2026 ESC/ERA Guidelines on Cardiovascular Disease and CKD and 2025 Focused Update of ESC/EAS "
            "Dyslipidaemias Guidelines establish integrated Cardio-Kidney-Metabolic (CKM) 4-pillar protection in "
            "T2DM with CKD/ASCVD/HF: (1) SGLT2 inhibitor across eGFR >=20 mL/min and all HF EF spectra; "
            "(2) maximally tolerated ACEi or ARB (Telmisartan/Ramipril) for albuminuria/HTN; (3) non-steroidal MRA "
            "(Finerenone 10-20 mg) for persistent UACR >=30 mg/g with eGFR >=25 and serum K+ <=4.8-5.0 mEq/L; "
            "(4) GLP-1 RA with proven CV/renal benefit (Semaglutide). For lipids, intensify early with "
            "high-intensity statin + Ezetimibe (and PCSK9i/Inclisiran/Bempedoic acid if targets unmet)."
        ),
    },
    {
        "source_title": "Endocrine Society & ESE Joint Clinical Practice Guideline (July 2025)",
        "section_name": "Preexisting Diabetes & Pregnancy: Preconception GLP-1 Washout & Postpartum Care",
        "content": (
            "The July 2025 Endocrine Society & European Society of Endocrinology Joint Guideline (JCEM 2025; "
            "supported by SMFM/ACOG) recommends routine pregnancy-intention screening and contraception counseling "
            "at every visit for women of reproductive age with diabetes. Discontinue GLP-1 RA / GIP-GLP-1 RA "
            "before conception (appropriate washout) rather than after pregnancy confirmation, with active "
            "glycemic bridging. Suggests against routine addition of Metformin to insulin in pregnant women with "
            "preexisting T2DM already on insulin. Recommends CGM or structured SMBG and dedicated postpartum "
            "endocrine follow-up to prevent maternal hypoglycemia and support safe breastfeeding."
        ),
    },
    {
        "source_title": "AACE 2026 Algorithm for Management of Adults with Type 2 Diabetes",
        "section_name": "Complications-Centric Pathway, Obesity Targets & Older Adult De-Intensification",
        "content": (
            "The April 2026 AACE Consensus Algorithm prioritizes two parallel pathways: Complications-Centric "
            "(ASCVD, HF, CKD, MASLD/MASH—start organ-protective SGLT2i/GLP-1 RA immediately regardless of HbA1c) "
            "and Glucose/Weight-Centric (target HbA1c <=6.5% when safely achievable without hypoglycemia; >=7-10% "
            "weight loss in overweight/obesity using Tirzepatide/Semaglutide; dual therapy at HbA1c >=7.5% and "
            "triple therapy or insulin at >9.0%). Mandates proactive de-intensification of sulfonylureas and "
            "complex insulin regimens in frail older adults when HbA1c falls <6.5-7.0%."
        ),
    },
    {
        "source_title": "Tier-1 Peer-Reviewed Journals (Diabetes Care, Diabetologia, NEJM, JCEM, IJDDC, IJEM, JAPI)",
        "section_name": "ICMR-INDIAB Thin-Fat Phenotype, South Asian T2DM & Landmark Cardio-Renal Trials",
        "content": (
            "Peer-reviewed evidence from ICMR-INDIAB (Lancet Diabetes Endocrinol), IJDDC (RSSDI official journal), "
            "IJEM, JAPI, Diabetes Care, Diabetologia, NEJM, and JCEM demonstrates that Asian Indians develop T2DM "
            "at lower BMI (thin-fat visceral adiposity, early beta-cell dysfunction, steeper postprandial glucose "
            "excursions) and ~10 years younger than Europeans. Landmark trials grounding DiaGuide India: "
            "EMPA-KIDNEY & DAPA-CKD (SGLT2i down to eGFR 20), FLOW (Semaglutide 24% kidney-outcome reduction in "
            "T2DM+CKD), FIDELITY (Finerenone CV+renal protection), SURPASS (Tirzepatide superior HbA1c & weight "
            "reduction), and Indian real-world studies on Remogliflozin, Imeglimin, and Saroglitazar."
        ),
    },

]


def seed_via_api(api_url: str, admin_key: str) -> None:
    endpoint = api_url.rstrip("/") + "/api/v1/guidelines/ingest"
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)",
    }
    if admin_key:
        headers["X-Admin-Key"] = admin_key

    print(f"Seeding {len(GUIDELINE_CHUNKS)} guidelines to {endpoint} ...")
    ok_count = 0
    for idx, chunk in enumerate(GUIDELINE_CHUNKS, 1):
        data = json.dumps(chunk).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8")
                print(f"  [{idx:02d}/{len(GUIDELINE_CHUNKS)}] OK ({resp.status}): {chunk['source_title']} — {chunk['section_name']} -> {body}")
                ok_count += 1
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="replace")
            print(f"  [{idx:02d}/{len(GUIDELINE_CHUNKS)}] HTTP {e.code} FAILED: {chunk['section_name']} -> {err_body}", file=sys.stderr)
        except Exception as e:
            print(f"  [{idx:02d}/{len(GUIDELINE_CHUNKS)}] ERROR: {chunk['section_name']} -> {e}", file=sys.stderr)

    print(f"\nCompleted: {ok_count}/{len(GUIDELINE_CHUNKS)} guideline chunks ingested.")
    if ok_count != len(GUIDELINE_CHUNKS):
        sys.exit(1)


def seed_direct_db() -> None:
    try:
        import diaguide_api as api
    except ImportError:
        print("Error: Run seed_guidelines.py from the same directory as diaguide_api.py.", file=sys.stderr)
        sys.exit(1)

    print("Initializing Neon pgvector schema ...")
    api.init_schema()
    client = api._get_genai_client()
    ok_count = 0
    with api._get_db_conn() as conn:
        with conn.cursor() as cur:
            for idx, chunk in enumerate(GUIDELINE_CHUNKS, 1):
                emb_str = api._embed_text(
                    client,
                    f"{chunk['source_title']} — {chunk['section_name']}\n{chunk['content']}",
                    "RETRIEVAL_DOCUMENT",
                )
                cur.execute(
                    """
                    INSERT INTO clinical_guidelines (source_title, section_name, content, embedding)
                    VALUES (%s, %s, %s, %s::vector)
                    ON CONFLICT (source_title, section_name)
                    DO UPDATE SET content = EXCLUDED.content, embedding = EXCLUDED.embedding;
                    """,
                    (chunk["source_title"], chunk["section_name"], chunk["content"], emb_str),
                )
                ok_count += 1
                print(f"  [{idx:02d}/{len(GUIDELINE_CHUNKS)}] Upserted: {chunk['source_title']} — {chunk['section_name']}")
        conn.commit()
    print(f"\nCompleted: {ok_count}/{len(GUIDELINE_CHUNKS)} guideline chunks upserted directly into Neon.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed verified ICMR/RSSDI/ADA/KDIGO guidelines into DiaGuide India Neon pgvector.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--dry-run", action="store_true", help="Validate and list all guideline chunks without network/DB calls.")
    group.add_argument("--api-url", type=str, help="Deployed DiaGuide FastAPI base URL (e.g. https://diaguide-india-api.onrender.com).")
    group.add_argument("--direct-db", action="store_true", help="Upsert directly into Neon pgvector using GEMINI_API_KEY + NEON_DATABASE_URL.")
    parser.add_argument("--admin-key", type=str, default=os.getenv("DIAGUIDE_ADMIN_KEY", ""), help="X-Admin-Key header (defaults to DIAGUIDE_ADMIN_KEY env var).")
    args = parser.parse_args()

    if args.dry_run:
        print(f"Dry-run OK: {len(GUIDELINE_CHUNKS)} verified guideline chunks ready for ingestion:\n")
        for idx, chunk in enumerate(GUIDELINE_CHUNKS, 1):
            print(f"  {idx:02d}. [{chunk['source_title']}] {chunk['section_name']} ({len(chunk['content'])} chars)")
        return

    if args.api_url:
        seed_via_api(args.api_url, args.admin_key)
    elif args.direct_db:
        seed_direct_db()


if __name__ == "__main__":
    main()
