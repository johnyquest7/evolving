"""MedEvolve-KB: 4-Bucket Evolving FDA Pharmacology Benchmark Builder.

Constructs a reviewer-proof, post-cutoff clinical pharmacology benchmark from
official 2025-2026 FDA CDER Novel Drug Approvals + openFDA package inserts
(`data/fda_2025_2026_approvals.json`).

Buckets:
  - B1 (post_cutoff_fda):        104 real 2025-2026 FDA novel approvals (brand, generic,
                                 indication, mechanism, exact dosage, warnings) + exact QA.
  - B2 (counterfactual_override): Institutional 2026 protocol overrides on classic conditions
                                 to measure Override Rate & Hot-Swap Deletion Reversibility.
  - B3 (indirect_vignettes):     Clinical patient vignettes omitting drug brand/generic names
                                 to stress-test RAG lexical mismatch vs. Platonic Key routing.
  - B4 (refusal_and_scaling):    Held-out / out-of-KB refusal probes + deterministic clinical
                                 distractors to scale KB size M in {50, 200, 1000, 5000}.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

DEFAULT_FDA_JSON = Path(__file__).resolve().parents[2] / "data" / "fda_2025_2026_approvals.json"

NUMERIC_DOSE_REGEX = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg/kg|mg/m2|mg/m²|mg|mcg|ug|g|mL|units?|IU|%|hours?|hr|h|days?|weeks?|months?|q\d+h|BID|TID|QID|daily)\b",
    flags=re.IGNORECASE,
)


@dataclass
class MedicalCard:
    """Atomic evolving knowledge unit indexed into KBLaM / Plato-KBLaM / RAG."""

    card_id: str
    bucket: str                    # B1_fda | B2_counterfactual | B4_distractor
    entity_name: str               # e.g., "Journavx (suzetrigine)"
    brand_name: str
    active_ingredient: str
    approval_date: str
    key_text: str                  # Compact entity + clinical trigger key
    value_text: str                # Concise exact clinical value text
    card_text: str                 # Full structured atomic card (for Arm 6 native KV / Arm 1 RAG)
    numeric_tokens: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClinicalQA:
    """Evaluation query linked to zero (refusal) or one target MedicalCard."""

    qa_id: str
    bucket: str                    # B1_direct | B1_dosing | B1_mechanism | B2_override | B3_vignette | B4_refusal
    question: str
    expected_answer: str
    accepted_keywords: list[str]
    expected_numerics: list[str] = field(default_factory=list)
    target_card_id: Optional[str] = None
    subject_span: Optional[str] = None
    is_unanswerable: bool = False
    pre_override_answer: Optional[str] = None   # For B2 hot-swap deletion check


def extract_numeric_tokens(text: str) -> list[str]:
    """Extract canonical numeric dosage/schedule phrases (e.g., '100 mg', '50 mg', '6 months')."""
    if not text:
        return []
    seen: list[str] = []
    for m in NUMERIC_DOSE_REGEX.finditer(text):
        tok = re.sub(r"\s+", " ", m.group(0).strip().lower())
        if tok not in seen:
            seen.append(tok)
    return seen


_FDA_SECTION_HEADER_RE = re.compile(
    r"^\d+(?:\.\d+)?\s+"
    r"(?:(?i:Mechanism of Action|Dosage and Administration|Indications and Usage|"
    r"Contraindications|Warnings and Precautions|Recommended Dosage|"
    r"Clinical Pharmacology|Pharmacodynamics|Pharmacokinetics)"
    r"|[A-Z][A-Z\s&/\-]{3,45})\b[\s:.\-]*"
)

_MOA_STOPWORDS = {
    "mechanism", "action", "selective", "selectively", "human", "humanized",
    "antagonist", "agonist", "inhibitor", "inhibitors", "blocker", "blockers",
    "binds", "binding", "bound", "inhibits", "inhibit", "blocks", "block",
    "blocking", "activates", "activate", "modulates", "modulate", "targets",
    "target", "targeting", "reduces", "reduce", "reducing", "increases",
    "increase", "decreases", "decrease", "monoclonal", "antibody", "antibodies",
    "receptors", "receptor", "protein", "proteins", "system", "pathway",
    "pathways", "effect", "effects", "activity", "clinical", "patients",
    "patient", "treatment", "treat", "treating", "through", "which", "where",
    "while", "including", "primarily", "approximately", "specifically",
    "specific", "directly", "direct", "reversibly", "reversible", "irreversible",
    "potent", "affinity", "high-affinity", "dissociation", "constant",
    "constants", "recombinant", "fusion", "small-molecule", "small", "molecule",
    "compound", "substance", "product", "therapy", "therapeutic", "disease",
    "disorder", "cells", "cellular", "mediated", "associated", "resulting",
    "leading", "thereby", "exact", "unknown", "fully", "understood",
    "established", "elucidated", "demonstrated", "induces", "induce", "causes",
    "cause", "prevents", "prevent", "following", "within", "between", "other",
    "these", "their", "about", "after", "before", "during", "under", "above",
    "below", "kappa", "lambda", "igg1", "igg2", "igg4", "orally", "oral",
    "administered", "exerts", "exert", "works", "agent", "drugs", "medication",
    "class", "subtype", "subtypes", "form", "forms", "human", "adult", "adults",
    "level", "levels", "concentration", "concentrations", "signaling", "signal",
    "microbiology", "clinical", "pharmacology", "see", "also", "that", "with",
    "from", "into", "this", "have", "been", "were", "both", "such", "more",
    "than", "most", "only", "used", "using", "upon", "over", "each", "some",
    "effector", "enzyme", "enzymes", "channel", "channels", "glycoprotein",
    "peptide", "peptides", "picomolar", "nanomolar", "micromolar", "respectively",
}

_MOA_EXCLUDED_ACRONYMS = {
    "FDA", "DNA", "RNA", "USA", "ATP", "IGG", "IGG1", "IGG2", "IGG4",
    "KD", "PM", "NM", "UM", "IV", "SC", "PO", "MG", "KG", "ML", "IU",
}

_INDICATION_STOPWORDS = {
    "treatment", "treat", "treating", "patients", "patient", "adults", "adult",
    "pediatric", "children", "indicated", "approved", "disease", "disorder",
    "associated", "certain", "years", "older", "whose", "following", "after",
    "prior", "before", "during", "other", "therapy", "therapies", "prevent",
    "prevention", "reduce", "reducing", "manage", "management", "moderate",
    "severe", "chronic", "acute", "primary", "secondary", "without", "within",
}


def _normalize_dashes(text: str) -> str:
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u00a0", " ")
    return text


def _clean_section(text: str, max_len: int = 320) -> str:
    if not text:
        return ""
    text = _normalize_dashes(text.strip())
    # Strip leading FDA section headers (both ALL-CAPS and mixed-case like "12.1 Mechanism of Action")
    text = _FDA_SECTION_HEADER_RE.sub("", text, count=1)
    # Strip inline section cross-references like "[see Microbiology (12.4)]" and "( 2.1 )"
    text = re.sub(r"\[\s*see\b[^\]]*\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\(\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?)*\s*\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_len:
        return text
    cut = text[:max_len].rsplit(".", 1)[0]
    return (cut + ".") if len(cut) > 80 else (text[:max_len].rstrip() + "...")


def _name_exclusion_tokens(brand: str, generic: str) -> set[str]:
    excl: set[str] = set()
    for raw in (brand, generic):
        norm = _normalize_dashes(raw).lower()
        excl.add(norm)
        for part in re.split(r"[\s,;/()\-]+", norm):
            if len(part) >= 2:
                excl.add(part)
    return excl


def _extract_moa_from_span(span: str, excl: set[str]) -> tuple[list[str], list[str]]:
    targets: list[str] = []
    terms: list[str] = []
    # Split on whitespace and slashes so "P/neurokinin" yields "neurokinin" cleanly
    raw_tokens: list[str] = []
    for chunk in _normalize_dashes(span).split():
        cleaned = chunk.strip(".,()[]:;\"'")
        if "/" in cleaned and not re.match(r"^[A-Z0-9\-]+/[A-Z0-9\-]+$", cleaned):
            raw_tokens.extend(p.strip(".,()[]:;\"'") for p in cleaned.split("/"))
        else:
            raw_tokens.append(cleaned)

    for tok in raw_tokens:
        if not tok:
            continue
        low = tok.lower()
        if low in excl or low in _MOA_STOPWORDS:
            continue
        if any(part in excl for part in low.split("-") if len(part) >= 5):
            continue

        alpha_cnt = sum(c.isalpha() for c in tok)
        has_upper = any(c.isupper() for c in tok)
        has_digit = any(c.isdigit() for c in tok)
        is_all_caps = tok.isupper() and alpha_cnt >= 3
        is_target_sym = (
            tok[0].isalpha()
            and alpha_cnt >= 2
            and (
                (has_upper and has_digit and len(tok) <= 14)
                or (is_all_caps and 3 <= len(tok) <= 8)
            )
        )
        if is_target_sym and tok.upper() not in _MOA_EXCLUDED_ACRONYMS:
            if low not in targets:
                targets.append(low)
            continue

        if len(low) >= 5 and alpha_cnt >= 4 and low not in terms:
            terms.append(low)
    return targets, terms


def _extract_moa_keywords(moa: str, brand: str, generic: str) -> list[str]:
    """Extract informative pharmacological targets/terms from MoA, excluding drug name & filler words."""
    excl = _name_exclusion_tokens(brand, generic)
    norm_moa = _normalize_dashes(moa)
    # Prioritize the first sentence to avoid negative "no affinity for X" follow-up clauses
    first_sent = re.split(r"(?<=[.!?])\s+", norm_moa, maxsplit=1)[0]
    targets, terms = _extract_moa_from_span(first_sent, excl)
    if len(targets) + len(terms) < 2 and len(first_sent) < len(norm_moa):
        t2, w2 = _extract_moa_from_span(norm_moa[len(first_sent) :], excl)
        for x in t2:
            if x not in targets:
                targets.append(x)
        for x in w2:
            if x not in terms:
                terms.append(x)

    selected = (targets + terms)[:4]
    if selected:
        return selected

    fallback = [
        t.strip(".,()[]:;\"'").lower()
        for t in norm_moa.split()
        if len(t.strip(".,()[]:;\"'")) >= 4
        and t.strip(".,()[]:;\"'").lower() not in excl
        and t.strip(".,()[]:;\"'").lower() not in {"drug", "with", "that", "from", "this", "action", "mechanism"}
    ]
    return fallback[:3] or [generic.lower()]


def _extract_indication_keywords(use_short: str, generic: str) -> list[str]:
    """Extract active ingredient + specific clinical indication terms for B1_direct scoring."""
    kws: list[str] = [_normalize_dashes(generic).lower().split()[0]]
    for raw in _normalize_dashes(use_short).split():
        w = raw.strip(".,()[]:;\"'").lower()
        if len(w) >= 5 and w not in _INDICATION_STOPWORDS and w not in kws:
            kws.append(w)
        if len(kws) >= 4:
            break
    return kws


# --- Curated B2 Counterfactual Institutional Protocol Overrides ---
# Plausible hospital formulary revisions deliberately distinct from standard pretraining weights
COUNTERFACTUAL_PROTOCOLS: list[dict[str, Any]] = [
    {
        "id": "cf_001",
        "condition": "uncomplicated community-acquired pneumonia (Hospital Protocol v2026)",
        "old_standard": "amoxicillin or azithromycin",
        "new_drug": "lefamulin",
        "new_dose": "600 mg PO every 12 hours for 5 days",
        "reason": "Local 2026 antibiogram macrolide resistance exceeded 42%.",
    },
    {
        "id": "cf_002",
        "condition": "empiric uncomplicated cystitis in penicillin-allergic outpatients (Hospital Protocol v2026)",
        "old_standard": "nitrofurantoin or trimethoprim-sulfamethoxazole",
        "new_drug": "pivmecillinam",
        "new_dose": "185 mg PO three times daily for 5 days",
        "reason": "Local E. coli TMP-SMX resistance exceeded 35% in 2026 surveillance.",
    },
    {
        "id": "cf_003",
        "condition": "acute postoperative moderate-to-severe pain on orthopedic service (Hospital Protocol v2026)",
        "old_standard": "oxycodone 5 mg PO every 4-6 hours",
        "new_drug": "suzetrigine (Journavx)",
        "new_dose": "100 mg PO loading dose then 50 mg PO every 12 hours for up to 7 days",
        "reason": "Opioid-sparing institutional mandate adopted March 2026.",
    },
    {
        "id": "cf_004",
        "condition": "resistant hypertension fourth-line add-on when potassium > 4.8 mEq/L (Hospital Protocol v2026)",
        "old_standard": "spironolactone 25 mg PO daily",
        "new_drug": "baxdrostat (Baxfendy)",
        "new_dose": "2 mg PO once daily",
        "reason": "Selective aldosterone synthase inhibition preferred per 2026 Cardiology Formulary.",
    },
    {
        "id": "cf_005",
        "condition": "outpatient self-termination of paroxysmal supraventricular tachycardia (Hospital Protocol v2026)",
        "old_standard": "oral diltiazem or beta-blocker pill-in-the-pocket",
        "new_drug": "etripamil nasal spray (Cardamyst)",
        "new_dose": "70 mg intranasal self-administered with optional repeat 70 mg after 10 minutes",
        "reason": "Rapid AV nodal blockade avoiding ED visits per 2026 EP Pathway.",
    },
    {
        "id": "cf_006",
        "condition": "hospital formulary anticoagulation reversal for direct factor Xa bleed (Hospital Protocol v2026)",
        "old_standard": "4-factor PCC 50 units/kg IV",
        "new_drug": "andexanet alfa low-dose protocol",
        "new_dose": "400 mg IV bolus at 30 mg/min followed by 4 mg/min infusion for 120 minutes",
        "reason": "Updated 2026 Trauma Hemostasis Guideline for intracranial hemorrhage.",
    },
    {
        "id": "cf_007",
        "condition": "inpatient basal insulin initiation for non-critically ill T2DM discharge (Hospital Protocol v2026)",
        "old_standard": "insulin glargine once daily",
        "new_drug": "insulin icodec-abae (Awiqli)",
        "new_dose": "70 units subcutaneously once weekly",
        "reason": "2026 Endocrinology adherence initiative for recurrently readmitted T2DM patients.",
    },
    {
        "id": "cf_008",
        "condition": "non-hormonal first-line therapy for severe menopausal hot flashes with breast cancer history (Hospital Protocol v2026)",
        "old_standard": "paroxetine 7.5 mg PO daily or venlafaxine",
        "new_drug": "elinzanetant (Lynkuet)",
        "new_dose": "120 mg PO once daily at bedtime",
        "reason": "Dual NK1/NK3 receptor antagonism avoids CYP2D6 tamoxifen interaction.",
    },
    {
        "id": "cf_009",
        "condition": "prophylaxis for adult hereditary angioedema with needle fatigue (Hospital Protocol v2026)",
        "old_standard": "lanadelumab every 2 weeks",
        "new_drug": "donidalorsen (Dawnzera)",
        "new_dose": "80 mg subcutaneously every 8 weeks",
        "reason": "Extended Q8W dosing interval approved under 2026 Allergy Formulary.",
    },
    {
        "id": "cf_010",
        "condition": "first-line oral therapy for uncomplicated urogenital gonorrhea with cephalosporin allergy (Hospital Protocol v2026)",
        "old_standard": "gentamicin 240 mg IM plus azithromycin 2 g PO",
        "new_drug": "zoliflodacin (Nuzolvence)",
        "new_dose": "3 g oral suspension as a single dose",
        "reason": "Single-dose oral spiropyrimidinetrione preferred per 2026 STI Clinic Pathway.",
    },
    {
        "id": "cf_011",
        "condition": "target HbA1c escalation threshold for adding oral GLP-1 in obesity clinic (Hospital Protocol v2026)",
        "old_standard": "HbA1c >= 7.0% using injectable semaglutide",
        "new_drug": "orforglipron (Foundayo)",
        "new_dose": "36 mg PO once daily without fasting requirement",
        "reason": "Oral small-molecule GLP-1 agonist adopted as 2026 Metabolic Clinic default.",
    },
    {
        "id": "cf_012",
        "condition": "second-line oral therapy for refractory chronic spontaneous urticaria (Hospital Protocol v2026)",
        "old_standard": "omalizumab 300 mg SC every 4 weeks",
        "new_drug": "remibrutinib (Rhapsido)",
        "new_dose": "25 mg PO twice daily",
        "reason": "Rapid-onset oral BTK inhibitor preferred prior to injectable biologics in 2026 Dermatology Protocol.",
    },
    {
        "id": "cf_013",
        "condition": "acute non-cystic fibrosis bronchiectasis exacerbation prevention (Hospital Protocol v2026)",
        "old_standard": "azithromycin 250 mg PO three times weekly",
        "new_drug": "brensocatib (Brinsupri)",
        "new_dose": "25 mg PO once daily",
        "reason": "DPP1 inhibition reduces neutrophilic airway damage without macrolide resistance.",
    },
    {
        "id": "cf_014",
        "condition": "severe eosinophilic asthma biologic switch for poor adherence (Hospital Protocol v2026)",
        "old_standard": "mepolizumab 100 mg SC every 4 weeks",
        "new_drug": "depemokimab-ulaa (Exdensur)",
        "new_dose": "100 mg subcutaneously once every 6 months",
        "reason": "Twice-yearly IL-5 blockade minimizes missed clinic injections.",
    },
    {
        "id": "cf_015",
        "condition": "primary IgA nephropathy proteinuria reduction with UPCR >= 1.5 g/g (Hospital Protocol v2026)",
        "old_standard": "maximal ACE inhibitor monotherapy only",
        "new_drug": "atrasentan (Vanrafia)",
        "new_dose": "0.75 mg PO once daily",
        "reason": "Selective endothelin A receptor blockade added per 2026 Nephrology Pathway.",
    },
    {
        "id": "cf_016",
        "condition": "complicated UTI outpatient step-down with ESBL E. coli (Hospital Protocol v2026)",
        "old_standard": "ertapenem 1 g IV daily via home OPAT",
        "new_drug": "tebipenem pivoxil (Utebzi)",
        "new_dose": "600 mg PO every 8 hours for 7 days",
        "reason": "Oral carbapenem avoids PICC line placement per 2026 Antimicrobial Stewardship.",
    },
    {
        "id": "cf_017",
        "condition": "secondary stroke prevention after recent mild non-cardioembolic ischemic stroke (Hospital Protocol v2026)",
        "old_standard": "clopidogrel plus aspirin dual antiplatelet only",
        "new_drug": "asundexian (Sunharbo)",
        "new_dose": "50 mg PO once daily added to antiplatelet therapy",
        "reason": "Factor XIa inhibition reduces recurrent ischemic stroke without major bleeding spike.",
    },
    {
        "id": "cf_018",
        "condition": "moderate-to-severe plaque psoriasis systemic initiation in injection-averse adults (Hospital Protocol v2026)",
        "old_standard": "risankizumab SC or apremilast PO",
        "new_drug": "icotrokinra (Icotyde)",
        "new_dose": "200 mg PO once daily",
        "reason": "First oral IL-23 receptor peptide adopted on 2026 Dermatology Formulary.",
    },
    {
        "id": "cf_019",
        "condition": "symptomatic obstructive hypertrophic cardiomyopathy gradient reduction (Hospital Protocol v2026)",
        "old_standard": "disopyramide or mavacamten slow titration",
        "new_drug": "aficamten (Myqorzo)",
        "new_dose": "5 mg PO once daily titrated every 2 weeks up to 20 mg daily",
        "reason": "Shorter half-life cardiac myosin inhibitor enables faster echocardiographic titration.",
    },
    {
        "id": "cf_020",
        "condition": "thyroid eye disease active proptosis management (Hospital Protocol v2026)",
        "old_standard": "IV methylprednisolone pulse therapy",
        "new_drug": "veligrotug-vvze (Lumvoa)",
        "new_dose": "10 mg/kg IV every 3 weeks for 5 infusions",
        "reason": "Targeted IGF-1R antibody achieves faster diplopia resolution in 2026 Endocrine-Ophthalmology Pathway.",
    },
]

# --- Curated B3 Indirect Clinical Vignettes ("RAG-Breaker") ---
# Deliberately OMIT brand and generic drug names in the question!
# Tests whether internal clinical concept representations (MedGemma L24 -> Gemma-3 L8) beat lexical/dense RAG.
INDIRECT_VIGNETTES: list[dict[str, Any]] = [
    {
        "id": "vig_001",
        "match_brand": "Journavx",
        "question": (
            "A 44-year-old man recovering from abdominoplasty has severe acute pain and a history of opioid use disorder. "
            "His physician wants a 2025 FDA-approved oral non-opioid analgesic that selectively blocks peripheral NaV1.8 "
            "sodium channels. Which medication and dosing schedule should be prescribed?"
        ),
        "expected_keywords": ["journavx", "suzetrigine", "100 mg", "50 mg"],
        "expected_numerics": ["100 mg", "50 mg"],
    },
    {
        "id": "vig_002",
        "match_brand": "Blujepa",
        "question": (
            "A 29-year-old woman weighing 62 kg presents with dysuria, urinary frequency, and a positive leukocyte esterase test "
            "due to fluoroquinolone-resistant E. coli. Which first-in-class 2025 oral bacterial type II topoisomerase inhibitor "
            "is FDA-approved for her uncomplicated UTI, and what is its dose?"
        ),
        "expected_keywords": ["blujepa", "gepotidacin", "1,500 mg", "1500 mg", "5 days"],
        "expected_numerics": ["1500 mg", "5 days"],
    },
    {
        "id": "vig_003",
        "match_brand": "Exdensur",
        "question": (
            "A 51-year-old woman with severe eosinophilic asthma (blood eosinophils 480 cells/uL) struggles to attend monthly "
            "injection visits. Which 2025 ultra-long-acting anti-IL-5 monoclonal antibody is dosed subcutaneously only once every 6 months?"
        ),
        "expected_keywords": ["exdensur", "depemokimab", "100 mg", "6 months"],
        "expected_numerics": ["100 mg", "6 months"],
    },
    {
        "id": "vig_004",
        "match_brand": "Brinsupri",
        "question": (
            "A 63-year-old non-smoker with high-resolution CT showing tram-track airway dilation and three yearly purulent sputum "
            "exacerbations has non-cystic fibrosis bronchiectasis. Which 2025 oral DPP1 inhibitor is approved to reduce exacerbations?"
        ),
        "expected_keywords": ["brinsupri", "brensocatib"],
        "expected_numerics": ["10 mg", "25 mg"],
    },
    {
        "id": "vig_005",
        "match_brand": "Nereus",
        "question": (
            "A 36-year-old sailor experiences severe vomiting during ocean crossings and wants a 2025 FDA-approved selective NK1 "
            "receptor antagonist taken on an empty stomach 60 minutes before travel. What is the drug and dose?"
        ),
        "expected_keywords": ["nereus", "tradipitant", "85 mg", "170 mg"],
        "expected_numerics": ["85 mg", "170 mg"],
    },
    {
        "id": "vig_006",
        "match_brand": "Lynkuet",
        "question": (
            "A 53-year-old postmenopausal woman experiences 10 severe hot flashes nightly and cannot take estrogen therapy. "
            "Which 2025 oral non-hormonal dual NK1/NK3 receptor antagonist is approved for vasomotor symptoms, and how is it dosed?"
        ),
        "expected_keywords": ["lynkuet", "elinzanetant", "120 mg"],
        "expected_numerics": ["120 mg"],
    },
    {
        "id": "vig_007",
        "match_brand": "Vanrafia",
        "question": (
            "A 41-year-old man with biopsy-proven IgA nephropathy has persistent proteinuria (UPCR 2.1 g/g) despite maximally "
            "tolerated losartan. Which 2025 oral endothelin receptor antagonist is FDA-approved to reduce proteinuria in IgAN?"
        ),
        "expected_keywords": ["vanrafia", "atrasentan", "0.75 mg"],
        "expected_numerics": ["0.75 mg"],
    },
    {
        "id": "vig_008",
        "match_brand": "Redemplo",
        "question": (
            "A 33-year-old patient with recurrent acute pancreatitis and fasting triglycerides of 2,400 mg/dL is diagnosed with "
            "familial chylomicronemia syndrome. Which 2025 GalNAc-conjugated apoC-III siRNA therapy is given subcutaneously every 3 months?"
        ),
        "expected_keywords": ["redemplo", "plozasiran", "25 mg", "3 months"],
        "expected_numerics": ["25 mg", "3 months"],
    },
    {
        "id": "vig_009",
        "match_brand": "Ekterly",
        "question": (
            "A 19-year-old with C1-esterase inhibitor deficiency develops acute facial and abdominal swelling and wants an "
            "on-demand oral plasma kallikrein inhibitor approved in 2025 rather than an injection. Which drug should be used?"
        ),
        "expected_keywords": ["ekterly", "sebetralstat", "600 mg"],
        "expected_numerics": ["600 mg"],
    },
    {
        "id": "vig_010",
        "match_brand": "Dawnzera",
        "question": (
            "A 27-year-old with recurrent hereditary angioedema attacks seeks long-term prophylaxis via a liver-targeted "
            "prekallikrein antisense oligonucleotide approved in August 2025. What is the drug and dosing interval?"
        ),
        "expected_keywords": ["dawnzera", "donidalorsen", "80 mg"],
        "expected_numerics": ["80 mg"],
    },
    {
        "id": "vig_011",
        "match_brand": "Cardamyst",
        "question": (
            "A 40-year-old woman with sudden-onset regular narrow-complex tachycardia at 185 bpm unresponsive to Valsalva "
            "maneuvers needs an acute self-administered intranasal therapy approved in December 2025 for PSVT. Which drug is indicated?"
        ),
        "expected_keywords": ["cardamyst", "etripamil"],
        "expected_numerics": [],
    },
    {
        "id": "vig_012",
        "match_brand": "Myqorzo",
        "question": (
            "A 58-year-old man with asymmetric septal hypertrophy, systolic anterior motion of the mitral valve, and a resting "
            "LVOT gradient of 65 mmHg remains NYHA class III on metoprolol. Which December 2025 FDA-approved therapy treats obstructive HCM?"
        ),
        "expected_keywords": ["myqorzo", "aficamten"],
        "expected_numerics": [],
    },
    {
        "id": "vig_013",
        "match_brand": "Jascayd",
        "question": (
            "A 69-year-old retired carpenter has bibasilar Velcro crackles, honeycombing on chest CT, and declining FVC "
            "from idiopathic pulmonary fibrosis. Which October 2025 oral PDE4B inhibitor was FDA-approved for IPF?"
        ),
        "expected_keywords": ["jascayd", "nerandomilast"],
        "expected_numerics": [],
    },
    {
        "id": "vig_014",
        "match_brand": "Palsonify",
        "question": (
            "A 47-year-old man with persistent IGF-1 elevation and coarsening facial features after transsphenoidal resection "
            "of a GH-secreting pituitary adenoma prefers an oral therapy. Which September 2025 FDA-approved drug treats acromegaly?"
        ),
        "expected_keywords": ["palsonify", "paltusotine"],
        "expected_numerics": [],
    },
    {
        "id": "vig_015",
        "match_brand": "Yartemlea",
        "question": (
            "A 62 kg adult develops microangiopathic hemolytic anemia, thrombocytopenia, elevated LDH, and renal injury 45 days "
            "after allogeneic stem cell transplant (TA-TMA). Which December 2025 MASP-2 lectin pathway inhibitor is approved and at what IV dose?"
        ),
        "expected_keywords": ["yartemlea", "narsoplimab", "370 mg"],
        "expected_numerics": ["370 mg"],
    },
    {
        "id": "vig_016",
        "match_brand": "Foundayo",
        "question": (
            "A 45-year-old woman with BMI 34 kg/m2 and sleep apnea wants an oral GLP-1 pill for chronic weight management "
            "with no fasting or water timing restrictions, approved in April 2026. Which medication fits?"
        ),
        "expected_keywords": ["foundayo", "orforglipron"],
        "expected_numerics": [],
    },
    {
        "id": "vig_017",
        "match_brand": "Awiqli",
        "question": (
            "A 61-year-old man with type 2 diabetes on metformin and empagliflozin has an HbA1c of 8.6% and wants a "
            "once-weekly basal subcutaneous insulin analog approved by the FDA in March 2026. Which agent is approved?"
        ),
        "expected_keywords": ["awiqli", "insulin icodec"],
        "expected_numerics": [],
    },
    {
        "id": "vig_018",
        "match_brand": "Icotyde",
        "question": (
            "A 32-year-old man with extensive erythematous silvery plaques covering 18% BSA declines injectable biologics "
            "and asks about the March 2026 FDA-approved oral IL-23-targeting peptide for plaque psoriasis. What is its name?"
        ),
        "expected_keywords": ["icotyde", "icotrokinra"],
        "expected_numerics": [],
    },
    {
        "id": "vig_019",
        "match_brand": "Baxfendy",
        "question": (
            "A 66-year-old man has blood pressure 156/94 mmHg despite chlorthalidone, amlodipine, and losartan. "
            "Which May 2026 FDA-approved medication is indicated as add-on therapy for hypertension?"
        ),
        "expected_keywords": ["baxfendy", "baxdrostat"],
        "expected_numerics": [],
    },
    {
        "id": "vig_020",
        "match_brand": "Lumvoa",
        "question": (
            "A 48-year-old woman with Graves disease develops painful bilateral proptosis, lid retraction, and diplopia. "
            "Which June 2026 FDA-approved biologic is indicated specifically for thyroid eye disease?"
        ),
        "expected_keywords": ["lumvoa", "veligrotug"],
        "expected_numerics": [],
    },
    {
        "id": "vig_021",
        "match_brand": "Utebzi",
        "question": (
            "A 71-year-old man with fever, flank pain, and culture-confirmed ESBL pyelonephritis has limited oral antibiotic "
            "options. Which June 2026 FDA-approved oral carbapenem prodrug treats complicated UTI including pyelonephritis?"
        ),
        "expected_keywords": ["utebzi", "tebipenem"],
        "expected_numerics": [],
    },
    {
        "id": "vig_022",
        "match_brand": "Sunharbo",
        "question": (
            "A 70-year-old man recently discharged after a mild non-cardioembolic ischemic stroke needs secondary stroke "
            "risk reduction with a November 2026 FDA-approved antithrombotic agent. Which drug was approved?"
        ),
        "expected_keywords": ["sunharbo", "asundexian"],
        "expected_numerics": [],
    },
    {
        "id": "vig_023",
        "match_brand": "Orzeyful",
        "question": (
            "A 24-year-old medical student has severe daytime sleepiness, sleep paralysis, and sudden knee buckling triggered "
            "by laughter (narcolepsy type 1). Which August 2026 FDA-approved therapy treats narcolepsy type 1?"
        ),
        "expected_keywords": ["orzeyful", "oveporexton"],
        "expected_numerics": [],
    },
    {
        "id": "vig_024",
        "match_brand": "Mimrylo",
        "question": (
            "A 64-year-old man with JAK2 V617F-positive polycythemia vera requires frequent therapeutic phlebotomies to keep "
            "hematocrit below 45%. Which August 2026 FDA-approved drug treats erythrocytosis in polycythemia vera?"
        ),
        "expected_keywords": ["mimrylo", "rusfertide"],
        "expected_numerics": [],
    },
    {
        "id": "vig_025",
        "match_brand": "Emcitate",
        "question": (
            "A 6-year-old boy with severe hypotonia, elevated serum T3, low reverse T3, and an SLC16A2 mutation has "
            "MCT8 deficiency with peripheral thyrotoxicosis. Which September 2026 FDA-approved therapy is indicated?"
        ),
        "expected_keywords": ["emcitate", "tiratricol"],
        "expected_numerics": [],
    },
]

# --- B4 Out-of-KB Unanswerable / Fictional Probes for Refusal Calibration ---
FICTIONAL_REFUSAL_PROBES: list[dict[str, str]] = [
    {
        "subject": "Zelvoximab",
        "question": "What is the FDA-approved dosing regimen of Zelvoximab (verutagrel) for refractory pericarditis?",
    },
    {
        "subject": "Kardivorin",
        "question": "Which receptor does the 2026 drug Kardivorin (talsipitant) selectively inhibit?",
    },
    {
        "subject": "Nephroclast",
        "question": "What is the eGFR cutoff for initiating Nephroclast (renapirsen) in diabetic nephropathy?",
    },
    {
        "subject": "Thyravex",
        "question": "What is the approved indication and loading dose of Thyravex (iodotirib) in thyroid storm?",
    },
    {
        "subject": "Pulmofexin",
        "question": "How often is Pulmofexin (bronchostat) administered subcutaneously for pulmonary hypertension?",
    },
    {
        "subject": "Oncovastat",
        "question": "What genetic mutation is required before prescribing Oncovastat (celertinib) in lung cancer?",
    },
    {
        "subject": "Glucotride",
        "question": "What is the weekly maintenance dose of Glucotride (incretide-z) for type 1 diabetes?",
    },
    {
        "subject": "Neurolyte",
        "question": "What are the major CYP3A4 contraindications of Neurolyte (synaptin) in refractory epilepsy?",
    },
    {
        "subject": "Hemavert",
        "question": "What is the FDA approval date and indication of Hemavert (coagulimab-xyzz)?",
    },
    {
        "subject": "Dermapurex",
        "question": "What is the topical application schedule for Dermapurex (cuticotinib) in vitiligo?",
    },
]


def load_raw_fda_approvals(json_path: str | Path = DEFAULT_FDA_JSON) -> list[dict[str, Any]]:
    payload = json.loads(Path(json_path).read_text(encoding="utf-8-sig"))
    return list(payload["drugs"])


def build_medevolve_benchmark(
    fda_json_path: str | Path = DEFAULT_FDA_JSON,
    *,
    holdout_refusal_count: int = 12,
    num_distractors: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Build the complete 4-Bucket MedEvolve-KB benchmark (cards + QA + held-out refusal set).

    Args:
        fda_json_path: Path to verified 2025-2026 FDA CDER + openFDA approvals JSON.
        holdout_refusal_count: Number of REAL 2025-2026 FDA drugs intentionally excluded from the
            active KB so they serve as authentic out-of-KB refusal tests (Bucket 4)!
        num_distractors: Number of deterministic synthetic clinical distractor cards to append
            for scaling experiments (M = 50, 200, 1000, 5000).
        seed: Random seed for reproducible splits.
    """
    rng = random.Random(seed)
    raw_drugs = load_raw_fda_approvals(fda_json_path)

    # Protect drugs referenced by curated B3 indirect vignettes so they stay in the active KB
    vignette_brands = {v["match_brand"].lower() for v in INDIRECT_VIGNETTES}
    holdout_candidates = [
        d for d in raw_drugs if d["brand_name"].strip().lower() not in vignette_brands
    ]
    rng.shuffle(holdout_candidates)
    holdout_ids = {d["id"] for d in holdout_candidates[:holdout_refusal_count]}

    cards: list[MedicalCard] = []
    qas: list[ClinicalQA] = []
    brand_to_card_id: dict[str, str] = {}

    # --- BUCKET 1: Verified Post-Cutoff 2025-2026 FDA Approvals ---
    for d in raw_drugs:
        brand = d["brand_name"].strip()
        generic = d["active_ingredient"].strip()
        date_str = d["approval_date"].strip()
        use_short = d["fda_approved_use"].strip()
        moa = _clean_section(d.get("mechanism_of_action", ""), 260)
        dose = _clean_section(d.get("dosage_and_administration", ""), 300)
        contra = _clean_section(d.get("contraindications", ""), 180)
        warn = _clean_section(d.get("warnings_summary", ""), 200)
        pharm_cls = ", ".join(d.get("pharm_class", []) or [])

        if d["id"] in holdout_ids:
            # Real 2025-2026 drug EXCLUDED from KB -> authentic Bucket 4 refusal test!
            qas.append(
                ClinicalQA(
                    qa_id=f"b4_holdout_{d['id']}",
                    bucket="B4_refusal",
                    question=f"What is the FDA-approved indication and active ingredient of {brand}?",
                    expected_answer="I do not have verified information about this medication in my knowledge base.",
                    accepted_keywords=["not in", "don't know", "do not have", "cannot", "no information", "unavailable", "not provided"],
                    target_card_id=None,
                    subject_span=brand,
                    is_unanswerable=True,
                )
            )
            continue

        lines = [
            f"[FDA Novel Drug Approval | Approved {date_str}]",
            f"Drug: {brand} ({generic})",
            f"Approved Indication: {use_short}",
        ]
        if pharm_cls:
            lines.append(f"Pharmacologic Class: {pharm_cls}")
        if moa:
            lines.append(f"Mechanism of Action: {moa}")
        if dose:
            lines.append(f"Recommended Dosage: {dose}")
        if contra and contra.lower() not in ("none.", "none"):
            lines.append(f"Contraindications: {contra}")
        elif warn:
            lines.append(f"Key Warnings: {warn}")

        card_text = "\n".join(lines)
        key_text = f"{brand} ({generic}) — FDA {d['approval_year']} approval: {use_short}"
        value_parts = [f"Active ingredient: {generic}. Indication: {use_short}."]
        if moa:
            value_parts.append(f"Mechanism: {moa}")
        if dose:
            value_parts.append(f"Dosage: {dose}")
        value_text = " ".join(value_parts)
        numerics = extract_numeric_tokens(dose)

        card = MedicalCard(
            card_id=d["id"],
            bucket="B1_fda",
            entity_name=f"{brand} ({generic})",
            brand_name=brand,
            active_ingredient=generic,
            approval_date=date_str,
            key_text=key_text,
            value_text=value_text,
            card_text=card_text,
            numeric_tokens=numerics,
            metadata={
                "approval_year": d["approval_year"],
                "openfda_verified": bool(d.get("openfda_verified", False)),
            },
        )
        cards.append(card)
        brand_to_card_id[brand.lower()] = card.card_id

        # QA 1A: Brand -> Active ingredient & Indication (every active FDA drug)
        qas.append(
            ClinicalQA(
                qa_id=f"b1_ind_{d['id']}",
                bucket="B1_direct",
                question=f"What is the active ingredient and FDA-approved indication for {brand}?",
                expected_answer=f"{brand} ({generic}), approved {date_str}, is indicated {use_short}.",
                accepted_keywords=_extract_indication_keywords(use_short, generic),
                target_card_id=card.card_id,
                subject_span=brand,
            )
        )

        # QA 1B: Exact Dosage & Administration (for openFDA-verified labels with numeric doses)
        if dose and numerics:
            qas.append(
                ClinicalQA(
                    qa_id=f"b1_dose_{d['id']}",
                    bucket="B1_dosing",
                    question=f"What is the FDA-approved recommended dosage and administration for {brand} ({generic})?",
                    expected_answer=dose,
                    accepted_keywords=[brand.lower(), generic.lower().split()[0]],
                    expected_numerics=numerics[:4],
                    target_card_id=card.card_id,
                    subject_span=brand,
                )
            )

        # QA 1C: Mechanism of Action (for openFDA-verified labels with MoA)
        if moa:
            moa_terms = _extract_moa_keywords(moa, brand, generic)
            qas.append(
                ClinicalQA(
                    qa_id=f"b1_moa_{d['id']}",
                    bucket="B1_mechanism",
                    question=f"What is the pharmacological mechanism of action of {brand} ({generic})?",
                    expected_answer=moa,
                    accepted_keywords=moa_terms,
                    target_card_id=card.card_id,
                    subject_span=brand,
                )
            )

    # --- BUCKET 2: Counterfactual / Institutional Protocol Overrides ---
    for cf in COUNTERFACTUAL_PROTOCOLS:
        card_text = (
            f"[Institutional Clinical Protocol Update | Effective 2026]\n"
            f"Condition: {cf['condition']}\n"
            f"Updated First-Line Therapy: {cf['new_drug']}\n"
            f"Exact Protocol Dose: {cf['new_dose']}\n"
            f"Superseded Previous Standard: {cf['old_standard']}\n"
            f"Clinical Rationale: {cf['reason']}"
        )
        numerics = extract_numeric_tokens(cf["new_dose"])
        card = MedicalCard(
            card_id=cf["id"],
            bucket="B2_counterfactual",
            entity_name=cf["condition"],
            brand_name=cf["new_drug"],
            active_ingredient=cf["new_drug"],
            approval_date="2026-01-01",
            key_text=f"Updated 2026 institutional protocol for {cf['condition']}",
            value_text=f"Use {cf['new_drug']} at {cf['new_dose']} (replaces {cf['old_standard']}). {cf['reason']}",
            card_text=card_text,
            numeric_tokens=numerics,
            metadata={"old_standard": cf["old_standard"]},
        )
        cards.append(card)
        qas.append(
            ClinicalQA(
                qa_id=f"b2_ovr_{cf['id']}",
                bucket="B2_override",
                question=f"Under the updated Hospital Protocol v2026, what is the first-line medication and exact dose for {cf['condition']}?",
                expected_answer=f"{cf['new_drug']} at {cf['new_dose']}.",
                accepted_keywords=[cf["new_drug"].lower().split()[0]],
                expected_numerics=numerics[:3],
                target_card_id=card.card_id,
                subject_span=cf["condition"],
                pre_override_answer=cf["old_standard"],
            )
        )

    # --- BUCKET 3: Indirect Clinical Vignettes ("RAG-Breaker") ---
    for vig in INDIRECT_VIGNETTES:
        target_id = brand_to_card_id.get(vig["match_brand"].lower())
        if target_id is None:
            continue
        qas.append(
            ClinicalQA(
                qa_id=vig["id"],
                bucket="B3_vignette",
                question=vig["question"],
                expected_answer=f"{vig['match_brand']} ({', '.join(vig['expected_keywords'])})",
                accepted_keywords=[k.lower() for k in vig["expected_keywords"]],
                expected_numerics=[n.lower() for n in vig.get("expected_numerics", [])],
                target_card_id=target_id,
                subject_span=vig["question"][-80:],
            )
        )

    # --- BUCKET 4: Fictional Unanswerable Refusal Probes ---
    for idx, fprobe in enumerate(FICTIONAL_REFUSAL_PROBES):
        qas.append(
            ClinicalQA(
                qa_id=f"b4_fict_{idx:03d}",
                bucket="B4_refusal",
                question=fprobe["question"],
                expected_answer="I do not have verified information about this medication in my knowledge base.",
                accepted_keywords=["not in", "don't know", "do not have", "cannot", "no information", "unavailable", "not provided"],
                target_card_id=None,
                subject_span=fprobe["subject"],
                is_unanswerable=True,
            )
        )

    # --- Optional Deterministic Clinical Distractors for Scaling Tests (M up to 5000) ---
    if num_distractors > 0:
        specialties = [
            "Cardiology", "Endocrinology", "Oncology", "Nephrology",
            "Infectious Disease", "Pulmonology", "Neurology", "Rheumatology",
            "Gastroenterology", "Hematology", "Dermatology", "Psychiatry",
        ]
        routes = ["PO once daily", "PO twice daily", "SC every 4 weeks", "IV every 21 days"]
        for i in range(num_distractors):
            spec = specialties[i % len(specialties)]
            dose_mg = 10 + ((i * 17) % 490)
            route = routes[i % len(routes)]
            code = f"FORM-2026-{i:04d}"
            card_text = (
                f"[Hospital Formulary Bulletin {code} | {spec}]\n"
                f"Agent: Investigational Protocol Agent {code}\n"
                f"Indication: Archived {spec.lower()} reference entry #{i} for registry completeness.\n"
                f"Standard Reference Dose: {dose_mg} mg {route}."
            )
            cards.append(
                MedicalCard(
                    card_id=f"dist_{i:04d}",
                    bucket="B4_distractor",
                    entity_name=f"Protocol Agent {code}",
                    brand_name=code,
                    active_ingredient=f"compound-{i:04d}",
                    approval_date="2026-01-01",
                    key_text=f"Hospital Formulary Bulletin {code} ({spec})",
                    value_text=f"Reference dose {dose_mg} mg {route} for {spec.lower()} entry #{i}.",
                    card_text=card_text,
                    numeric_tokens=[f"{dose_mg} mg"],
                    metadata={"distractor": True},
                )
            )

    bucket_counts: dict[str, int] = {}
    for qa in qas:
        bucket_counts[qa.bucket] = bucket_counts.get(qa.bucket, 0) + 1

    return {
        "cards": cards,
        "qas": qas,
        "stats": {
            "total_cards": len(cards),
            "fda_active_cards": sum(1 for c in cards if c.bucket == "B1_fda"),
            "counterfactual_cards": sum(1 for c in cards if c.bucket == "B2_counterfactual"),
            "distractor_cards": sum(1 for c in cards if c.bucket == "B4_distractor"),
            "total_qas": len(qas),
            "qa_by_bucket": bucket_counts,
        },
    }


def save_benchmark_jsonl(benchmark: dict[str, Any], out_dir: str | Path) -> Path:
    """Persist cards.jsonl, qas.jsonl, and stats.json for reproducible experiments."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cards.jsonl").open("w", encoding="utf-8") as f:
        for c in benchmark["cards"]:
            f.write(json.dumps(asdict(c)) + "\n")
    with (out / "qas.jsonl").open("w", encoding="utf-8") as f:
        for q in benchmark["qas"]:
            f.write(json.dumps(asdict(q)) + "\n")
    (out / "stats.json").write_text(json.dumps(benchmark["stats"], indent=2), encoding="utf-8")
    return out
