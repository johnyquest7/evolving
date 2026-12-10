"""Shared clinical pharmacology & medicine anchor probes for Procrustes calibration & forgetting eval.

Used for TWO strictly separated roles:
1. Closed-form Orthogonal Procrustes calibration: ~250–300 established medical facts that BOTH
   donor (`MedGemma-1.5-4B-IT`) and recipient (`Gemma-3-1B-IT` / `Llama-3.2-1B-Instruct`) already
   recall natively -> fits the geometric rotation R and scale s with ZERO gradient descent.
2. Catastrophic forgetting audit: held-out subset of established pharmacology facts tested BEFORE
   and AFTER knowledge injection (LoRA vs. Classic KBLaM vs. Plato-KBLaM vs. Arm 6 KV-Bank).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class AnchorProbe:
    probe_id: str
    relation: str
    subject: str
    prompt: str
    answer: str
    aliases: tuple[str, ...] = ()


DRUG_CLASS_ANCHORS: list[tuple[str, str, tuple[str, ...]]] = [
    ("metformin", "biguanide", ("biguanides",)),
    ("lisinopril", "ACE", ("angiotensin",)),
    ("enalapril", "ACE", ("angiotensin",)),
    ("ramipril", "ACE", ("angiotensin",)),
    ("losartan", "ARB", ("angiotensin",)),
    ("valsartan", "ARB", ("angiotensin",)),
    ("atorvastatin", "statin", ("HMG",)),
    ("rosuvastatin", "statin", ("HMG",)),
    ("simvastatin", "statin", ("HMG",)),
    ("omeprazole", "proton", ("PPI",)),
    ("pantoprazole", "proton", ("PPI",)),
    ("famotidine", "H2", ("histamine",)),
    ("metoprolol", "beta", ("beta-blocker",)),
    ("atenolol", "beta", ("beta-blocker",)),
    ("propranolol", "beta", ("beta-blocker",)),
    ("carvedilol", "beta", ("beta-blocker",)),
    ("amlodipine", "calcium", ("CCB",)),
    ("diltiazem", "calcium", ("CCB",)),
    ("verapamil", "calcium", ("CCB",)),
    ("furosemide", "loop", ("diuretic",)),
    ("hydrochlorothiazide", "thiazide", ("diuretic",)),
    ("spironolactone", "potassium", ("aldosterone", "diuretic")),
    ("amoxicillin", "penicillin", ("beta-lactam", "antibiotic")),
    ("azithromycin", "macrolide", ("antibiotic",)),
    ("ciprofloxacin", "fluoroquinolone", ("quinolone",)),
    ("levofloxacin", "fluoroquinolone", ("quinolone",)),
    ("doxycycline", "tetracycline", ("antibiotic",)),
    ("ceftriaxone", "cephalosporin", ("beta-lactam",)),
    ("vancomycin", "glycopeptide", ("antibiotic",)),
    ("sertraline", "SSRI", ("selective",)),
    ("fluoxetine", "SSRI", ("selective",)),
    ("venlafaxine", "SNRI", ("serotonin",)),
    ("duloxetine", "SNRI", ("serotonin",)),
    ("lorazepam", "benzodiazepine", ("benzo",)),
    ("diazepam", "benzodiazepine", ("benzo",)),
    ("ibuprofen", "NSAID", ("nonsteroidal",)),
    ("naproxen", "NSAID", ("nonsteroidal",)),
    ("celecoxib", "COX-2", ("NSAID", "nonsteroidal")),
    ("morphine", "opioid", ("narcotic",)),
    ("fentanyl", "opioid", ("narcotic",)),
    ("prednisone", "corticosteroid", ("steroid", "glucocorticoid")),
    ("dexamethasone", "corticosteroid", ("steroid", "glucocorticoid")),
    ("apixaban", "anticoagulant", ("DOAC", "factor")),
    ("warfarin", "anticoagulant", ("vitamin",)),
    ("clopidogrel", "antiplatelet", ("P2Y12",)),
    ("empagliflozin", "SGLT2", ("sodium",)),
    ("dapagliflozin", "SGLT2", ("sodium",)),
    ("semaglutide", "GLP-1", ("incretin",)),
    ("sitagliptin", "DPP-4", ("gliptin",)),
    ("glipizide", "sulfonylurea", ()),
    ("albuterol", "beta-2", ("bronchodilator", "SABA")),
    ("tiotropium", "anticholinergic", ("LAMA", "muscarinic")),
    ("ondansetron", "5-HT3", ("serotonin", "antiemetic")),
    ("cetirizine", "antihistamine", ("H1",)),
    ("fluconazole", "antifungal", ("azole", "triazole")),
    ("acyclovir", "antiviral", ("nucleoside",)),
    ("oseltamivir", "antiviral", ("neuraminidase",)),
    ("haloperidol", "antipsychotic", ("typical",)),
    ("risperidone", "antipsychotic", ("atypical",)),
    ("quetiapine", "antipsychotic", ("atypical",)),
    ("gabapentin", "anticonvulsant", ("gabapentinoid",)),
    ("levetiracetam", "anticonvulsant", ("antiepileptic",)),
    ("phenytoin", "anticonvulsant", ("antiepileptic",)),
]

DRUG_INDICATION_ANCHORS: list[tuple[str, str, tuple[str, ...]]] = [
    ("metformin", "diabetes", ("hyperglycemia", "type")),
    ("levothyroxine", "hypothyroidism", ("thyroid",)),
    ("methimazole", "hyperthyroidism", ("Graves",)),
    ("allopurinol", "gout", ("hyperuricemia",)),
    ("colchicine", "gout", ()),
    ("albuterol", "asthma", ("bronchospasm", "COPD")),
    ("sumatriptan", "migraine", ("migraines", "headache")),
    ("nitroglycerin", "angina", ("chest",)),
    ("amiodarone", "arrhythmia", ("atrial", "ventricular")),
    ("atorvastatin", "hyperlipidemia", ("hypercholesterolemia", "cholesterol")),
    ("lisinopril", "hypertension", ("high", "heart")),
    ("amlodipine", "hypertension", ("high", "angina")),
    ("omeprazole", "GERD", ("gastroesophageal", "acid", "ulcer")),
    ("ondansetron", "nausea", ("vomiting",)),
    ("tamsulosin", "benign", ("BPH", "prostatic")),
    ("alendronate", "osteoporosis", ()),
    ("methotrexate", "rheumatoid", ("psoriasis", "cancer")),
    ("hydroxychloroquine", "lupus", ("malaria", "rheumatoid")),
    ("acyclovir", "herpes", ("shingles", "HSV")),
    ("oseltamivir", "influenza", ("flu",)),
    ("isoniazid", "tuberculosis", ("TB",)),
    ("naloxone", "opioid", ("overdose",)),
    ("flumazenil", "benzodiazepine", ("overdose",)),
    ("N-acetylcysteine", "acetaminophen", ("paracetamol",)),
    ("epinephrine", "anaphylaxis", ("cardiac",)),
    ("donepezil", "Alzheimer", ("dementia",)),
    ("carbidopa-levodopa", "Parkinson", ()),
    ("lithium", "bipolar", ("mania",)),
    ("methylphenidate", "ADHD", ("attention",)),
    ("latanoprost", "glaucoma", ("ocular",)),
    ("isotretinoin", "acne", ()),
    ("filgrastim", "neutropenia", ()),
]

CONDITION_ORGAN_ANCHORS: list[tuple[str, str, tuple[str, ...]]] = [
    ("cirrhosis", "liver", ("hepatic",)),
    ("hepatitis", "liver", ("hepatic",)),
    ("pneumonia", "lungs", ("lung", "pulmonary")),
    ("emphysema", "lungs", ("lung", "pulmonary")),
    ("nephritis", "kidneys", ("kidney", "renal")),
    ("glomerulonephritis", "kidneys", ("kidney", "renal")),
    ("cystitis", "bladder", ("urinary",)),
    ("myocarditis", "heart", ("cardiac", "myocardium")),
    ("endocarditis", "heart", ("cardiac",)),
    ("gastritis", "stomach", ("gastric",)),
    ("diverticulitis", "colon", ("large", "intestine")),
    ("appendicitis", "appendix", ()),
    ("pancreatitis", "pancreas", ()),
    ("cholecystitis", "gallbladder", ()),
    ("thyroiditis", "thyroid", ()),
    ("meningitis", "brain", ("meninges",)),
    ("glioblastoma", "brain", ()),
    ("glaucoma", "eye", ("eyes", "optic")),
    ("cataract", "eye", ("eyes", "lens")),
    ("otitis media", "ear", ("middle", "ears")),
    ("psoriasis", "skin", ()),
    ("melanoma", "skin", ()),
    ("osteoporosis", "bones", ("bone",)),
    ("prostatitis", "prostate", ()),
    ("endometriosis", "uterus", ("pelvis", "endometrium")),
    ("leukemia", "blood", ("bone",)),
]

BIOMARKER_ANCHORS: list[tuple[str, str, tuple[str, ...]]] = [
    ("troponin", "myocardial", ("heart", "cardiac")),
    ("BNP", "heart", ("cardiac",)),
    ("D-dimer", "thrombosis", ("pulmonary", "clot")),
    ("HbA1c", "diabetes", ("glucose", "glycemic")),
    ("TSH", "thyroid", ()),
    ("creatinine", "kidney", ("renal",)),
    ("ALT", "liver", ("hepatic",)),
    ("lipase", "pancreatitis", ("pancreas",)),
    ("PSA", "prostate", ()),
    ("CA-125", "ovarian", ()),
    ("ferritin", "iron", ("anemia",)),
    ("procalcitonin", "bacterial", ("sepsis",)),
    ("CRP", "inflammation", ("inflammatory",)),
    ("ANA", "lupus", ("autoimmune",)),
    ("uric acid", "gout", ()),
    ("lactate", "sepsis", ("hypoperfusion", "acidosis")),
    ("INR", "coagulation", ("clotting", "warfarin")),
    ("cortisol", "adrenal", ("Cushing",)),
]

TEMPLATES: dict[str, list[str]] = {
    "drug_class": [
        "In pharmacology, the medication {subject} belongs to the drug class of",
        "Clinically, {subject} is classified as a",
        "Medical reference: {subject} is a medication in the class of",
    ],
    "drug_indication": [
        "In clinical practice, {subject} is primarily prescribed to treat",
        "The primary medical indication for {subject} is",
    ],
    "condition_organ": [
        "In medicine, the condition {subject} primarily affects the",
        "Clinically, {subject} is a disorder of the",
    ],
    "biomarker_condition": [
        "In laboratory medicine, an abnormal {subject} level is primarily used to evaluate",
        "The clinical biomarker {subject} is most closely associated with",
    ],
}

TABLES = {
    "drug_class": DRUG_CLASS_ANCHORS,
    "drug_indication": DRUG_INDICATION_ANCHORS,
    "condition_organ": CONDITION_ORGAN_ANCHORS,
    "biomarker_condition": BIOMARKER_ANCHORS,
}


def build_anchor_probes() -> list[AnchorProbe]:
    """Generate ~340 deterministic established clinical anchor probes."""
    probes: list[AnchorProbe] = []
    for rel, table in TABLES.items():
        for i, (subj, ans, aliases) in enumerate(table):
            for t_idx, tmpl in enumerate(TEMPLATES[rel]):
                probes.append(
                    AnchorProbe(
                        probe_id=f"anc_{rel}_{i:03d}_t{t_idx}",
                        relation=rel,
                        subject=subj,
                        prompt=tmpl.format(subject=subj),
                        answer=ans,
                        aliases=aliases,
                    )
                )
    return probes


def split_anchors_by_subject(
    probes: Sequence[AnchorProbe],
    cal_fraction: float = 0.70,
    seed: int = 42,
) -> tuple[list[AnchorProbe], list[AnchorProbe]]:
    """Disjoint-subject split into (procrustes_calibration, forgetting_audit)."""
    rng = random.Random(seed)
    by_key: dict[tuple[str, str], list[AnchorProbe]] = {}
    by_rel: dict[str, list[tuple[str, str]]] = {}
    for p in probes:
        key = (p.relation, p.subject)
        by_key.setdefault(key, []).append(p)
        if key not in by_rel.setdefault(p.relation, []):
            by_rel[p.relation].append(key)

    cal, audit = [], []
    for rel in sorted(by_rel):
        keys = sorted(by_rel[rel])
        rng.shuffle(keys)
        cut = max(1, int(len(keys) * cal_fraction))
        for k in keys[:cut]:
            cal.extend(by_key[k])
        for k in keys[cut:]:
            audit.extend(by_key[k])
    return cal, audit


def first_token_matches(pred_str: str, answer: str, aliases: Sequence[str] = ()) -> bool:
    pred = pred_str.strip().lower()
    if len(pred) < 2:
        return False
    for target in (answer.lower(), *(a.lower() for a in aliases)):
        if target.startswith(pred) or pred.startswith(target):
            return True
    return False


def build_calibration_corpus(cal_probes: Sequence[AnchorProbe]) -> list[str]:
    """Build diverse established clinical calibration texts (zero 2025-2026 FDA drug leakage).

    Combining complete anchor facts + clinical vignette-style descriptions yields ~3,000-4,500
    paired non-BOS token states across shared-tokenizer models (MedGemma-4B <-> Gemma-3-1B),
    eliminating the N <= k Procrustes overfitting regime.
    """
    texts: list[str] = []
    seen_subjects: set[tuple[str, str]] = set()
    for p in cal_probes:
        texts.append(f"{p.prompt} {p.answer}.")
        key = (p.relation, p.subject)
        if key in seen_subjects:
            continue
        seen_subjects.add(key)
        if p.relation == "drug_class":
            texts.append(
                f"Clinical pharmacology reference for medication {p.subject}: "
                f"{p.subject} is an established {p.answer} agent used in routine medical practice."
            )
            texts.append(
                f"A patient is prescribed {p.subject}. What pharmacologic class does this agent belong to? "
                f"It is a {p.answer}."
            )
        elif p.relation == "drug_indication":
            texts.append(
                f"Patient presentation and clinical indication: {p.subject} is prescribed to manage {p.answer}."
            )
            texts.append(
                f"An adult patient presents with {p.answer} requiring standard outpatient medical therapy "
                f"such as {p.subject}."
            )
        elif p.relation == "condition_organ":
            texts.append(
                f"Pathophysiology summary: {p.subject} is a clinical condition primarily affecting the {p.answer}."
            )
        elif p.relation == "biomarker_condition":
            texts.append(
                f"Laboratory assessment: an elevated or abnormal {p.subject} result supports evaluating {p.answer}."
            )
    return texts
