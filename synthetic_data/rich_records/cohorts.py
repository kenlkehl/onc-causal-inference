"""Training cohorts: one per training question of the bundled design bank, with disease features."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import vocab

DEFAULT_FEATURE_COUNT = 8
FEATURE_MIX = (("pathology", 3), ("imaging", 3), ("consultation", 2))
PREVALENCE_RANGE = (0.05, 0.90)


@dataclass(frozen=True)
class CancerProfile:
    """Clinical setting of one cancer: who gets it, how it is found, and how it presents."""

    organ: str
    sex: str  # any | male | female | mostly_female
    age: tuple[float, float]
    ever_smoker: float
    #: The initial study primary care orders for the symptoms, before any tissue diagnosis (None when the
    #: biopsy comes first): it describes an abnormality and names no diagnosis.
    workup: tuple[str, str] | None
    #: The staging study after the tissue diagnosis; its report documents the imaging features.
    staging: tuple[str, str]
    interval_imaging: tuple[str, str]
    biopsy: tuple[str, str, str]
    diagnosis_line: str
    symptoms: dict
    hepatic: float = 0.08
    marrow: float = 0.05


_GI = {"fatigue": 0.6, "pain": 0.8, "nausea": 0.7, "dyspnea": 0.2, "appetite": 0.8}
CANCER_PROFILES = {
    "lung cancer": CancerProfile(
        "lung", "any", (68, 9), 0.85, ("CT chest with contrast", "71260"),
        ("PET/CT skull base to mid-thigh", "78815"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("CT-guided core needle biopsy", "32405", "lung mass, core needle biopsy"),
        "carcinoma consistent with a primary lung origin",
        {"fatigue": 0.7, "pain": 0.4, "nausea": 0.2, "dyspnea": 1.0, "appetite": 0.5},
    ),
    "colon cancer": CancerProfile(
        "colon", "any", (66, 11), 0.45, ("CT abdomen and pelvis with contrast", "74177"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("colonoscopy with biopsy", "45380", "colon mass, endoscopic biopsy"),
        "adenocarcinoma arising in the colon", _GI, hepatic=0.20,
    ),
    "rectal cancer": CancerProfile(
        "rectum", "any", (63, 11), 0.45, ("CT abdomen and pelvis with contrast", "74177"),
        ("MRI pelvis with and without contrast", "72197"),
        ("CT chest, abdomen, and pelvis with contrast", "74177"),
        ("flexible sigmoidoscopy with biopsy", "45331", "rectal mass, endoscopic biopsy"),
        "adenocarcinoma arising in the rectum", _GI, hepatic=0.15,
    ),
    "pancreatic cancer": CancerProfile(
        "pancreas", "any", (69, 9), 0.50, ("CT abdomen and pelvis with contrast", "74177"),
        ("CT abdomen, pancreas protocol", "74170"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("endoscopic ultrasound with fine-needle biopsy", "43242", "pancreatic mass, fine-needle biopsy"),
        "adenocarcinoma consistent with a pancreatic primary",
        {"fatigue": 0.8, "pain": 1.0, "nausea": 0.8, "dyspnea": 0.2, "appetite": 1.0}, hepatic=0.35,
    ),
    "ovarian cancer": CancerProfile(
        "ovary", "female", (62, 11), 0.35, ("transvaginal pelvic ultrasound", "76830"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("image-guided omental biopsy", "49180", "omental nodule, core needle biopsy"),
        "carcinoma consistent with an adnexal primary",
        {"fatigue": 0.7, "pain": 0.8, "nausea": 0.6, "dyspnea": 0.3, "appetite": 0.8}, hepatic=0.10,
    ),
    "prostate cancer": CancerProfile(
        "prostate", "male", (69, 8), 0.45, ("MRI prostate with and without contrast", "72197"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("bone scan, whole body", "78306"),
        ("transrectal ultrasound-guided prostate biopsy", "55700", "prostate, systematic needle biopsies"),
        "adenocarcinoma of the prostate",
        {"fatigue": 0.5, "pain": 0.6, "nausea": 0.1, "dyspnea": 0.1, "appetite": 0.3},
    ),
    "cutaneous melanoma": CancerProfile(
        "skin", "any", (63, 13), 0.35, None, ("PET/CT skull base to mid-thigh", "78815"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("excisional skin biopsy", "11102", "skin lesion, excisional biopsy"),
        "melanoma of the skin",
        {"fatigue": 0.4, "pain": 0.3, "nausea": 0.1, "dyspnea": 0.2, "appetite": 0.3},
        hepatic=0.08,
    ),
    "kidney cancer": CancerProfile(
        "kidney", "any", (64, 11), 0.50, ("ultrasound of the kidneys", "76770"),
        ("CT abdomen with and without contrast", "74170"),
        ("CT chest, abdomen, and pelvis with contrast", "74177"),
        ("CT-guided renal mass biopsy", "50200", "renal mass, core needle biopsy"),
        "renal cell carcinoma",
        {"fatigue": 0.6, "pain": 0.6, "nausea": 0.3, "dyspnea": 0.3, "appetite": 0.5},
    ),
    "esophageal cancer": CancerProfile(
        "esophagus", "any", (67, 9), 0.70, ("CT chest and abdomen with contrast", "71260"),
        ("PET/CT skull base to mid-thigh", "78815"),
        ("PET/CT skull base to mid-thigh", "78815"),
        ("upper endoscopy with biopsy", "43239", "esophageal mass, endoscopic biopsy"),
        "carcinoma arising in the esophagus",
        {"fatigue": 0.6, "pain": 0.6, "nausea": 0.6, "dyspnea": 0.3, "appetite": 1.0},
    ),
    "intrahepatic cholangiocarcinoma": CancerProfile(
        "liver", "any", (66, 10), 0.40, ("ultrasound of the abdomen", "76700"),
        ("MRI abdomen with and without contrast", "74183"),
        ("CT chest, abdomen, and pelvis with contrast", "74177"),
        ("ultrasound-guided liver biopsy", "47000", "liver mass, core needle biopsy"),
        "adenocarcinoma consistent with an intrahepatic biliary primary",
        {"fatigue": 0.8, "pain": 0.8, "nausea": 0.6, "dyspnea": 0.2, "appetite": 0.8}, hepatic=0.55,
    ),
    "hepatocellular carcinoma": CancerProfile(
        "liver", "any", (65, 10), 0.50, ("ultrasound of the abdomen", "76700"),
        ("CT abdomen, multiphase liver protocol", "74170"),
        ("MRI abdomen with and without contrast", "74183"),
        ("ultrasound-guided liver biopsy", "47000", "liver mass, core needle biopsy"),
        "hepatocellular carcinoma",
        {"fatigue": 0.8, "pain": 0.7, "nausea": 0.5, "dyspnea": 0.2, "appetite": 0.7}, hepatic=0.65,
    ),
    "thyroid cancer": CancerProfile(
        "thyroid", "any", (52, 14), 0.30, ("ultrasound of the neck and thyroid", "76536"),
        ("CT neck with contrast", "70491"),
        ("ultrasound of the neck and thyroid", "76536"),
        ("ultrasound-guided fine-needle aspiration", "10005", "thyroid nodule, fine-needle aspiration"),
        "carcinoma of thyroid origin",
        {"fatigue": 0.3, "pain": 0.2, "nausea": 0.1, "dyspnea": 0.2, "appetite": 0.2},
    ),
    "testicular cancer": CancerProfile(
        "testis", "male", (34, 9), 0.25, ("ultrasound of the scrotum", "76870"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("CT abdomen and pelvis with contrast", "74177"),
        ("inguinal exploration with tissue sampling", "54530", "testicular mass, surgical specimen"),
        "germ cell neoplasm of the testis",
        {"fatigue": 0.3, "pain": 0.5, "nausea": 0.2, "dyspnea": 0.2, "appetite": 0.2},
    ),
    "breast cancer": CancerProfile(
        "breast", "mostly_female", (61, 12), 0.35, ("diagnostic mammogram and breast ultrasound", "77066"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("CT chest, abdomen, and pelvis with contrast", "71260"),
        ("ultrasound-guided breast core biopsy", "19083", "breast mass, core needle biopsy"),
        "carcinoma of the breast",
        {"fatigue": 0.5, "pain": 0.4, "nausea": 0.2, "dyspnea": 0.2, "appetite": 0.3}, hepatic=0.08,
    ),
    "cervical cancer": CancerProfile(
        "cervix", "female", (50, 12), 0.45, ("transvaginal pelvic ultrasound", "76830"),
        ("MRI pelvis with and without contrast", "72197"),
        ("PET/CT skull base to mid-thigh", "78815"),
        ("colposcopy with cervical biopsy", "57454", "cervix, colposcopic biopsy"),
        "carcinoma of the uterine cervix",
        {"fatigue": 0.5, "pain": 0.6, "nausea": 0.3, "dyspnea": 0.1, "appetite": 0.4},
    ),
    "malignant glioma": CancerProfile(
        "brain", "any", (60, 12), 0.35, ("CT head without contrast", "70450"),
        ("MRI brain with and without contrast", "70553"),
        ("MRI brain with and without contrast", "70553"),
        ("stereotactic brain biopsy", "61750", "brain lesion, stereotactic biopsy"),
        "diffuse glioma",
        {"fatigue": 0.8, "pain": 0.5, "nausea": 0.5, "dyspnea": 0.0, "appetite": 0.3},
    ),
    "multiple myeloma": CancerProfile(
        "bone marrow", "any", (68, 9), 0.35, ("X-ray of the lumbar spine", "72100"),
        ("whole-body low-dose CT skeletal survey", "77075"),
        ("PET/CT skull base to mid-thigh", "78815"),
        ("bone marrow aspiration and biopsy", "38221", "bone marrow, aspirate and core biopsy"),
        "plasma cell neoplasm",
        {"fatigue": 0.9, "pain": 1.0, "nausea": 0.3, "dyspnea": 0.3, "appetite": 0.4}, marrow=0.60,
    ),
}


@dataclass(frozen=True)
class DiseaseFeature:
    """A cohort's binary disease feature documented in one diagnostic or consultation note."""

    name: str
    column: str
    category: str  # pathology | imaging | consultation
    prevalence: float
    present: str
    absent: str


@dataclass(frozen=True)
class CohortSpec:
    """One training cohort: its question, cancer profile, disease features, and forbidden terms."""

    question: dict
    profile: CancerProfile
    features: tuple[DiseaseFeature, ...]
    treatment_terms: tuple[str, ...]
    outcome_terms: tuple[str, ...]
    ordinal: int
    established_share: float
    candidate_count: int = 0
    excluded: dict = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.question["id"]

    def describe(self) -> dict:
        """The cohort JSON: question metadata and the disease-feature column documentation."""
        q = self.question
        return {
            "question_id": q["id"],
            "split": q["split"],
            "cancer": q["cancer"],
            "icd10cm": q["icd10cm"],
            "population": q["population"],
            "treatment": q["treatment"],
            "control": q["control"],
            "outcome": q["outcome"],
            "horizon_days": q["horizon_days"],
            "disease_features": [
                {
                    "column": f.column,
                    "name": f.name,
                    "type": "binary",
                    "documented_in": {
                        "pathology": "pathology report",
                        "imaging": "diagnostic imaging report",
                        "consultation": "oncology consultation",
                    }[f.category],
                    "definition": f"1 = {f.present} 0 = {f.absent}",
                }
                for f in self.features
            ],
            "candidate_findings": self.candidate_count,
        }


_GENERIC_ARM_WORDS = {
    "standard", "early", "delayed", "immediate", "continued", "continuous", "continue", "adjuvant",
    "neoadjuvant", "second-line", "first-line", "upfront", "best", "supportive", "care", "alone", "only",
    "monotherapy", "therapy", "treatment", "observation", "surveillance", "biopsy", "surgery", "hydration",
    "analgesia", "medical", "optimized", "followed", "by", "for", "with", "of", "the", "and", "or", "no",
    "then", "stop", "until", "progression", "unacceptable", "toxicity", "months", "month", "weeks", "years",
    "cycles", "cycle", "every", "weekly", "during", "plus", "versus", "a", "to", "at", "after", "rise",
    "fixed", "duration", "single-agent", "investigator's", "choice", "dose", "standard-dose", "high-dose",
    "administered", "induction", "repeat", "serial", "imaging", "watchful", "waiting", "integrated",
    "enhanced", "total", "postoperative", "timing", "regimen", "multimodal", "non-opioid", "intravenously",
    "subcutaneously", "intravenous", "intraperitoneal", "support", "selected", "lesion", "painful", "bone",
    "lesions", "systemic", "chemotherapy", "radiation", "radiotherapy", "on", "one", "two", "three", "four",
    "six", "twelve", "escalated", "active", "recovery", "thoracic", "cm", "margin", "palliative",
    "diarrhea", "neutropenia", "fixed-duration", "immune-related", "adverse", "events", "event",
}
# Outcome concepts that are also documented baseline items; only their full phrasing is forbidden.
_DOCUMENTED_OUTCOME_CONCEPTS = {
    "peripheral neuropathy", "neuropathy", "urinary incontinence", "heart failure", "congestive heart failure",
    "hypertension", "diarrhea", "nausea", "vomiting", "pain", "toxicity", "hematologic toxicity",
}


def _drug_like(token: str) -> bool:
    token = token.strip("().,").lower()
    return (
        token in vocab.ONCOLOGIC_DRUGS
        or token in vocab.SUPPORTIVE_ARM_DRUGS
        or any(token.endswith(s) and len(token) > len(s) + 3 for s in vocab.DRUG_SUFFIXES)
    )


def study_terms(question: dict) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Terms that name the question's study arms or outcome; no note may contain them.

    Arm terms are drug names and multiword procedure phrases (generic qualifiers removed). Outcome
    terms are the outcome without grade or horizon qualifiers, split on "or"; an outcome that is
    also a documented baseline concept (for example peripheral neuropathy) is forbidden only in
    its full phrasing.
    """
    arm_terms: set[str] = set()
    for arm in (question["treatment"], question["control"]):
        text = arm.lower().replace("(", ",").replace(")", ",")
        for token in re.findall(r"[a-z][a-z0-9'\-]+", text):
            for part in {token, *token.split("-")}:
                if _drug_like(part):
                    arm_terms.add(part)
        for fragment in re.split(r",| plus | followed by | then | with | for | during | after | and |\+", text):
            words = re.findall(r"[a-z0-9][a-z0-9'\-]*", fragment)
            core = [w for w in words if w not in _GENERIC_ARM_WORDS and not w[0].isdigit()]
            if len(core) >= 2:
                start = words.index(core[0])
                end = len(words) - 1 - words[::-1].index(core[-1])
                arm_terms.add(" ".join(words[start:end + 1]))
    raw = " ".join(question["outcome"].lower().split())
    outcome = re.sub(r"\bby \d+ days\b", "", raw)
    outcome = re.sub(r"\bgrade \d(?:-\d)?(?: or (?:higher|\d))?\b", "", outcome)
    outcome = " ".join(outcome.split())
    outcome_terms: set[str] = set()
    for phrase in {outcome, *outcome.split(" or ")}:
        phrase = phrase.strip()
        for prefix in ("hospitalization for ", "emergency department visit for "):
            if phrase.startswith(prefix):
                outcome_terms.add(phrase)
                phrase = phrase[len(prefix):]
        if phrase and phrase not in _DOCUMENTED_OUTCOME_CONCEPTS:
            outcome_terms.add(phrase)
    if outcome in _DOCUMENTED_OUTCOME_CONCEPTS and raw != outcome:
        outcome_terms.add(re.sub(r"\bby \d+ days\b", "", raw).strip())
    return tuple(sorted(arm_terms)), tuple(sorted(t for t in outcome_terms if t))


_EXCLUDE = re.compile(
    "|".join(
        (
            r"\btakes?\b", r"\bdaily\b", r"concomitant", r"medication", r"\bdrug", r"inhibitor", r"blocker",
            r"statin\b", r"insulin", r"warfarin", r"aspirin", r"opioid", r"steroid", r"anticoagul",
            r"antiplatelet", r"radiation", r"radiotherapy", r"chemo", r"immunotherapy", r"systemic",
            r"prior (?:treatment|therapy)", r"received prior", r"ectomy\b", r"resect", r"surgery", r"surgical",
            r"transplant", r"ablation", r"hormonal", r"androgen", r"targeted", r"\bdose\b", r"infusion",
            r"\bport\b", r"catheter", r"stent", r"drain\b", r"\btube\b", r"ostomy", r"pacemaker",
            r"diabet", r"heart failure", r"\bcopd\b", r"pulmonary disease", r"kidney disease",
            r"renal (?:insufficiency|failure)", r"myocardial", r"coronary", r"angina", r"hearing", r"\bfalls?\b",
            r"weight", r"cognitive", r"dementia", r"incontinence", r"\bgait\b", r"\bcane\b", r"walker",
            r"lives alone", r"support", r"caregiver", r"transport", r"financial", r"insurance", r"access",
            r"home health", r"neighbor", r"emergency contact", r"smok", r"tobacco", r"alcohol",
            r"family history", r"hypertension", r"atrial fibrillation", r"depression", r"anxiety",
            r"thyroidism", r"ulcer disease", r"liver disease", r"autoimmune", r"immunodeficien",
            r"immunosuppress", r"herpes", r"deep vein", r"pulmonary embolism", r"valvular", r"stroke",
            r"obes", r"\bpain", r"nausea", r"vomit", r"fatigue", r"dyspnea", r"shortness of breath",
            r"appetite", r"fever", r"chart documents?", r"is documented", r"not documented", r"documented\b",
            r"prior malignancy", r"previous biopsy", r"prior biopsy", r"biopsy performed", r"\bexposure\b",
            r"\bprior\b", r"\bprevious\b", r"\bhistory of\b", r"\bhad\b", r"\bunderwent\b", r"\breceived\b",
            r"stable disease", r"response", r"recurren", r"progress", r"residual", r"margins?\b",
            r"therapy", r"laser", r"shielding", r"performed", r"utiliz", r"eligib", r"resource", r"community",
            r"\bfamily\b", r"assistance", r"artery disease", r"vascular disease", r"malaise", r"osteoarthritis",
            r"hyperlipid", r"reflux", r"osteopor", r"gout", r"glaucoma", r"insomnia", r"prostatic hyperplasia",
            r"rhinitis", r"neuropathy", r"\bused?\b", r"\buses\b", r"\bgiven\b", r"\bplanned\b",
            r"emphysema", r"dissection", r"explorat", r"intraoperativ", r"dilation", r"metabolic", r"polycyth",
            r"primary", r"location", r"\bsite\b", r"\bdone\b", r"\bpast\b", r"irradiat", r"removed",
            r"procedure",
        )
    ),
    re.IGNORECASE,
)
_PATHOLOGY = re.compile(
    r"histolog|carcinoma|adenocarcinoma|biops|cytolog|mutation|mutated|wild[ -]?type|amplif|fusion|"
    r"rearrange|express|positiv|negativ|pd-l1|her2|braf|kras|egfr|\balk\b|ros1|\bmsi\b|microsatellite|"
    r"mismatch|brca|\bidh|mgmt|methylat|ki-67|\bgrade\b|differentiat|subtype|pattern|lymphovascular|"
    r"perineural|gleason|clark|breslow|ulcerat|growth phase|molecular|tumou?r cells|receptor|stain|"
    r"immunohisto|seminoma|plasma cell|\bcms\d|karyotype|deletion|translocation|cytogenetic|"
    r"thyroglobulin|marker|nuclear|mitotic|mitoses|necrosis|psammoma|keratin|mucin|signet|"
    r"sarcomatoid|rhabdoid|papillary|cribriform|high[ -]grade|low[ -]grade|tils?\b|infiltrat",
    re.IGNORECASE,
)
_MODALITY = re.compile(
    r"\bct\b|\bmri\b|\bpet\b|imaging|\bscan|ultrasound|sonograph|x-ray|radiograph|mammogra|on chest",
    re.IGNORECASE,
)
_EXAM = re.compile(r"\bexam\b|examination|palpable|patient reports|patient denies|observed on|on inspection", re.I)
_IMAGING = re.compile(
    r"\bct\b|\bmri\b|\bpet\b|imaging|\bscan|ultrasound|x-ray|radiograph|mammogra|\bmass\b|nodule|lesion|"
    r"lymph node|node|lymphadenopathy|metasta|invad|invasion|involv|located|crosses|enhanc|calcification|"
    r"effusion|ascites|thrombus|\bvein\b|artery|\bduct\b|\bcm\b|enlarged|stranding|stenosis|multifocal|"
    r"hemorrhage|edema|obstruct|lobe|side|sided|left|right|upper|lower|third|wall|peritone|pleura|bone",
    re.IGNORECASE,
)


def _rank(question_id: str, name: str) -> str:
    return hashlib.sha256(f"rich_records_feature:{question_id}:{name}".encode()).hexdigest()


def _term_regex(terms) -> re.Pattern | None:
    terms = [t for t in terms if t]
    if not terms:
        return None
    return re.compile(r"\b(?:" + "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)) + r")", re.I)


def classify_finding(finding: dict) -> str | None:
    """pathology, imaging, consultation, or None when the finding is not a usable disease feature."""
    text = " ".join((finding["name"].replace("_", " "), finding["present"], finding["absent"]))
    from ..study_designs import MEASURED_IN_NOTE, MEASURED_IN_NOTE_STRICT

    if _EXCLUDE.search(text) or MEASURED_IN_NOTE.search(text) or MEASURED_IN_NOTE_STRICT.search(text):
        return None
    drug = any(_drug_like(t) for t in re.findall(r"[a-z][a-z0-9\-]+", text.lower()))
    if drug:
        return None
    if re.search(r"\bpatholog|\bbiops|cytolog|histolog|immunohisto|\bstain", text, re.I):
        return "pathology"
    if _MODALITY.search(text):
        return "imaging"
    if _EXAM.search(text):
        return "consultation"
    if _PATHOLOGY.search(text):
        return "pathology"
    if _IMAGING.search(text):
        return "imaging"
    return "consultation"


def select_disease_features(
    question_id: str, findings: list[dict], forbidden: tuple[str, ...], count: int = DEFAULT_FEATURE_COUNT
) -> tuple[tuple[DiseaseFeature, ...], dict]:
    """A deterministic subset of a question's bank findings, mixed across documenting notes."""
    pattern = _term_regex(forbidden)
    pools: dict[str, list[dict]] = {"pathology": [], "imaging": [], "consultation": []}
    excluded = {"not_disease_feature": 0, "study_term": 0, "prevalence": 0, "duplicate_statement": 0}
    seen_statements: set[str] = set()
    for finding in sorted(findings, key=lambda f: _rank(question_id, f["name"])):
        statements = {finding["present"].strip().casefold(), finding["absent"].strip().casefold()}
        if statements & seen_statements:
            excluded["duplicate_statement"] += 1
            continue
        if not PREVALENCE_RANGE[0] <= finding["prevalence"] <= PREVALENCE_RANGE[1]:
            excluded["prevalence"] += 1
            continue
        text = " ".join((finding["name"].replace("_", " "), finding["present"], finding["absent"]))
        if pattern is not None and pattern.search(text):
            excluded["study_term"] += 1
            continue
        category = classify_finding(finding)
        if category is None:
            excluded["not_disease_feature"] += 1
            continue
        seen_statements |= statements
        pools[category].append(finding)
    chosen: list[tuple[str, dict]] = []
    for category, quota in FEATURE_MIX:
        chosen += [(category, f) for f in pools[category][: round(quota * count / DEFAULT_FEATURE_COUNT)]]
    leftovers = [
        (category, f) for category, _quota in FEATURE_MIX for f in pools[category] if (category, f) not in chosen
    ]
    leftovers.sort(key=lambda item: _rank(question_id, item[1]["name"]))
    chosen += leftovers[: max(0, count - len(chosen))]
    chosen = chosen[:count]
    order = {"pathology": 0, "imaging": 1, "consultation": 2}
    chosen.sort(key=lambda item: (order[item[0]], item[1]["name"]))
    features = tuple(
        DiseaseFeature(
            name=f["name"],
            column=f"{question_id}.{f['name']}",
            category=category,
            prevalence=float(f["prevalence"]),
            present=_sentence(f["present"]),
            absent=_sentence(f["absent"]),
        )
        for category, f in chosen
    )
    return features, excluded


def _sentence(text: str) -> str:
    text = " ".join(text.split())
    return text if text.endswith((".", "!", "?")) else text + "."


_ESTABLISHED = re.compile(
    r"second-line|previously treated|recurren|relapsed|refractory|progressing|after at least|"
    r"castration-resistant|residual|responding|despite|completing|biochemical|after radical|post-total|"
    r"under active surveillance|receiving",
    re.IGNORECASE,
)


def load_training_questions(bank_path: str | Path | None = None) -> dict[str, tuple[dict, list[dict]]]:
    """question_id -> (question, pooled note findings) for every bank question (both splits)."""
    from ..study_designs import DEFAULT_BANK

    return _load_questions(str(Path(bank_path or DEFAULT_BANK).resolve()))


@lru_cache(maxsize=4)
def _load_questions(path: str) -> dict[str, tuple[dict, list[dict]]]:
    from ..study_designs import load_bank

    bank = load_bank(path)
    out: dict[str, tuple[dict, list[dict]]] = {}
    for design in bank["designs"]:
        q = design["question"]
        entry = out.setdefault(q["id"], (q, []))
        names = {f["name"] for f in entry[1]}
        entry[1].extend(f for f in design["candidates"]["note_findings"] if f["name"] not in names)
    return out


def build_cohorts(
    question_ids: list[str] | None = None,
    *,
    limit: int | None = None,
    feature_count: int = DEFAULT_FEATURE_COUNT,
    bank_path: str | Path | None = None,
    questions: dict | None = None,
) -> list[CohortSpec]:
    """Training cohorts in question-ID order; held-out questions are refused."""
    questions = questions if questions is not None else load_training_questions(bank_path)
    train_ids = sorted(qid for qid, (q, _f) in questions.items() if q["split"] == "train")
    ordinal = {qid: i for i, qid in enumerate(train_ids)}
    if question_ids:
        unknown = [qid for qid in question_ids if qid not in questions]
        if unknown:
            raise ValueError(f"Unknown question IDs: {unknown}")
        refused = [qid for qid in question_ids if questions[qid][0]["split"] != "train"]
        if refused:
            raise ValueError(f"Held-out questions are never used for training records: {refused}")
        selected = list(dict.fromkeys(question_ids))
    else:
        selected = train_ids
    if limit is not None:
        selected = selected[:limit]
    cohorts = []
    for qid in selected:
        question, findings = questions[qid]
        if question["cancer"] not in CANCER_PROFILES:
            raise ValueError(f"No cancer profile for {question['cancer']!r}")
        treatment_terms, outcome_terms = study_terms(question)
        features, excluded = select_disease_features(
            qid, findings, treatment_terms + outcome_terms, feature_count
        )
        text = " ".join((question["population"], question["treatment"], question["control"]))
        cohorts.append(
            CohortSpec(
                question=dict(question),
                profile=CANCER_PROFILES[question["cancer"]],
                features=features,
                treatment_terms=treatment_terms,
                outcome_terms=outcome_terms,
                ordinal=ordinal[qid],
                established_share=0.70 if _ESTABLISHED.search(text) else 0.35,
                candidate_count=len(findings),
                excluded=excluded,
            )
        )
    return cohorts
