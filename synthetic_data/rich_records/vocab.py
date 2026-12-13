"""Controlled vocabularies: cancer and treatment terms, conditions, medications, and lab aliases."""

from __future__ import annotations

ONCOLOGIC_DRUGS = (
    "abemaciclib", "abiraterone", "acalabrutinib", "adagrasib", "afatinib", "alectinib", "alpelisib",
    "amivantamab", "anastrozole", "apalutamide", "atezolizumab", "avelumab", "axitinib", "azacitidine",
    "belantamab", "bendamustine", "bevacizumab", "bicalutamide", "binimetinib", "bleomycin",
    "blinatumomab", "bortezomib", "bosutinib", "brentuximab", "brigatinib", "cabazitaxel",
    "cabozantinib", "capecitabine", "capmatinib", "carboplatin", "carfilzomib", "cemiplimab",
    "ceritinib", "cetuximab", "cisplatin", "cobimetinib", "crizotinib", "cyclophosphamide",
    "cytarabine", "dabrafenib", "dacarbazine", "dacomitinib", "daratumumab", "darolutamide",
    "dasatinib", "decitabine", "degarelix", "docetaxel", "dostarlimab", "doxorubicin", "durvalumab",
    "elotuzumab", "encorafenib", "enfortumab", "entrectinib", "enzalutamide", "epirubicin",
    "erdafitinib", "eribulin", "erlotinib", "etoposide", "everolimus", "exemestane", "fluorouracil",
    "fludarabine", "fulvestrant", "futibatinib", "gefitinib", "gemcitabine", "goserelin",
    "ibrutinib", "idarubicin", "ifosfamide", "imatinib", "infigratinib", "ipilimumab", "irinotecan",
    "isatuximab", "ivosidenib", "ixabepilone", "ixazomib", "lapatinib", "larotrectinib", "lenalidomide",
    "lenvatinib", "letrozole", "leucovorin", "leuprolide", "lomustine", "lorlatinib", "lurbinectedin",
    "melphalan", "mitomycin", "neratinib", "nilotinib", "niraparib", "nivolumab", "olaparib",
    "osimertinib", "oxaliplatin", "paclitaxel", "palbociclib", "panitumumab", "pazopanib",
    "pembrolizumab", "pemetrexed", "pemigatinib", "pertuzumab", "pomalidomide", "pralsetinib",
    "ramucirumab", "regorafenib", "relugolix", "ribociclib", "rucaparib", "sacituzumab", "selinexor",
    "selpercatinib", "sorafenib", "sotorasib", "sunitinib", "talazoparib", "tamoxifen", "tebentafusp",
    "temozolomide", "teclistamab", "thalidomide", "topotecan", "trametinib", "trastuzumab",
    "tremelimumab", "trifluridine", "tucatinib", "vandetanib", "vemurafenib", "vinblastine",
    "vincristine", "vinorelbine", "zanubrutinib", "folfox", "folfiri", "folfirinox", "mfolfirinox",
    "capox", "xelox", "bep", "r-chop", "nab-paclitaxel", "carmustine", "mitotane",
)
# Supportive agents that appear in study arms; never placed on a home medication list.
SUPPORTIVE_ARM_DRUGS = (
    "olanzapine", "pegfilgrastim", "filgrastim", "plerixafor", "amifostine", "denosumab",
    "zoledronic acid", "dexamethasone", "prednisone", "corticosteroids", "probiotic", "opioids",
    "opioid", "aprepitant", "fosaprepitant", "ondansetron", "granisetron", "palonosetron",
)
DRUG_SUFFIXES = (
    "mab", "nib", "lib", "platin", "taxel", "rubicin", "zomib", "parib", "ciclib", "tecan",
    "citabine", "lutamide", "relix", "orelin", "mustine", "trexed", "lisib", "rafenib", "metinib",
)
# Cancer treatment modalities and oncologic procedures (never named in any note).
CANCER_TREATMENT_TERMS = (
    "chemotherapy", "chemo", "immunotherapy", "radiotherapy", "radiation therapy", "radiation treatment",
    "chemoradiation", "chemoradiotherapy", "irradiation", "targeted therapy", "hormone therapy",
    "hormonal therapy", "androgen deprivation", "stem cell transplant", "checkpoint inhibitor",
    "systemic therapy", "infusion center", "cycle 1", "neoadjuvant", "adjuvant", "radioactive iodine",
    "brachytherapy", "proton therapy", "stereotactic", "ablation", "resection", "mastectomy",
    "lumpectomy", "colectomy", "nephrectomy", "prostatectomy", "thyroidectomy", "lobectomy",
    "pneumonectomy", "esophagectomy", "gastrectomy", "hepatectomy", "whipple",
    "pancreaticoduodenectomy", "orchiectomy", "hysterectomy", "oophorectomy", "debulking",
    "craniotomy", "lymph node dissection", "metastasectomy", "tumor board",
)
# Words that mention a cancer, its histology, stage, or biomarkers (never before diagnosis).
CANCER_GENERIC_TERMS = (
    "cancer", "carcinoma", "adenocarcinoma", "malignancy", "malignant", "neoplasm", "neoplastic",
    "tumor", "tumour", "metastasis", "metastases", "metastatic", "oncology", "oncologist",
    "oncologic", "sarcoma", "melanoma", "myeloma", "glioma", "glioblastoma", "lymphoma", "leukemia",
    "seminoma", "germ cell", "cholangiocarcinoma", "hepatocellular", "squamous cell", "small cell",
    "non-small cell", "ductal", "lobular", "papillary", "follicular", "medullary", "anaplastic",
    "serous", "clear cell", "plasma cell", "histology", "histologic", "pathology report",
    "staging", "biopsy-proven", "tnm",
)
STAGE_PATTERNS = (
    r"\bstage\s+(?:0|i{1,3}v?|iv|[1-4])[abc]?\d?\b",
    r"\bT[0-4][a-d]?\s*N[0-3]",
    r"\bgleason\b",
    r"\bgrade\s+(?:group\s+)?[1-4]\s+(?:tumou?r|carcinoma|adenocarcinoma|glioma)\b",
)
BIOMARKER_TERMS = (
    "pd-l1", "pdl1", "her2", "braf", "kras", "nras", "ros1", "msi-h", "dmmr", "brca", "brca1", "brca2", "idh1",
    "idh2", "mgmt", "ki-67", "ca-125", "ca 19-9", "thyroglobulin", "m-protein", "1p/19q", "ntrk", "fgfr2",
    "estrogen receptor", "progesterone receptor", "hormone receptor", "microsatellite", "mismatch repair",
)
# Biomarker abbreviations matched case-sensitively (so "met", "ret", or eGFR in prose do not match).
CASE_SENSITIVE_BIOMARKERS = ("EGFR", "ALK", "MSI", "MMR", "PSA", "CEA", "AFP", "RET", "MET", "TMB", "HRD", "IDH")
DERIVED_SCORE_TERMS = (
    "creatinine clearance", "crcl", "cockcroft", "calvert", "body mass index", "bmi", "egfr of",
    "gfr", "charlson", "karnofsky", "bsa", "body surface area", "distress thermometer",
    "frailty index", "frailty score",
)
CLINICAL_ABBREVIATIONS = (
    "pt", "pts", "hx", "sob", "n/v", "prn", "bid", "tid", "qid", "qd", "qhs", "ecog", "cbc", "bmp",
    "cmp", "c/o", "f/u", "w/", "dx", "rx", "tx", "sx", "htn", "dm", "chf", "ckd", "abd", "po", "wnl",
    "nkda", "ros", "hpi", "a&o", "s/p", "r/o",
)

# Generic documented binary items: (column, present phrase, absent phrase, ICD-10-CM when present).
COMORBIDITIES = {
    "diabetes": ("type 2 diabetes mellitus", "no diabetes", "E11.9"),
    "heart_failure": ("heart failure", "no heart failure", "I50.9"),
    "copd": ("chronic obstructive pulmonary disease (COPD)", "no COPD", "J44.9"),
    "ckd": ("chronic kidney disease", "no chronic kidney disease", "N18.3"),
    "prior_mi": ("prior myocardial infarction", "no prior myocardial infarction", "I25.2"),
    "hearing_loss": (
        "bilateral hearing loss, uses hearing aids", "no hearing loss", "H90.3",
    ),
}
FRAILTY_DEFICITS = {
    "falls": ("two falls in the past six months", "no falls in the past six months", "Z91.81"),
    "weight_loss": (
        "unintentional weight loss of more than 5% over six months",
        "no unintentional weight loss of more than 5% over six months", "R63.4",
    ),
    "adl_help": (
        "needs help with bathing and dressing", "does not need help with activities of daily living",
        "Z74.1",
    ),
    "cognitive": (
        "mild cognitive impairment reported by family", "no cognitive impairment", "G31.84",
    ),
    "incontinence": ("urinary incontinence", "no urinary incontinence", "R32"),
    "slow_gait": (
        "slow gait, walks with a cane", "normal gait without an assistive device", "R26.89",
    ),
    "limited_support": (
        "lives alone with limited social support", "lives with family who provide daily support",
        "Z60.2",
    ),
}
BARRIERS = {
    "transport_barrier": (
        "has transportation barriers to clinic appointments",
        "no transportation barriers to clinic appointments", "Z59.82",
    ),
    "financial_distress": (
        "reports financial distress and difficulty affording copays",
        "no financial distress or difficulty affording care", "Z59.86",
    ),
    "outside_fragmented_care": (
        "receives fragmented care at an outside hospital with incomplete records",
        "receives all oncology care within this health system without outside hospital records",
        None,
    ),
}
INSURANCE_LABELS = {"commercial": 0, "Medicare": 1, "Medicaid": 2, "uninsured": 2}
INSURANCE_MENTIONS = {
    "commercial": ("commercial insurance", "private insurance", "employer insurance", "employer-sponsored"),
    "Medicare": ("medicare",),
    "Medicaid": ("medicaid",),
    "uninsured": ("uninsured", "no insurance", "without insurance", "no health insurance"),
}

# A goal of securing a ride, or its explicit absence, can coexist with a barrier.
# Exclude only that mention so a separate denial in the same sentence still fails QC.
_TRANSPORT_AVAILABLE = (
    r"(?<!\bnot )(?<!\bno )(?<!\bwithout )(?<!\bdifficulty )"
    r"\b(?:has|reports|confirms|confirmed|with)\s+(?:access to\s+)?reliable transportation\b"
    r"|\breliable transportation (?:is )?(?:available|confirmed|in place)\b"
)

# Contradiction patterns for generic concepts: (affirmation regexes, denial regexes).
CONDITION_PATTERNS = {
    "diabetes": (
        (r"\btype 2 diabetes\b", r"\bdiabetes mellitus\b", r"\bdiabetic\b(?! diet)", r"\bhistory of diabetes\b"),
        (r"\bno (?:history of )?diabetes\b", r"\bdenies diabetes\b", r"\bwithout diabetes\b", r"\bnot diabetic\b",
         r"\bnondiabetic\b", r"\bnon-diabetic\b"),
    ),
    "heart_failure": (
        (r"\b(?:congestive )?heart failure\b", r"\bchf\b", r"\bhfref\b", r"\bhfpef\b"),
        (r"\bno (?:history of )?(?:congestive )?heart failure\b", r"\bdenies heart failure\b",
         r"\bwithout heart failure\b"),
    ),
    "copd": (
        (r"\bcopd\b", r"\bchronic obstructive pulmonary disease\b", r"\bemphysema\b"),
        (r"\bno (?:history of )?(?:copd|chronic obstructive pulmonary disease)\b", r"\bdenies copd\b",
         r"\bwithout copd\b"),
    ),
    "ckd": (
        (r"\bchronic kidney disease\b", r"\bckd\b"),
        (r"\bno (?:history of )?(?:chronic kidney disease|ckd)\b", r"\bwithout chronic kidney disease\b"),
    ),
    "prior_mi": (
        (r"\bmyocardial infarction\b", r"\bheart attack\b", r"\bnstemi\b", r"\bstemi\b"),
        (r"\bno (?:history of |prior )?(?:myocardial infarction|heart attack)\b",
         r"\bdenies (?:any )?(?:prior )?(?:myocardial infarction|heart attack)\b"),
    ),
    "hearing_loss": (
        (r"\bhearing aids?\b", r"\bhearing loss\b", r"\bhard of hearing\b"),
        (r"\bno hearing loss\b", r"\bdenies hearing loss\b", r"\bhearing (?:is )?intact\b"),
    ),
    "falls": (
        (r"\btwo falls\b", r"\brecent falls\b", r"\bhas fallen\b", r"\bfell twice\b"),
        (r"\bno (?:recent )?falls\b", r"\bdenies (?:any )?falls\b"),
    ),
    "incontinence": (
        (r"\burinary incontinence\b", r"\bincontinent\b"),
        (r"\bno (?:urinary )?incontinence\b", r"\bdenies (?:urinary )?incontinence\b", r"\bcontinent\b"),
    ),
    "slow_gait": (
        (r"\bwalks with a cane\b", r"\buses a cane\b", r"\bwith a cane\b"),
        (r"\bwithout an assistive device\b", r"\bno assistive device\b", r"\bdoes not use a cane\b"),
    ),
    "cognitive": (
        (r"\bmild cognitive impairment\b", r"\bmemory (?:problems|loss|decline)\b", r"\bdementia\b"),
        (r"\bno cognitive impairment\b", r"\bcognition (?:is )?intact\b", r"\bno memory (?:problems|concerns)\b"),
    ),
    "limited_support": (
        (r"\blives alone\b",),
        (r"\blives with (?:her |his )?(?:family|spouse|wife|husband|daughter|son|partner)\b",),
    ),
    "transport_barrier": (
        (r"\btransportation barriers?\b", r"\bno (?:reliable )?(?:ride|transportation)\b",
         r"\bdifficulty getting to (?:clinic|appointments)\b"),
        (r"\b(?:no|denies) transportation barriers?\b", _TRANSPORT_AVAILABLE),
    ),
    "financial_distress": (
        (r"\bfinancial distress\b", r"\bdifficulty affording\b", r"\bcannot afford\b", r"\bcan't afford\b"),
        (r"\bno financial distress\b", r"\bno difficulty affording\b"),
    ),
    "weight_loss": (
        (r"\bunintentional weight loss of (?:more than|over|greater than) 5\b",
         r"\b(?:significant|substantial|marked) (?:unintentional |unintended )?weight loss\b"),
        (r"\bno (?:unintentional |unintended |significant |recent )?weight loss\b",
         r"\bdenies (?:any )?(?:unintentional |unintended |recent )?weight loss\b"),
    ),
    "adl_help": (
        (r"\bneeds (?:help|assistance) with (?:bathing|dressing|activities of daily living|adls?)\b",
         r"\brequires (?:help|assistance) with (?:bathing|dressing|activities of daily living|adls?)\b",
         r"\bdependent (?:for|in|with) (?:bathing|dressing|activities of daily living|adls?)\b"),
        (r"\bindependent (?:in|with) (?:all )?(?:activities of daily living|adls?)\b",
         r"\bdoes not need (?:help|assistance) with (?:activities of daily living|adls?|bathing|dressing)\b"),
    ),
    "outside_fragmented_care": (
        (r"\bfragmented care\b", r"\bcare (?:at|from) an outside (?:hospital|facility|health system)\b",
         r"\bincomplete (?:outside )?records\b"),
        (r"\ball (?:of (?:her|his|their) )?(?:oncology )?care within this (?:health )?system\b",
         r"\bno outside (?:hospital )?records\b"),
    ),
}
NEGATION_CUES = r"(?:\bno\b|\bnot\b|\bdenies\b|\bdenied\b|\bwithout\b|\bnegative for\b|\bnever\b|\bfree of\b|\bnor\b)"
FAMILY_CUES = (
    r"(?:\bfamily history\b|\bmother\b|\bfather\b|\bbrother\b|\bsister\b|\bson\b|\bdaughter\b|\baunt\b|"
    r"\buncle\b|\bgrand(?:mother|father)\b|\bspouse\b|\bhusband\b|\bwife\b)"
)

# Background conditions (not documented columns) that drive the home medication list.
BACKGROUND_CONDITIONS = {
    "hypertension": ("essential hypertension", "I10", 0.45),
    "hyperlipidemia": ("hyperlipidemia", "E78.5", 0.40),
    "gerd": ("gastroesophageal reflux disease", "K21.9", 0.20),
    "hypothyroidism": ("hypothyroidism", "E03.9", 0.10),
    "depression": ("depressive disorder", "F32.A", 0.14),
    "osteoarthritis": ("osteoarthritis of the knees", "M17.0", 0.18),
    "insomnia": ("insomnia", "G47.00", 0.08),
    "gout": ("gout", "M10.9", 0.05),
    "glaucoma": ("open-angle glaucoma", "H40.10X0", 0.05),
    "osteoporosis": ("osteoporosis", "M81.0", 0.08),
    "bph": ("benign prostatic hyperplasia", "N40.0", 0.0),
    "allergic_rhinitis": ("allergic rhinitis", "J30.9", 0.08),
}
MEDICATIONS = {
    "diabetes": (
        ("metformin", "1000 mg tablet", "twice daily with meals"),
        ("glipizide", "5 mg tablet", "once daily before breakfast"),
        ("insulin glargine", "100 units/mL pen", "inject nightly as directed"),
        ("sitagliptin", "100 mg tablet", "once daily"),
        ("empagliflozin", "10 mg tablet", "once daily"),
    ),
    "heart_failure": (
        ("furosemide", "40 mg tablet", "once daily"),
        ("carvedilol", "12.5 mg tablet", "twice daily"),
        ("sacubitril-valsartan", "49-51 mg tablet", "twice daily"),
        ("spironolactone", "25 mg tablet", "once daily"),
    ),
    "copd": (
        ("tiotropium", "inhalation powder capsule", "inhale one capsule daily"),
        ("fluticasone-salmeterol", "250-50 mcg inhaler", "one inhalation twice daily"),
        ("albuterol", "90 mcg inhaler", "two puffs every six hours as needed"),
    ),
    "ckd": (
        ("calcitriol", "0.25 mcg capsule", "once daily"),
        ("sodium bicarbonate", "650 mg tablet", "twice daily"),
    ),
    "prior_mi": (
        ("aspirin", "81 mg tablet", "once daily"),
        ("atorvastatin", "80 mg tablet", "nightly"),
        ("metoprolol succinate", "50 mg tablet", "once daily"),
        ("clopidogrel", "75 mg tablet", "once daily"),
    ),
    "hypertension": (
        ("lisinopril", "20 mg tablet", "once daily"),
        ("amlodipine", "5 mg tablet", "once daily"),
        ("hydrochlorothiazide", "25 mg tablet", "once daily"),
        ("losartan", "50 mg tablet", "once daily"),
    ),
    "hyperlipidemia": (
        ("rosuvastatin", "10 mg tablet", "once daily"),
        ("simvastatin", "20 mg tablet", "nightly"),
        ("ezetimibe", "10 mg tablet", "once daily"),
    ),
    "gerd": (
        ("omeprazole", "20 mg capsule", "once daily before breakfast"),
        ("pantoprazole", "40 mg tablet", "once daily"),
        ("famotidine", "20 mg tablet", "twice daily"),
    ),
    "hypothyroidism": (("levothyroxine", "75 mcg tablet", "once daily on an empty stomach"),),
    "depression": (
        ("sertraline", "50 mg tablet", "once daily"),
        ("escitalopram", "10 mg tablet", "once daily"),
        ("bupropion XL", "150 mg tablet", "once daily"),
    ),
    "osteoarthritis": (("meloxicam", "7.5 mg tablet", "once daily with food"),),
    "insomnia": (("trazodone", "50 mg tablet", "nightly as needed for sleep"),),
    "gout": (("allopurinol", "300 mg tablet", "once daily"),),
    "glaucoma": (("latanoprost", "0.005% ophthalmic solution", "one drop in each eye nightly"),),
    "osteoporosis": (("alendronate", "70 mg tablet", "once weekly"),),
    "bph": (("tamsulosin", "0.4 mg capsule", "once daily at bedtime"),),
    "allergic_rhinitis": (("montelukast", "10 mg tablet", "nightly"),),
    "neuropathy": (
        ("gabapentin", "300 mg capsule", "three times daily"),
        ("duloxetine", "60 mg capsule", "once daily"),
    ),
    "incontinence": (("oxybutynin ER", "5 mg tablet", "once daily"),),
    "general": (
        ("vitamin D2 (ergocalciferol)", "50,000 unit capsule", "once weekly"),
        ("cyclobenzaprine", "5 mg tablet", "at bedtime as needed for muscle spasm"),
        ("hydroxyzine", "25 mg tablet", "at bedtime as needed for itching"),
        ("fluticasone nasal", "50 mcg spray", "one spray each nostril daily"),
        ("meclizine", "25 mg tablet", "three times daily as needed for dizziness"),
        ("potassium chloride", "20 mEq tablet", "once daily"),
        ("finasteride", "5 mg tablet", "once daily"),
    ),
}
ALLERGIES = (
    ("penicillin", "rash"), ("sulfa antibiotics", "hives"), ("codeine", "nausea"),
    ("iodinated contrast", "hives"), ("lisinopril", "cough"), ("latex", "contact dermatitis"),
    ("shellfish", "throat tightness"), ("morphine", "itching"),
)
SURGERIES = (
    "appendectomy", "cholecystectomy", "right knee arthroscopy", "inguinal hernia repair",
    "cataract extraction, left eye", "tonsillectomy in childhood", "carpal tunnel release",
    "left total hip arthroplasty", "lumbar laminectomy", "umbilical hernia repair",
    "cesarean delivery", "colonoscopy with removal of benign polyps",
)
FAMILY_HISTORY = (
    "father with coronary artery disease", "mother with hypertension", "sister with type 2 diabetes",
    "brother with asthma", "mother with osteoporosis", "father with stroke in later life",
    "maternal grandmother with dementia", "no known family history of heritable disease",
)
OCCUPATIONS = (
    "retired school teacher", "works as an electrician", "retired postal worker", "works in retail",
    "retired machinist", "works as an office manager", "retired nurse", "works in construction",
    "retired bus driver", "works as an accountant", "works in food service", "retired farmer",
    "works as a truck driver", "homemaker", "works as a hairdresser", "retired engineer",
)

# Lab name aliases for QC value detection. Short abbreviations are matched case-sensitively.
LAB_ALIASES = {
    "wbc": ("white blood cell count", "white blood cells", "white count", "leukocyte count", "wbc"),
    "hemoglobin": ("hemoglobin", "haemoglobin", "hgb"),
    "hematocrit": ("hematocrit", "hct"),
    "platelets": ("platelet count", "platelets", "platelet", "plt", "plts"),
    "neutrophils_abs": ("absolute neutrophil count", "neutrophil count", "neutrophils", "anc"),
    "lymphocytes_abs": ("absolute lymphocyte count", "lymphocyte count", "lymphocytes", "alc"),
    "sodium": ("sodium",),
    "potassium": ("potassium",),
    "chloride": ("chloride",),
    "co2": ("bicarbonate", "carbon dioxide", "co2", "bicarb", "hco3"),
    "bun": ("blood urea nitrogen", "urea nitrogen", "bun"),
    "creatinine": ("creatinine", "creat"),
    "glucose": ("glucose", "blood sugar", "sugar"),
    "calcium": ("calcium",),
    "albumin": ("albumin",),
    "bilirubin": ("total bilirubin", "bilirubin", "t bili", "tbili", "bili"),
    "ast": ("aspartate aminotransferase", "sgot", "ast"),
    "alt": ("alanine aminotransferase", "sgpt", "alt"),
    "alp": ("alkaline phosphatase", "alk phos", "alp"),
    "ldh": ("lactate dehydrogenase", "ldh"),
}
LAB_CASE_SENSITIVE_ALIASES = {
    "sodium": ("Na",), "potassium": ("K",), "chloride": ("Cl",), "calcium": ("Ca",),
    "creatinine": ("Cr",), "hemoglobin": ("Hb",), "ldh": ("LD",),
}
ECOG_ALIASES = ("ecog performance status", "ecog", "performance status")
WEIGHT_ALIASES = ("body weight", "weight", "weighs", "weighed")
VITAL_ALIASES = {
    "temperature_c": ("temperature", "temp", "febrile to", "fever of", "fever to"),
    "blood_pressure": ("blood pressure",),
    "pulse_bpm": ("heart rate", "pulse"),
    "respirations_per_min": ("respiratory rate", "respirations", "resp"),
    "spo2_pct": ("oxygen saturation", "spo2", "o2 sat", "pulse oximetry", "saturation", "sat"),
}
VITAL_CASE_SENSITIVE_ALIASES = {"blood_pressure": ("BP",), "pulse_bpm": ("HR",), "respirations_per_min": ("RR",)}
VITAL_UNIT_PATTERNS = (
    r"mm\s?hg", r"bpm", r"beats per minute", r"breaths per minute", r"breaths/min", r"/\s?min\b", r"°\s?[cf]",
    r"degrees", r"\bc\b(?=\s|$|[.,;])", r"\bf\b(?=\s|$|[.,;])",
)
LAB_UNIT_PATTERNS = (
    r"mg/dl", r"g/dl", r"k/ul", r"k/µl", r"x10\^?9/l", r"meq/l", r"mmol/l", r"u/l", r"iu/l",
    r"10\^3/ul", r"thou/ul", r"cells/ul", r"g/l",
)
WEIGHT_UNIT_PATTERNS = (r"kg\b", r"kilograms?\b", r"lbs?\b", r"pounds?\b")
