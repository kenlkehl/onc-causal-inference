"""Clinical contexts (spec sections 2 and 3).

Each context fixes the patient population (age, sex mix, disease features),
the comparison (recorded in ``context.json``, never written in notes), the
rare stratum used by mechanism S3, and the drug and brand names that QC
forbids in its notes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureSpec:
    """One context-specific disease feature.

    ``kind`` is ``categorical`` (``levels``/``probs``; ordered when
    ``burden_shift`` is non-zero, so higher disease burden moves patients to
    later levels), ``binary`` (written as present or explicitly absent), or
    ``numeric`` (log-normal when ``log_normal``).
    """

    name: str
    kind: str
    label: str
    terms: tuple[str, ...]
    note_type: str = "hp"
    levels: tuple[str, ...] = ()
    probs: tuple[float, ...] = ()
    level_patterns: dict[str, tuple[str, ...]] = field(default_factory=dict)
    burden_shift: float = 0.0
    prob: float = 0.0
    mean: float = 0.0
    sd: float = 1.0
    lo: float = 0.0
    hi: float = 0.0
    decimals: int = 0
    unit: str = ""
    log_normal: bool = False
    present_text: str = ""
    absent_text: str = ""


@dataclass(frozen=True)
class ContextSpec:
    key: str
    cancer: str
    setting: str
    comparison: tuple[str, str]
    outcome_label: str
    age_mean: float
    age_sd: float
    age_lo: int
    age_hi: int
    male_fraction: float
    features: tuple[FeatureSpec, ...]
    rare_stratum: tuple[str, str]
    forbidden_terms: tuple[str, ...]
    icd10: str
    thrombocytopenia_shift: float = 0.0
    neutropenia_shift: float = 0.0

    def feature(self, name: str) -> FeatureSpec:
        for spec in self.features:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def question(self) -> dict[str, str]:
        """The clinical question given to methods in ``context.json``."""

        return {
            "cancer": self.cancer,
            "setting": self.setting,
            "treatment": self.comparison[0],
            "comparator": self.comparison[1],
            "outcome": self.outcome_label,
        }


def _stage(name: str, prefix: str, levels: tuple[str, ...], probs: tuple[float, ...],
           shift: float, note: str = "imaging", label: str | None = None) -> FeatureSpec:
    patterns = {lvl: (rf"\b[cpy]?{prefix}{lvl[len(prefix):]}\b",) for lvl in levels}
    return FeatureSpec(name=name, kind="categorical", label=label or f"{prefix} stage",
                       terms=(), note_type=note, levels=levels, probs=probs,
                       level_patterns=patterns, burden_shift=shift)


def _ann_arbor(levels: tuple[str, ...], probs: tuple[float, ...], shift: float) -> FeatureSpec:
    roman = {"I": "(?:I|1)", "II": "(?:II|2)", "III": "(?:III|3)", "IV": "(?:IV|4)"}
    patterns = {}
    for lvl in levels:
        base = lvl.rstrip("AB")
        suffix = lvl[len(base):]
        patterns[lvl] = (rf"\bstage\s*{roman[base]}{suffix}\b",)
    return FeatureSpec(name="stage", kind="categorical", label="stage", terms=(),
                       note_type="imaging", levels=levels, probs=probs,
                       level_patterns=patterns, burden_shift=shift)


def _binary(name: str, label: str, prob: float, terms: tuple[str, ...], present: str,
            absent: str, note: str = "hp") -> FeatureSpec:
    return FeatureSpec(name=name, kind="binary", label=label, terms=terms, note_type=note,
                       prob=prob, present_text=present, absent_text=absent)


def _categorical(name: str, label: str, levels: tuple[str, ...], probs: tuple[float, ...],
                 patterns: dict[str, tuple[str, ...]], note: str = "pathology",
                 shift: float = 0.0) -> FeatureSpec:
    return FeatureSpec(name=name, kind="categorical", label=label, terms=(), note_type=note,
                       levels=levels, probs=probs, level_patterns=patterns, burden_shift=shift)


_TNM_T = ("T1", "T2", "T3", "T4")
_TNM_N3 = ("N0", "N1", "N2", "N3")

CONTEXTS: dict[str, ContextSpec] = {}


def _register(spec: ContextSpec) -> None:
    CONTEXTS[spec.key] = spec


_register(ContextSpec(
    key="hnscc",
    cancer="head and neck squamous cell carcinoma",
    setting="locally advanced, definitive treatment",
    comparison=("concurrent cisplatin with radiotherapy", "cetuximab with radiotherapy"),
    outcome_label="death or locoregional failure within two years",
    age_mean=61, age_sd=9, age_lo=35, age_hi=85, male_fraction=0.78,
    features=(
        _categorical("primary_site", "primary site",
                     ("oropharynx", "larynx", "oral cavity", "hypopharynx"),
                     (0.52, 0.24, 0.18, 0.06),
                     {"oropharynx": (r"oropharyn", r"tonsil", r"base of tongue"),
                      "larynx": (r"laryn", r"glottic"),
                      "oral cavity": (r"oral cavity", r"oral tongue", r"floor of mouth"),
                      "hypopharynx": (r"hypopharyn", r"pyriform")}),
        _categorical("p16", "p16 status", ("positive", "negative"), (0.45, 0.55),
                     {"positive": (r"p16[\s:-]*(?:ihc[\s:-]*)?(?:status[\s:-]*)?(?:is\s+)?(?:strongly\s+)?positive", r"p16\s*\+", r"positive for p16"),
                      "negative": (r"p16[\s:-]*(?:ihc[\s:-]*)?(?:status[\s:-]*)?(?:is\s+)?negative", r"p16\s*-(?!\w)", r"negative for p16")}),
        _stage("t_stage", "T", _TNM_T, (0.10, 0.30, 0.35, 0.25), 0.6),
        _stage("n_stage", "N", _TNM_N3, (0.20, 0.20, 0.50, 0.10), 0.5),
    ),
    rare_stratum=("primary_site", "hypopharynx"),
    forbidden_terms=("cisplatin", "cetuximab", "erbitux", "platinol"),
    icd10="C10.9",
))

_register(ContextSpec(
    key="dlbcl",
    cancer="diffuse large B-cell lymphoma",
    setting="newly diagnosed, older adults",
    comparison=("full-dose R-CHOP", "R-mini-CHOP"),
    outcome_label="death or progression within two years",
    age_mean=72, age_sd=7, age_lo=60, age_hi=92, male_fraction=0.55,
    features=(
        _ann_arbor(("I", "II", "III", "IV"), (0.12, 0.20, 0.25, 0.43), 0.6),
        FeatureSpec(name="extranodal_sites", kind="numeric", label="extranodal sites",
                    terms=("extranodal",), note_type="imaging", mean=0.9, sd=1.0, lo=0, hi=5,
                    decimals=0),
        _binary("bulky", "bulky disease", 0.25, ("bulky",), "bulky disease (largest mass over 7.5 cm)",
                "no bulky disease", note="imaging"),
        _categorical("cell_of_origin", "cell of origin", ("GCB", "non-GCB"), (0.55, 0.45),
                     {"GCB": (r"(?<!non-)(?<!non )\bGCB\b", r"germinal cent(?:er|re) B"),
                      "non-GCB": (r"non-?\s?GCB", r"\bABC\b", r"activated B")}),
        _binary("myc_rearranged", "MYC rearrangement", 0.06, ("MYC",),
                "MYC rearrangement detected by FISH", "no MYC rearrangement by FISH",
                note="pathology"),
    ),
    rare_stratum=("myc_rearranged", "present"),
    forbidden_terms=("rituximab", "r-chop", "chop", "cyclophosphamide", "doxorubicin",
                     "vincristine", "prednisone", "mini-chop", "rituxan", "adriamycin"),
    icd10="C83.30",
))

_register(ContextSpec(
    key="mesothelioma",
    cancer="pleural mesothelioma",
    setting="unresectable, first line",
    comparison=("nivolumab with ipilimumab", "platinum with pemetrexed"),
    outcome_label="death within 18 months",
    age_mean=72, age_sd=8, age_lo=45, age_hi=90, male_fraction=0.80,
    features=(
        _categorical("histology", "histology", ("epithelioid", "biphasic", "sarcomatoid"),
                     (0.74, 0.20, 0.06),
                     {"epithelioid": (r"epithelioid",), "biphasic": (r"biphasic",),
                      "sarcomatoid": (r"sarcomatoid",)}),
        _ann_arbor(("I", "II", "III", "IV"), (0.15, 0.15, 0.40, 0.30), 0.5),
        _binary("asbestos", "asbestos exposure", 0.70, ("asbestos",),
                "occupational asbestos exposure", "no known asbestos exposure"),
        _binary("pleural_effusion", "pleural effusion", 0.60, ("effusion",),
                "pleural effusion on imaging", "no pleural effusion", note="imaging"),
    ),
    rare_stratum=("histology", "sarcomatoid"),
    forbidden_terms=("nivolumab", "ipilimumab", "opdivo", "yervoy", "pemetrexed", "alimta",
                     "cisplatin", "carboplatin", "platinum"),
    icd10="C45.0",
))

_register(ContextSpec(
    key="aml_older",
    cancer="acute myeloid leukemia",
    setting="newly diagnosed, age 65 or older",
    comparison=("intensive induction (7+3)", "venetoclax with azacitidine"),
    outcome_label="death within one year",
    age_mean=73, age_sd=5, age_lo=65, age_hi=90, male_fraction=0.58,
    features=(
        _categorical("eln_risk", "ELN 2022 risk", ("favorable", "intermediate", "adverse"),
                     (0.20, 0.30, 0.50),
                     {"favorable": (r"favou?rable",), "intermediate": (r"intermediate",),
                      "adverse": (r"adverse",)}, shift=0.4),
        _binary("tp53", "TP53 mutation", 0.07, ("TP53",), "TP53 mutation detected",
                "no TP53 mutation detected", note="pathology"),
        _binary("secondary_aml", "secondary AML", 0.30, ("secondary", "antecedent", "MDS"),
                "secondary AML arising from prior myelodysplastic syndrome",
                "no antecedent myelodysplastic syndrome"),
        FeatureSpec(name="marrow_blasts", kind="numeric", label="bone marrow blasts",
                    terms=("blast",), note_type="pathology", mean=45, sd=0.45, lo=20, hi=95,
                    decimals=0, unit="%", log_normal=True),
    ),
    rare_stratum=("tp53", "present"),
    forbidden_terms=("cytarabine", "daunorubicin", "idarubicin", "7+3", "venetoclax",
                     "venclexta", "azacitidine", "vidaza", "decitabine", "hypomethylating"),
    icd10="C92.00",
    thrombocytopenia_shift=1.0,
    neutropenia_shift=1.0,
))

_register(ContextSpec(
    key="anal_scc",
    cancer="anal squamous cell carcinoma",
    setting="localized, definitive chemoradiation",
    comparison=("chemoradiation with mitomycin and 5-FU", "chemoradiation with cisplatin and 5-FU"),
    outcome_label="colostomy, recurrence, or death within three years",
    age_mean=61, age_sd=10, age_lo=30, age_hi=88, male_fraction=0.35,
    features=(
        _stage("t_stage", "T", _TNM_T, (0.15, 0.45, 0.25, 0.15), 0.6),
        _stage("n_stage", "N", ("N0", "N1"), (0.50, 0.50), 0.5),
        _binary("hiv", "HIV infection", 0.06, ("HIV",), "HIV infection, on antiretroviral therapy",
                "HIV negative"),
    ),
    rare_stratum=("hiv", "present"),
    forbidden_terms=("mitomycin", "5-fu", "fluorouracil", "capecitabine", "cisplatin"),
    icd10="C21.0",
))

_register(ContextSpec(
    key="sarcoma",
    cancer="soft-tissue sarcoma",
    setting="advanced, first line",
    comparison=("doxorubicin", "doxorubicin with ifosfamide"),
    outcome_label="death within 18 months",
    age_mean=56, age_sd=14, age_lo=20, age_hi=88, male_fraction=0.50,
    features=(
        _categorical("subtype", "histologic subtype",
                     ("leiomyosarcoma", "liposarcoma", "undifferentiated pleomorphic sarcoma",
                      "synovial sarcoma", "angiosarcoma"),
                     (0.31, 0.26, 0.28, 0.10, 0.05),
                     {"leiomyosarcoma": (r"leiomyosarcoma",), "liposarcoma": (r"liposarcoma",),
                      "undifferentiated pleomorphic sarcoma": (r"undifferentiated pleomorphic", r"\bUPS\b"),
                      "synovial sarcoma": (r"synovial",), "angiosarcoma": (r"angiosarcoma",)}),
        _categorical("grade", "FNCLCC grade", ("1", "2", "3"), (0.15, 0.35, 0.50),
                     {"1": (r"grade\s*(?:1|I)\b",), "2": (r"grade\s*(?:2|II)\b",),
                      "3": (r"grade\s*(?:3|III)\b",)}, shift=0.4),
        FeatureSpec(name="tumor_size_cm", kind="numeric", label="largest tumor dimension",
                    terms=("cm", "mass", "tumor", "lesion"), note_type="imaging", mean=9.0,
                    sd=0.45, lo=2, hi=35, decimals=1, unit="cm", log_normal=True),
    ),
    rare_stratum=("subtype", "angiosarcoma"),
    forbidden_terms=("doxorubicin", "adriamycin", "ifosfamide", "mesna", "olaratumab"),
    icd10="C49.9",
))

_register(ContextSpec(
    key="net",
    cancer="well-differentiated neuroendocrine tumor",
    setting="advanced, progressing",
    comparison=("capecitabine with temozolomide", "peptide receptor radionuclide therapy"),
    outcome_label="progression or death within two years",
    age_mean=62, age_sd=11, age_lo=25, age_hi=88, male_fraction=0.50,
    features=(
        _categorical("primary_site", "primary site",
                     ("small bowel", "pancreas", "rectum", "lung", "unknown primary"),
                     (0.35, 0.35, 0.10, 0.15, 0.05),
                     {"small bowel": (r"small bowel", r"ileum", r"ileal", r"midgut"),
                      "pancreas": (r"pancrea",), "rectum": (r"rect",),
                      "lung": (r"lung", r"bronch"), "unknown primary": (r"unknown primary",)}),
        _categorical("grade", "WHO grade", ("G1", "G2", "G3"), (0.40, 0.53, 0.07),
                     {"G1": (r"\bG1\b", r"grade\s*1\b"), "G2": (r"\bG2\b", r"grade\s*2\b"),
                      "G3": (r"\bG3\b", r"grade\s*3\b")}, shift=0.3),
        FeatureSpec(name="ki67", kind="numeric", label="Ki-67 index", terms=("ki-67", "ki67", "mib"),
                    note_type="pathology", mean=6.0, sd=0.7, lo=1, hi=40, decimals=0, unit="%",
                    log_normal=True),
        _categorical("sstr_imaging", "somatostatin receptor imaging", ("positive", "negative"),
                     (0.85, 0.15),
                     {"positive": (r"(?:avid|positive|uptake)",), "negative": (r"(?:non-?avid|negative|no uptake)",)},
                     note="imaging"),
    ),
    rare_stratum=("grade", "G3"),
    forbidden_terms=("capecitabine", "temozolomide", "captem", "lutathera", "lutetium",
                     "lu-177", "177lu", "prrt", "peptide receptor", "octreotide", "lanreotide"),
    icd10="C7A.8",
))

_register(ContextSpec(
    key="hodgkin",
    cancer="classical Hodgkin lymphoma",
    setting="advanced stage, first line",
    comparison=("ABVD", "brentuximab vedotin with AVD"),
    outcome_label="progression or death within three years",
    age_mean=36, age_sd=13, age_lo=18, age_hi=80, male_fraction=0.55,
    features=(
        _ann_arbor(("IIB", "III", "IV"), (0.20, 0.35, 0.45), 0.5),
        _binary("b_symptoms", "B symptoms", 0.40, ("B symptoms", "night sweats", "fevers"),
                "B symptoms (drenching night sweats, fevers)", "no B symptoms"),
        _binary("bulky", "bulky mediastinal disease", 0.30, ("bulky",),
                "bulky mediastinal mass", "no bulky disease", note="imaging"),
        _binary("marrow_involvement", "bone marrow involvement", 0.06, ("marrow",),
                "bone marrow involvement on biopsy", "no bone marrow involvement",
                note="pathology"),
    ),
    rare_stratum=("marrow_involvement", "present"),
    forbidden_terms=("abvd", "doxorubicin", "bleomycin", "vinblastine", "dacarbazine",
                     "brentuximab", "adcetris", "bv-avd", "avd"),
    icd10="C81.90",
))

_register(ContextSpec(
    key="cll",
    cancer="chronic lymphocytic leukemia",
    setting="first line, treatment indicated",
    comparison=("BTK inhibitor", "venetoclax with obinutuzumab"),
    outcome_label="progression or death within three years",
    age_mean=70, age_sd=9, age_lo=40, age_hi=92, male_fraction=0.65,
    features=(
        _categorical("ighv", "IGHV status", ("mutated", "unmutated"), (0.45, 0.55),
                     {"mutated": (r"(?<!un)mutated",), "unmutated": (r"unmutated",)}),
        _binary("del17p", "del(17p)", 0.07, ("17p",), "del(17p) detected by FISH",
                "no del(17p) by FISH", note="pathology"),
        _categorical("rai_stage", "Rai stage", ("0", "I", "II", "III", "IV"),
                     (0.20, 0.30, 0.25, 0.15, 0.10),
                     {"0": (r"rai\s*(?:stage\s*)?0\b",), "I": (r"rai\s*(?:stage\s*)?(?:I|1)\b",),
                      "II": (r"rai\s*(?:stage\s*)?(?:II|2)\b",),
                      "III": (r"rai\s*(?:stage\s*)?(?:III|3)\b",),
                      "IV": (r"rai\s*(?:stage\s*)?(?:IV|4)\b",)}, shift=0.4),
    ),
    rare_stratum=("del17p", "present"),
    forbidden_terms=("ibrutinib", "acalabrutinib", "zanubrutinib", "venetoclax", "obinutuzumab",
                     "venclexta", "imbruvica", "calquence"),
    icd10="C91.10",
))
