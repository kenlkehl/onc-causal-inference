"""Synthetic *evaluation* language for three development populations.

Only the generator can look up these alternate renderings. Leave the
estimator, encoder, vocabulary and pretraining data entirely separate.
Each line is a paired alternative for the two possible statements in
the existing synthetic finding bank. The alternatives are deliberately
short to make the change of wording easy to audit.
"""

TEXT = {
    "brca2_mutation": """
BRCA2 testing was positive | BRCA2 testing was negative
A mutation was found in BRCA2 | No mutation was found in BRCA2
Genetics reports a BRCA2 mutation | Genetics reports no BRCA2 mutation
Molecular study detected an alteration of BRCA2 | Molecular study was negative for a BRCA2 alteration
Report notes mutated BRCA2 | Report does not identify mutated BRCA2
""",
    "er_positive": """
ER positive | ER negative
Estrogen receptor staining seen | No estrogen receptor staining
The cells express ER | The cells lack ER expression
ER staining present in tumor cells | Tumor cells did not stain for ER
Positive for estrogen receptor | Negative for estrogen receptor
""",
    "luminal_a": """
Molecular type luminal A | Molecular type other than luminal A
The lesion fits the luminal A category | The lesion falls outside the luminal A category
Testing supports luminal A | Testing excludes luminal A
Subtype assignment favors luminal A | Subtype assignment does not support luminal A
Classified as luminal type A | Not classified as luminal type A
""",
    "axillary_node_fixation": """
Axillary adenopathy with fixation | No fixation of axillary nodes
Nodes in the axilla are immobile | No immobile nodes in the axilla
Fixed axillary lymph nodes | Exam without fixed axillary lymph nodes
Exam notable for fixation of nodes under the arm | Exam negative for fixation of nodes under the arm
Axilla shows nodal fixation | Axilla without nodal fixation
""",
    "distant_metastasis": """
Distant metastatic disease seen | No distant metastatic disease seen
There is distant spread | No evidence of distant spread
Metastases noted in distant organs | Distant organs are free of metastasis
Distant sites of cancer identified | No distant sites of cancer identified
Workup reveals distant metastases | Workup negative for distant metastases
""",
    "multifocal_disease_present": """
Several tumor foci | Single tumor focus
Multiple foci of carcinoma | A solitary focus of carcinoma
Disease at more than one focus | Disease limited to one focus
Multifocal process | Unifocal process
The tumor is multifocal | The tumor is unifocal
""",
    "extensive_intraductal_component": """
EIC present | EIC absent
Significant extension within ducts seen | No significant extension within ducts
Extensive intraductal disease is identified | No extensive intraductal disease identified
Specimen positive for an extensive in situ ductal component | Specimen negative for an extensive in situ ductal component
A substantial intraductal component is seen | The intraductal component is not extensive
""",
    "skin_dimpling_present": """
Visible dimpling over breast | No visible dimpling over breast
Breast exam shows an indentation of the skin | No indentation of the skin on breast exam
There is a dimple in the overlying skin | Overlying skin without a dimple
Skin of breast is dimpled | Skin of breast is not dimpled
Inspection reveals skin dimpling | Inspection negative for skin dimpling
""",
    "malignant_pleural_effusion": """
Pleural tap positive for malignancy | Pleural tap without confirmation of malignancy
Thoracentesis establishes a malignant effusion | Malignant effusion not established on thoracentesis
Fluid from pleural tap confirms cancer | Fluid from pleural tap does not confirm cancer
Malignancy demonstrated in pleural fluid sampling | Malignancy not demonstrated in pleural fluid sampling
The drained effusion is confirmed malignant | The drained effusion is not confirmed malignant
""",
    "pd_l1_tps_low": """
PD-L1 TPS under 50% | PD-L1 TPS at least 50%
Less than half of the tumor cells express PD-L1 | Half or more of the tumor cells express PD-L1
TPS for PD-L1 falls short of fifty percent | TPS for PD-L1 reaches or exceeds fifty percent
PD-L1 TPS lower than 50 percent | PD-L1 TPS 50 percent or higher
PD-L1 tumor proportion below the 50% cutoff | PD-L1 tumor proportion meets the 50% cutoff
""",
    "pleural_invasion": """
Invasion of the pleura identified | No invasion of the pleura identified
Pathology demonstrates pleural invasion | Negative for pleural invasion on pathology
Pleura is invaded by tumor | Pleura is not invaded by tumor
Tumor extends into pleura | No extension into pleura
Specimen positive for pleural invasion | Specimen without evidence of pleural invasion
""",
    "brain_metastasis": """
MRI positive for brain mets | MRI negative for brain mets
Metastatic lesions seen on brain MRI | No metastatic lesions on brain MRI
MRI confirms spread to the brain | MRI without evidence of spread to the brain
Brain imaging shows metastases | Brain imaging negative for metastases
MR findings indicate cerebral metastasis | MR findings do not indicate cerebral metastasis
""",
    "invades_great_vessels": """
Invasion of great vessels | No invasion of great vessels
Great vessels invaded by the mass | Great vessels free of tumor invasion
The lesion extends into the great vessels | The lesion spares the great vessels
Major vessel invasion seen | Major vessel invasion not seen
Great vessel invasion documented | Negative for great vessel invasion
""",
    "mediastinal_lymphadenopathy": """
Mediastinal adenopathy | No mediastinal adenopathy
Nodes within the mediastinum are enlarged | No enlarged nodes within the mediastinum
Mediastinal lymph node enlargement identified | Mediastinal lymph node enlargement absent
Evidence of mediastinal lymphadenopathy | Negative for mediastinal lymphadenopathy
Enlargement of nodes in the mediastinum | Nodes in the mediastinum are not enlarged
""",
    "lymphadenopathy": """
Palpable supraclavicular adenopathy | No palpable supraclavicular adenopathy
Exam reveals enlarged nodes above the clavicle | Exam reveals no enlarged nodes above the clavicle
Enlarged nodes felt in supraclavicular area | No enlarged nodes felt in supraclavicular area
Supraclavicular lymphadenopathy on palpation | Palpation without supraclavicular lymphadenopathy
Clinically enlarged nodes palpable above clavicle | No clinically enlarged nodes palpable above clavicle
""",
    "superior_vena_cava_syndrome": """
Swollen face and prominent neck veins | Neither a swollen face nor prominent neck veins
Facial edema with neck vein distention | No facial edema or neck vein distention
Exam shows facial swelling and neck venous engorgement | Exam negative for facial swelling or neck venous engorgement
Face appears puffy and veins in the neck distended | Face is not puffy and veins in the neck are not distended
Distended neck veins associated with facial edema | No distended neck veins and no edema of the face
""",
    "consensus_molecular_subtype_cms2": """
Molecular subtype CMS2 | Non-CMS2 molecular subtype
Tumor belongs to CMS2 | Tumor does not belong to CMS2
Classified as consensus molecular subtype two | Not classified as consensus molecular subtype two
CMS classification is type 2 | CMS classification other than type 2
Profile assigned to CMS2 | Profile excludes a CMS2 assignment
""",
    "microsatellite_instability_high": """
MSI high | Not MSI high
Testing positive for high level microsatellite instability | Testing negative for high level microsatellite instability
MSI-H phenotype identified | No MSI-H phenotype identified
High degree of microsatellite instability present | No high degree of microsatellite instability
Testing confirms high MSI | Testing does not show high MSI
""",
    "ras_mutation_present": """
RAS mutant | No RAS mutation found
Mutation in RAS present | Mutation in RAS absent
Tumor is positive for a RAS mutation | Tumor is negative for a RAS mutation
Molecular testing shows mutated RAS | Molecular testing shows no mutated RAS
A RAS variant is detected | No RAS variant is detected
""",
    "liver_metastasis": """
Hepatic metastasis seen | No hepatic metastasis
Evidence of spread to the liver | No evidence of spread to the liver
Liver positive for metastatic disease | Liver free of metastatic disease
Metastatic involvement of liver | No metastatic involvement of liver
Cancer has metastasized to liver | Cancer has not metastasized to liver
""",
    "sacral_bone_invasion": """
Sacral cortex eroded by tumor on CT | Sacral cortex intact on CT
CT demonstrates erosion into sacral cortex | CT negative for erosion into sacral cortex
The mass erodes cortical bone of the sacrum | No erosion of cortical bone of the sacrum by the mass
Tumor related sacral cortical erosion seen | No tumor related sacral cortical erosion seen
CT shows cortical erosion at the sacrum from tumor | CT confirms preserved sacral cortex without erosion
""",
    "sphincter_involvement": """
Sphincter involvement seen | No sphincter involvement
The lesion extends to the sphincter | The lesion spares the sphincter
Cancer involves the sphincter complex | Cancer does not involve the sphincter complex
Sphincter positive for tumor | Sphincter free of tumor
Tumor extension into sphincter | No extension into sphincter
""",
    "circumferential_spread": """
Circumferential involvement | No circumferential involvement
Lesion spans the circumference | Lesion does not span the circumference
Growth is circumferential | Growth is not circumferential
Tumor encircles the lumen | Tumor does not encircle the lumen
Disease extending around the entire circumference | Disease does not extend around the entire circumference
""",
    "mucous_discharge": """
Reports rectal mucus | Denies rectal mucus
Mucus passed per rectum | No mucus passed per rectum
Describes mucous drainage from rectum | No mucous drainage from rectum by history
History positive for rectal mucus discharge | History negative for rectal mucus discharge
Endorses passage of mucus from the rectum | Denies passage of mucus from the rectum
""",
}
