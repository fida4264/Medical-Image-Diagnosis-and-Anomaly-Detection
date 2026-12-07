"""
gemini_assistant/medical_knowledge.py
=====================================
Verified educational condition summaries and reputable medical reference registry.
Only real, authoritative public health sources (WHO, NIH/NCI/NINDS/NEI, NHS, CDC, AAD)
are stored. Never fabricates citations or URLs.
"""

from __future__ import annotations

from typing import Any, Dict, List

VERIFIED_REFERENCES: Dict[str, List[Dict[str, str]]] = {
    "brain_mri": [
        {
            "title": "Adult Central Nervous System Tumors Treatment (PDQ) - Patient Version",
            "organization": "National Cancer Institute (NIH / NCI)",
            "url": "https://www.cancer.gov/types/brain/patient/adult-brain-treatment-pdq",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
        {
            "title": "Brain Tumors",
            "organization": "National Institute of Neurological Disorders and Stroke (NINDS / NIH)",
            "url": "https://www.ninds.nih.gov/health-information/disorders/brain-and-spinal-cord-tumors",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
    ],
    "brain_ct": [
        {
            "title": "Stroke / Intracerebral Hemorrhage Information",
            "organization": "National Institute of Neurological Disorders and Stroke (NINDS / NIH)",
            "url": "https://www.ninds.nih.gov/health-information/disorders/stroke",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
    ],
    "chest_xray": [
        {
            "title": "Pneumonia",
            "organization": "World Health Organization (WHO)",
            "url": "https://www.who.int/health-topics/pneumonia",
            "review_date": "2024",
            "source_type": "International Health Agency (WHO)",
        },
        {
            "title": "Coronavirus disease (COVID-19)",
            "organization": "World Health Organization (WHO)",
            "url": "https://www.who.int/health-topics/coronavirus",
            "review_date": "2024",
            "source_type": "International Health Agency (WHO)",
        },
    ],
    "histopathology": [
        {
            "title": "Lung Cancer",
            "organization": "World Health Organization (WHO)",
            "url": "https://www.who.int/news-room/fact-sheets/detail/lung-cancer",
            "review_date": "2023",
            "source_type": "International Health Agency (WHO)",
        },
        {
            "title": "Colorectal Cancer",
            "organization": "World Health Organization (WHO)",
            "url": "https://www.who.int/news-room/fact-sheets/detail/colorectal-cancer",
            "review_date": "2023",
            "source_type": "International Health Agency (WHO)",
        },
    ],
    "retina": [
        {
            "title": "Diabetic Retinopathy",
            "organization": "National Eye Institute (NEI / NIH)",
            "url": "https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/diabetic-retinopathy",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
        {
            "title": "Glaucoma",
            "organization": "National Eye Institute (NEI / NIH)",
            "url": "https://www.nei.nih.gov/learn-about-eye-health/eye-conditions-and-diseases/glaucoma",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
    ],
    "skin": [
        {
            "title": "Skin Cancer (Including Melanoma)",
            "organization": "National Cancer Institute (NIH / NCI)",
            "url": "https://www.cancer.gov/types/skin",
            "review_date": "2024",
            "source_type": "Government Health Agency",
        },
        {
            "title": "Melanoma Skin Cancer",
            "organization": "UK National Health Service (NHS)",
            "url": "https://www.nhs.uk/conditions/melanoma-skin-cancer/",
            "review_date": "2024",
            "source_type": "National Health Service",
        },
    ],
    "ultrasound": [
        {
            "title": "Breast Cancer",
            "organization": "World Health Organization (WHO)",
            "url": "https://www.who.int/news-room/fact-sheets/detail/breast-cancer",
            "review_date": "2024",
            "source_type": "International Health Agency (WHO)",
        },
        {
            "title": "Breast Lumps and Benign Breast Conditions",
            "organization": "UK National Health Service (NHS)",
            "url": "https://www.nhs.uk/conditions/breast-lump/",
            "review_date": "2024",
            "source_type": "National Health Service",
        },
    ],
}


CONDITION_EDUCATION: Dict[str, Dict[str, str]] = {
    "glioma": {
        "overview": "Gliomas are tumors arising from glial cells in the brain or spinal cord. Grading and management depend on histopathology and molecular markers.",
        "symptoms": "Headaches, seizures, focal neurological deficits, or cognitive changes depending on location.",
        "complications": "Increased intracranial pressure, neurological impairment, or mass effect.",
        "precautions": "Seek urgent medical evaluation for new seizures, sudden weakness, vision changes, or severe worsening headache.",
        "treatments": "General categories include neurosurgical evaluation, radiation therapy, systemic/targeted therapy, and supportive care.",
        "procedures": "Diagnostic workup typically involves contrast-enhanced MRI, multidisciplinary neuro-oncology review, and biopsy/histopathology.",
    },
    "meningioma": {
        "overview": "Meningiomas are tumors originating from the meninges covering the brain and spinal cord; many are slow-growing.",
        "symptoms": "Often asymptomatic when small; larger lesions may cause headaches, visual changes, or cranial nerve symptoms.",
        "complications": "Compression of adjacent brain structures or venous sinuses.",
        "precautions": "Obtain specialist neurological/neurosurgical review; seek urgent care for acute neurological deficits.",
        "treatments": "General categories include active imaging surveillance, surgical resection, or stereotactic radiosurgery.",
        "procedures": "Contrast brain MRI and specialist consultation guide whether observation or intervention is appropriate.",
    },
    "pituitary": {
        "overview": "Pituitary tumors (commonly pituitary adenomas) develop in the pituitary gland at the base of the brain.",
        "symptoms": "Visual field changes (e.g. bitemporal hemianopsia) or hormonal imbalances depending on secretory status.",
        "complications": "Endocrine dysfunction or optic chiasm compression.",
        "precautions": "Endocrinology and ophthalmology evaluation are important; seek urgent care for sudden severe headache and vision loss.",
        "treatments": "General categories include medical endocrine therapy, transsphenoidal surgical evaluation, or targeted radiation.",
        "procedures": "Dedicated pituitary MRI, visual field testing, and serum hormone panels.",
    },
    "hemorrhage": {
        "overview": "Intracranial hemorrhage refers to bleeding within the skull or brain parenchyma, a potentially life-threatening medical emergency.",
        "symptoms": "Sudden severe headache, focal weakness, slurred speech, confusion, or reduced consciousness.",
        "complications": "Elevated intracranial pressure, herniation, or permanent neurological injury.",
        "precautions": "Any suspected acute intracranial hemorrhage requires IMMEDIATE emergency medical attention regardless of AI output.",
        "treatments": "Emergency stabilization, blood pressure control, reversal of anticoagulation if applicable, and neurosurgical assessment.",
        "procedures": "Non-contrast head CT, CT angiography, and urgent neurological monitoring.",
    },
    "covid": {
        "overview": "COVID-19 pneumonia reflects pulmonary involvement associated with SARS-CoV-2 infection.",
        "symptoms": "Fever, cough, shortness of breath, fatigue, and reduced oxygen saturation.",
        "complications": "Acute respiratory distress, secondary infection, or thromboembolic events.",
        "precautions": "Monitor breathing and oxygen levels; seek urgent care for chest pain, severe dyspnea, or confusion.",
        "treatments": "Supportive oxygen/respiratory care, antiviral or anti-inflammatory categories as determined by a physician.",
        "procedures": "Clinical examination, pulse oximetry, viral testing (PCR/antigen), and chest imaging.",
    },
    "lung_opacity": {
        "overview": "Lung opacity is a non-specific radiographic finding indicating increased attenuation in lung parenchyma (infection, fluid, atelectasis, or mass).",
        "symptoms": "Depends on underlying cause; may include cough, dyspnea, fever, or no symptoms.",
        "complications": "Depends on etiology (e.g. progressive pneumonia, effusion, or underlying malignancy).",
        "precautions": "Requires correlation with clinical history and physician review.",
        "treatments": "Directed at the underlying cause once established by a qualified clinician.",
        "procedures": "Follow-up chest radiography, chest CT, or laboratory testing as clinically indicated.",
    },
    "viral_pneumonia": {
        "overview": "Viral pneumonia is lung inflammation caused by viral pathogens affecting the alveoli and interstitium.",
        "symptoms": "Fever, dry or productive cough, dyspnea, myalgia, and fatigue.",
        "complications": "Hypoxemia, secondary bacterial pneumonia, or respiratory failure.",
        "precautions": "Seek urgent care for difficulty breathing, persistent chest pain, or cyanosis.",
        "treatments": "Supportive hydration, oxygen therapy if hypoxic, and clinician-directed antiviral therapy when indicated.",
        "procedures": "Physical exam, oxygen saturation monitoring, respiratory viral panels, and chest imaging.",
    },
    "melanoma": {
        "overview": "Melanoma is a malignant tumor of melanocytes that can metastasize if not detected and managed early.",
        "symptoms": "Changing pigmented lesion (Asymmetry, Border irregularity, Color variation, Diameter >6mm, Evolving).",
        "complications": "Local invasion and regional or distant metastasis.",
        "precautions": "Do not delay dermatology evaluation for suspicious or changing skin lesions.",
        "treatments": "General categories include surgical excision, sentinel lymph node evaluation, immunotherapy, or targeted therapy.",
        "procedures": "Dermoscopy, excisional skin biopsy, and histopathologic staging.",
    },
    "diabetic_retinopathy": {
        "overview": "Diabetic retinopathy is retinal microvascular damage caused by chronic diabetes mellitus.",
        "symptoms": "Often asymptomatic early; later floaters, blurred vision, or vision loss.",
        "complications": "Macular edema, vitreous hemorrhage, retinal detachment, or blindness.",
        "precautions": "Regular dilated eye exams and glycemic/blood pressure control are essential.",
        "treatments": "General categories include systemic metabolic control, anti-VEGF therapy, laser photocoagulation, or vitreoretinal surgery.",
        "procedures": "Dilated fundus examination, optical coherence tomography (OCT), and fluorescein angiography.",
    },
    "malignant": {
        "overview": "A malignant breast ultrasound classification suggests features potentially associated with breast malignancy, requiring specialist correlation.",
        "symptoms": "Palpable lump, skin/nipple changes, or asymptomatic screen-detected finding.",
        "complications": "Local tissue invasion or nodal/distant spread if malignant.",
        "precautions": "Prompt referral to a breast specialist / radiologist is required; still ultrasound images do not replace full diagnostic imaging.",
        "treatments": "General categories depend on biopsy pathology (surgical oncology, systemic therapy, radiation).",
        "procedures": "Diagnostic mammography, targeted breast ultrasound, and core-needle biopsy.",
    },
}


def get_verified_references(modality: str) -> List[Dict[str, str]]:
    """Return verified reputable references for a modality (never fabricated)."""
    return list(VERIFIED_REFERENCES.get(modality.lower().strip(), []))


def get_condition_knowledge(predicted_class: Optional[str], modality: str) -> Dict[str, Any]:
    """Return verified educational summary for a predicted class, or neutral fallback."""
    key = (predicted_class or "").lower().strip()
    info = CONDITION_EDUCATION.get(key)
    if info is None:
        info = {
            "overview": (
                f"The model output '{predicted_class or 'Unavailable'}' for {modality.replace('_', ' ')} "
                "is a research classification estimate requiring qualified specialist interpretation."
            ),
            "symptoms": "Symptoms depend on the underlying clinical condition and patient history.",
            "complications": "Potential complications depend on confirmed clinical diagnosis and severity.",
            "precautions": "Seek qualified medical evaluation; seek emergency care for acute or severe symptoms.",
            "treatments": "Appropriate management options are determined only after clinician confirmation.",
            "procedures": "Further diagnostic imaging, laboratory tests, or specialist examination may be considered by a physician.",
        }
    return {
        **info,
        "references": get_verified_references(modality),
    }
