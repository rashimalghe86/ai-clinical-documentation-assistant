import re
import uuid
import json
from datetime import datetime

import streamlit as st
import spacy
from transformers import pipeline


# ---------- LOAD MODELS (only once) ----------

@st.cache_resource
def load_models():
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    nlp = spacy.load("en_core_web_sm")
    return summarizer, nlp


summarizer, nlp = load_models()


# ---------- CONFIG: DIAGNOSES & MEDICATIONS ----------

# Canonical diagnosis name -> list of phrases to detect
DIAG_PATTERNS = {
    # metabolic / endocrine
    "diabetes": [
        "diabetes",
        "type 2 diabetes",
        "type ii diabetes",
        "type i diabetes",
        "type 1 diabetes",
        "diabetic",
    ],
    "hypertension": [
        "hypertension",
        "high blood pressure",
        "htn",
    ],

    # respiratory / infection
    "pneumonia": [
        "pneumonia",
        "lung infection",
        "lower respiratory tract infection",
    ],
    "copd": [
        "copd",
        "chronic obstructive pulmonary disease",
    ],
    "asthma": [
        "asthma",
        "bronchial asthma",
    ],
    "covid-19": [
        "covid",
        "covid-19",
        "sars-cov-2 infection",
        "coronavirus infection",
    ],

    # cardiac
    "myocardial infarction": [
        "myocardial infarction",
        "mi",
        "stemi",
        "nstemi",
        "heart attack",
    ],
    "heart failure": [
        "heart failure",
        "congestive heart failure",
        "chf",
    ],
    "chest pain": [
        "chest pain",
        "angina",
    ],
    "shortness of breath": [
        "shortness of breath",
        "sob",
        "dyspnea",
        "dyspnoea",
    ],

    # sepsis / systemic
    "sepsis": [
        "sepsis",
        "septic shock",
        "septicemia",
        "septicaemia",
    ],

    # neuro / stroke
    "stroke": [
        "stroke",
        "cva",
        "cerebrovascular accident",
    ],

    # renal
    "acute kidney injury": [
        "acute kidney injury",
        "aki",
        "acute renal failure",
    ],

    # infections
    "urinary tract infection": [
        "urinary tract infection",
        "uti",
        "bladder infection",
    ],

    # hematology
    "anemia": [
        "anemia",
        "anaemia",
        "low hemoglobin",
        "low haemoglobin",
    ],
}

# Medication name or class -> list of phrases to detect
MED_PATTERNS = {
    # antiplatelets
    "aspirin": ["aspirin", "asa"],
    "clopidogrel": ["clopidogrel", "plavix"],
    "antiplatelet": ["antiplatelet"],

    # anticoagulants
    "heparin": ["heparin"],
    "enoxaparin": ["enoxaparin", "clexane"],
    "warfarin": ["warfarin"],
    "apixaban": ["apixaban", "eliquis"],
    "rivaroxaban": ["rivaroxaban", "xarelto"],
    "dabigatran": ["dabigatran", "pradaxa"],
    "anticoagulant": ["anticoagulant", "anticoagulation"],

    # beta-blockers
    "beta blocker": [
        "beta blocker",
        "metoprolol",
        "bisoprolol",
        "carvedilol",
        "atenolol",
        "nebivolol",
    ],

    # ace inhibitors
    "ace inhibitor": [
        "ace inhibitor",
        "ramipril",
        "lisinopril",
        "enalapril",
        "perindopril",
        "captopril",
    ],

    # arbs
    "arb": [
        "arb",
        "losartan",
        "valsartan",
        "candesartan",
        "irbesartan",
        "olmesartan",
    ],

    # statins
    "statin": [
        "atorvastatin",
        "simvastatin",
        "rosuvastatin",
        "pravastatin",
        "statin",
    ],

    # diabetes meds
    "insulin": ["insulin"],
    "oral hypoglycemic": [
        "metformin",
        "glimepiride",
        "gliclazide",
        "sitagliptin",
        "dapagliflozin",
        "empagliflozin",
    ],

    # diuretics
    "diuretic": [
        "furosemide",
        "lasix",
        "hydrochlorothiazide",
        "spironolactone",
        "bumetanide",
    ],

    # antibiotics
    "antibiotic": [
        "antibiotic",
        "antibiotics",
        "amoxicillin",
        "co-amoxiclav",
        "augmentin",
        "ceftriaxone",
        "cefuroxime",
        "azithromycin",
        "piperacillin",
        "tazobactam",
        "piperacillin-tazobactam",
        "ciprofloxacin",
    ],

    # bronchodilators
    "bronchodilator": [
        "salbutamol",
        "albuterol",
        "ipratropium",
        "formoterol",
    ],

    # steroids
    "steroid": [
        "prednisolone",
        "prednisone",
        "dexamethasone",
        "hydrocortisone",
    ],
}

# Words/phrases that indicate negation
NEGATION_TRIGGERS = [
    "no ",
    "denies ",
    "denied ",
    "without ",
    "not ",
    "negative for ",
]


def is_negated(sentence_text: str, match_start: int) -> bool:
    """
    Simple negation detector:
    Looks 25 characters before phrase to check for negation words.
    """
    window_start = max(0, match_start - 25)
    window = sentence_text[window_start:match_start]
    return any(neg in window for neg in NEGATION_TRIGGERS)


def extract_entities(note: str):
    """
    More advanced extraction:
    - Works sentence by sentence
    - Handles simple negation ('no chest pain', 'denies dyspnea')
    - Uses pattern dictionaries with synonyms
    Returns: (diagnoses, medications)
    """
    doc = nlp(note)
    diagnoses = set()
    meds = set()

    # Process sentence by sentence (better for negation)
    for sent in doc.sents:
        s = sent.text.lower()

        # ---- DIAGNOSES ----
        for diag_name, patterns in DIAG_PATTERNS.items():
            for pat in patterns:
                idx = s.find(pat)
                if idx != -1:
                    # skip if negated
                    if is_negated(s, idx):
                        continue
                    diagnoses.add(diag_name)

        # ---- MEDICATIONS ----
        for med_name, patterns in MED_PATTERNS.items():
            for pat in patterns:
                if pat in s:
                    meds.add(med_name)

    return list(diagnoses), list(meds)


# ---------- ADVANCED VITALS EXTRACTION ----------


def extract_vitals(note: str):
    text = note.lower()
    vitals = {}

    # Blood Pressure: "blood pressure 120/80", "BP: 130/90 mmHg"
    bp_match = re.search(
        r"(?:blood pressure|bp)\s*[:\-]?\s*(\d{2,3}/\d{2,3})",
        text,
    )
    if bp_match:
        vitals["blood_pressure"] = bp_match.group(1)

    # Heart Rate / Pulse: "heart rate 110", "HR: 95", "pulse 100"
    hr_match = re.search(
        r"(?:heart rate|hr|pulse)\s*[:\-]?\s*(\d{2,3})",
        text,
    )
    if hr_match:
        vitals["heart_rate"] = hr_match.group(1)

    # Respiratory Rate: "respiratory rate 22", "RR: 18"
    rr_match = re.search(
        r"(?:respiratory rate|rr)\s*[:\-]?\s*(\d{1,2})",
        text,
    )
    if rr_match:
        vitals["resp_rate"] = rr_match.group(1)

    # SpO2 / O2 Sat: "oxygen saturation 92%", "SpO2 94%", "O2 sat 90%"
    spo2_match = re.search(
        r"(?:oxygen saturation|spo2|o2 sat)\s*[:\-]?\s*(\d{2,3})\s*%?",
        text,
    )
    if spo2_match:
        vitals["spo2"] = spo2_match.group(1)

    # Temperature: "temperature 38.5", "temp: 37.2 °c", "38.5°c"
    temp_match = re.search(
        r"(?:temperature|temp)\s*[:\-]?\s*(\d{2,3}\.?\d*)",
        text,
    )
    if not temp_match:
        # fallback: any number followed by °c or c
        temp_match = re.search(
            r"(\d{2,3}\.?\d*)\s*°?\s*c",
            text,
        )
    if temp_match:
        vitals["temperature"] = temp_match.group(1)

    return vitals


# ---------- ICD-10 MAPPING ----------

ICD10_MAP = {
    # metabolic / endocrine
    "diabetes": "E11.9",  # Type 2 diabetes mellitus without complications

    # blood pressure
    "hypertension": "I10",  # Essential (primary) hypertension

    # respiratory / infection
    "pneumonia": "J18.9",  # Pneumonia, unspecified organism
    "copd": "J44.9",  # Chronic obstructive pulmonary disease, unspecified
    "asthma": "J45.9",  # Asthma, unspecified
    "covid-19": "U07.1",  # COVID-19, virus identified

    # cardiac
    "myocardial infarction": "I21.9",  # Acute myocardial infarction, unspecified
    "heart failure": "I50.9",  # Heart failure, unspecified
    "chest pain": "R07.9",  # Chest pain, unspecified
    "shortness of breath": "R06.02",  # Shortness of breath

    # sepsis / systemic
    "sepsis": "A41.9",  # Sepsis, unspecified organism

    # neuro / stroke
    "stroke": "I64",  # Stroke, not specified as hemorrhage or infarction

    # renal
    "acute kidney injury": "N17.9",  # Acute kidney failure, unspecified

    # infections
    "urinary tract infection": "N39.0",  # Urinary tract infection, site not specified

    # hematology
    "anemia": "D64.9",  # Anemia, unspecified
}


def suggest_icd10(diagnoses):
    suggestions = []

    for diag in diagnoses:
        key = diag.lower()
        if key in ICD10_MAP:
            suggestions.append({"diagnosis": diag, "icd10": ICD10_MAP[key]})

    # Remove duplicates
    unique = {(d["diagnosis"], d["icd10"]): d for d in suggestions}
    return list(unique.values())


# ---------- FHIR-LIKE BUNDLE BUILDER ----------


def build_fhir_bundle(note_id, note_text, summary, diagnoses, meds, vitals, icd_suggestions):
    bundle_id = str(uuid.uuid4())

    # Conditions
    conditions = []
    for item in icd_suggestions:
        conditions.append(
            {
                "resourceType": "Condition",
                "id": str(uuid.uuid4()),
                "code": {
                    "coding": [
                        {
                            "system": "http://hl7.org/fhir/sid/icd-10",
                            "code": item["icd10"],
                            "display": item["diagnosis"],
                        }
                    ],
                    "text": item["diagnosis"],
                },
            }
        )

    # Medications
    medication_statements = []
    for med in meds:
        medication_statements.append(
            {
                "resourceType": "MedicationStatement",
                "id": str(uuid.uuid4()),
                "medicationCodeableConcept": {"text": med},
            }
        )

    # Vitals as Observations
    observation_vitals = []
    for key, value in vitals.items():
        observation_vitals.append(
            {
                "resourceType": "Observation",
                "id": str(uuid.uuid4()),
                "code": {"text": key},
                "valueString": value,
            }
        )

    # Composition (note + summary)
    document = {
        "resourceType": "Composition",
        "id": str(uuid.uuid4()),
        "date": datetime.utcnow().isoformat(),
        "title": "AI-Processed Clinical Note",
        "section": [
            {
                "title": "Original Note",
                "text": {"status": "generated", "div": note_text},
            },
            {
                "title": "Summary",
                "text": {"status": "generated", "div": summary},
            },
        ],
    }

    bundle = {
        "resourceType": "Bundle",
        "id": bundle_id,
        "type": "collection",
        "entry": [{"resource": document}]
        + [{"resource": c} for c in conditions]
        + [{"resource": m} for m in medication_statements]
        + [{"resource": o} for o in observation_vitals],
    }

    return bundle


# ---------- STREAMLIT UI ----------

st.title("🩺 AI-Driven Clinical Documentation Assistant")

default_note = """
55-year-old male with history of type 2 diabetes and hypertension 
presents with chest pain and shortness of breath. 
Blood pressure 150/90, heart rate 110 bpm, oxygen saturation 92%.
Started on aspirin and heparin.
"""

note = st.text_area("Paste clinical note here:", value=default_note, height=220)

if st.button("Analyze"):
    if not note.strip():
        st.warning("Please paste a clinical note first.")
    else:
        with st.spinner("Analyzing note with AI..."):
            # summarise
            summary = summarizer(
                note,
                max_length=60,
                min_length=20,
                do_sample=False,
            )[0]["summary_text"]

            # entities, vitals, icd
            diagnoses, meds = extract_entities(note)
            vitals = extract_vitals(note)
            icd_suggestions = suggest_icd10(diagnoses)

            # FHIR-like bundle
            bundle = build_fhir_bundle(
                note_id="1",
                note_text=note,
                summary=summary,
                diagnoses=diagnoses,
                meds=meds,
                vitals=vitals,
                icd_suggestions=icd_suggestions,
            )

        st.subheader("📝 Summary")
        st.write(summary)

        st.subheader("📋 Diagnoses")
        st.write(diagnoses if diagnoses else "None detected")

        st.subheader("💊 Medications")
        st.write(meds if meds else "None detected")

        st.subheader("📊 Vitals")
        st.write(vitals if vitals else "None detected")

        st.subheader("🧾 ICD-10 Suggestions")
        st.write(icd_suggestions if icd_suggestions else "No suggestions")

        st.subheader("📦 FHIR-like JSON Bundle")
        st.json(bundle)
