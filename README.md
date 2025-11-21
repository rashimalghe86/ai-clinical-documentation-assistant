# 🏥 AI-Driven Clinical Documentation Assistant  
### ✨ NLP • Clinical Text Summarization • ICD-10 Auto-Coding • Vitals Extraction • FHIR-like Output

This project is an **end-to-end Clinical NLP system** that processes raw clinical notes and automatically generates:

- ✔️ **Summaries of clinical notes** using Transformer models  
- ✔️ **Structured medical entities** (diagnoses, medications, vitals)  
- ✔️ **Automatic ICD-10 code suggestions**  
- ✔️ **FHIR-like JSON data bundles** for EHR integration  
- ✔️ **A Streamlit Web App** for clinicians & analysts  


---

## 🚀 **Project Features**

### 🔹 1. Clinical Note Summarization  
Uses a Transformer (BART-large) model to create concise, clinically relevant summaries.

### 🔹 2. Diagnosis & Medication Extraction (Advanced NLP)
- Detects conditions like diabetes, hypertension, pneumonia, MI, COPD, asthma, sepsis  
- Detects common medication classes (antibiotics, heparin, ACE inhibitors, bronchodilators)  
- Handles **negation**, e.g.,  
  - “no chest pain” → NOT extracted  
  - “denies dyspnea” → NOT extracted  

### 🔹 3. Vital Signs Extraction  
Regex-based structured extraction for:
- Blood Pressure  
- Heart Rate  
- Respiratory Rate  
- SpO₂  
- Temperature  

### 🔹 4. Auto-ICD10 Coding  
Maps detected diagnoses to ICD-10 codes such as:
- I10 – Hypertension  
- E11.9 – Diabetes  
- J18.9 – Pneumonia  
- J45.9 – Asthma  
- R06.02 – Shortness of breath  

### 🔹 5. FHIR-like JSON Bundle Output  
Generates a structured, EHR-ready artifact:
- Patient note  
- Summary  
- Diagnoses  
- Medications  
- Vitals  
- ICD-10 suggestions  

Helps simulate interoperability scenarios.

### 🔹 6. Streamlit Web App  
Interactive UI allowing users to:
- Paste or upload clinical notes  
- View live summaries  
- Extract diagnoses, medications, vitals  
- Generate ICD-10 codes  
- Export FHIR-style JSON  

---

## 🧰 **Tech Stack**

| Component | Technology |
|----------|------------|
| Model | HuggingFace Transformers (BART) |
| NLP Pipeline | spaCy |
| UI | Streamlit |
| Data Formatting | FHIR-like JSON |
| Environment | Python, venv |
| Version Control | Git & GitHub |

---

## 📁 **Project Structure**
ai-clinical-documentation-assistant/
│
├── app/
│   └── app_streamlit.py         # Streamlit web app
│
├── data/
│   └── src/app/notebooks/
│       └── 01_baseline_summarization.ipynb
│
├── venv/                        # Virtual env (ignored)
├── requirements.txt
├── README.md
└── .gitignore

---

## ▶️ **How to Run the Streamlit App**

```bash
pip install -r requirements.txt
streamlit run app/app_streamlit.py


