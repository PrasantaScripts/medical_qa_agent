"""
=============================================================================
PREPARE DATA — Transform Raw Medical JSON → Rich Knowledge Base Documents
=============================================================================

PURPOSE:
    Your VaidyaBarta app has 4 JSON files that are simple flat arrays of strings:
        - chief_complaints.json  (592 symptoms like "Chest pain", "Fever")
        - diagnosis.json         (730 conditions like "Diabetes", "Hypertension")
        - medical_tests_list.json (1896 tests like "CBC", "MRI Brain")
        - medical_history.json   (225 items like "Diabetes", "Smoking")

    A flat string like "Chest pain" is almost useless for RAG — there's no context
    for an LLM to reason about. This script creates two types of rich documents:

    1. HAND-WRITTEN SCENARIOS (~30): Detailed 200-400 word medical knowledge documents
       covering common conditions with cross-references between symptoms, tests,
       diagnoses, and history. These are the "gold standard" documents.

    2. TEMPLATE-BASED DOCUMENTS: For remaining items, grouped by medical category
       with template-generated descriptions. Less detailed but ensures coverage.

OUTPUT:
    data/processed/medical_knowledge_base.json — Array of document objects:
    [
        {
            "page_content": "Diabetes Mellitus Type 2: A chronic metabolic...",
            "metadata": {
                "source": "vaidyabarta_knowledge_base",
                "category": "diagnosis",
                "subcategory": "endocrine",
                "doc_type": "hand_written"  # or "template_based"
            }
        },
        ...
    ]

WHY THIS STEP MATTERS:
    RAG quality = Document quality × Retrieval quality × LLM quality
    ↑ You can't fix bad documents with a better LLM. Garbage in, garbage out.
    This is often the most impactful step in a RAG pipeline.

RUN:
    python scripts/prepare_data.py

ALTERNATIVE APPROACHES (not used here):
    1. Use an LLM to enrich each item (expensive but higher quality)
    2. Scrape medical databases (legal concerns, but very comprehensive)
    3. Use medical ontologies like SNOMED-CT or ICD-10 (complex but structured)
    4. Import from medical textbook PDFs (good for future expansion → data/medical_books/)
=============================================================================
"""

import json
import os
from pathlib import Path


# =============================================================================
# PATHS — Using pathlib for cross-platform compatibility
# =============================================================================
# Path(__file__) gives the current script's path
# .resolve() makes it absolute, .parent goes up one level
# This way the script works no matter where you run it from

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # Create if not exists


def load_raw_data():
    """
    Load all 4 raw JSON files from the VaidyaBarta data directory.

    Each file is a simple JSON array of strings. We load them into Python lists.

    Returns:
        dict with keys: complaints, diagnoses, tests, history
    """
    print("📂 Loading raw medical data files...")

    # -------------------------------------------------------------------------
    # json.loads() vs json.load():
    #   - json.load(file_object)  → reads from a file
    #   - json.loads(string)      → parses a string
    # We use json.load() here since we're reading files directly
    # -------------------------------------------------------------------------

    data = {}

    files = {
        "complaints": "chief_complaints.json",
        "diagnoses": "diagnosis.json",
        "tests": "medical_tests_list.json",
        "history": "medical_history.json",
    }

    for key, filename in files.items():
        filepath = RAW_DATA_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            data[key] = json.load(f)
        print(f"   ✓ {filename}: {len(data[key])} items")

    return data


# =============================================================================
# HAND-WRITTEN MEDICAL SCENARIO DOCUMENTS
# =============================================================================
# These are the highest-quality documents in our knowledge base.
# Each one covers a common medical condition with:
#   - Definition and pathophysiology
#   - Related symptoms (cross-referencing chief_complaints.json)
#   - Diagnostic tests (cross-referencing medical_tests_list.json)
#   - Risk factors and history (cross-referencing medical_history.json)
#   - Treatment overview
#
# WHY HAND-WRITE THESE?
#   - LLMs retrieve better when documents are written in natural prose
#   - Cross-references between data types mimic how doctors actually think
#   - Template-generated text is repetitive; hand-written text has variety
#   - 30 high-quality docs > 1000 low-quality ones for RAG
# =============================================================================

HAND_WRITTEN_SCENARIOS = [
    # ---- ENDOCRINE / METABOLIC ----
    {
        "page_content": (
            "Diabetes Mellitus Type 2 — Overview and Clinical Approach\n\n"
            "Diabetes Mellitus Type 2 (T2DM) is a chronic metabolic disorder characterized by "
            "insulin resistance and progressive beta-cell dysfunction, leading to persistent "
            "hyperglycemia. It accounts for approximately 90-95% of all diabetes cases worldwide.\n\n"
            "Common Presenting Symptoms: Patients often present with polyuria (excessive urination), "
            "polydipsia (excessive thirst), polyphagia (excessive hunger), unexplained weight loss, "
            "fatigue, blurred vision, and slow-healing wounds. Many patients are asymptomatic and "
            "diagnosed incidentally during routine screening.\n\n"
            "Key Diagnostic Tests: Fasting Blood Sugar (FBS) ≥126 mg/dL, HbA1c ≥6.5%, Oral Glucose "
            "Tolerance Test (OGTT) ≥200 mg/dL at 2 hours, Random Blood Sugar ≥200 mg/dL with symptoms. "
            "Additional workup includes Lipid Profile, Serum Creatinine, Urine Microalbumin, and "
            "Fundoscopy for complications screening.\n\n"
            "Risk Factors and Medical History: Family history of diabetes, obesity (BMI ≥25), sedentary "
            "lifestyle, history of Gestational Diabetes, Polycystic Ovarian Syndrome (PCOS), "
            "hypertension, and dyslipidemia. Age >45 increases risk significantly.\n\n"
            "Treatment Approach: Lifestyle modification (diet, exercise) is first-line. Metformin is "
            "the initial pharmacological agent. Second-line options include Sulfonylureas, DPP-4 "
            "inhibitors, SGLT2 inhibitors, and GLP-1 receptor agonists. Insulin therapy for advanced cases."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "endocrine",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Thyroid Disorders — Hypothyroidism and Hyperthyroidism\n\n"
            "Thyroid disorders are among the most common endocrine conditions. The thyroid gland "
            "produces T3 and T4 hormones that regulate metabolism, energy, and growth.\n\n"
            "Hypothyroidism: Underproduction of thyroid hormones. Symptoms include fatigue, weight gain, "
            "cold intolerance, constipation, dry skin, hair loss, depression, menstrual irregularities, "
            "and brain fog. Most common cause is Hashimoto's Thyroiditis (autoimmune).\n\n"
            "Hyperthyroidism: Overproduction of thyroid hormones. Symptoms include weight loss despite "
            "increased appetite, heat intolerance, tremors, palpitations, anxiety, insomnia, diarrhea, "
            "and exophthalmos (bulging eyes in Graves' disease).\n\n"
            "Key Diagnostic Tests: TSH (Thyroid Stimulating Hormone) is the primary screening test — "
            "elevated in hypothyroidism, suppressed in hyperthyroidism. Free T3, Free T4 confirm "
            "diagnosis. Anti-TPO Antibodies for Hashimoto's, TSH Receptor Antibodies for Graves'. "
            "Thyroid Ultrasound for nodules, FNAC (Fine Needle Aspiration Cytology) if malignancy suspected.\n\n"
            "Related History: Family history of thyroid disease, autoimmune conditions (Type 1 Diabetes, "
            "Rheumatoid Arthritis), prior radiation to neck, Lithium or Amiodarone use."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "endocrine",
            "doc_type": "hand_written",
        },
    },
    # ---- CARDIOVASCULAR ----
    {
        "page_content": (
            "Hypertension (High Blood Pressure) — Diagnosis and Management\n\n"
            "Hypertension is defined as persistent systolic blood pressure ≥140 mmHg and/or diastolic "
            "≥90 mmHg (≥130/80 per ACC/AHA 2017 guidelines). It is the leading modifiable risk factor "
            "for cardiovascular disease, stroke, and chronic kidney disease.\n\n"
            "Symptoms: Often called the 'silent killer' — most patients are asymptomatic. When symptoms "
            "occur, they may include headache (especially occipital, morning), dizziness, blurred vision, "
            "chest pain, shortness of breath, nosebleeds, and fatigue. Hypertensive emergency presents "
            "with severe headache, confusion, vision changes, and end-organ damage.\n\n"
            "Diagnostic Workup: Blood Pressure measurement (office and ambulatory/home monitoring), "
            "ECG (for left ventricular hypertrophy), Echocardiography, Renal Function Tests (BUN, "
            "Creatinine, eGFR), Urine Routine and Microalbumin, Lipid Profile, Fasting Blood Sugar, "
            "Serum Electrolytes (Na, K — rule out secondary causes), Fundoscopy.\n\n"
            "Risk Factors: Family history of hypertension, obesity, high salt intake, smoking, alcohol "
            "excess, sedentary lifestyle, stress, age >55 (men) or >65 (women), diabetes, chronic "
            "kidney disease.\n\n"
            "Treatment: Lifestyle modifications (DASH diet, sodium restriction <2g/day, exercise 150 "
            "min/week, weight loss, alcohol limitation). First-line drugs: ACE inhibitors (Enalapril), "
            "ARBs (Losartan), CCBs (Amlodipine), Thiazide diuretics (Hydrochlorothiazide). Combination "
            "therapy often needed."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "cardiovascular",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Chest Pain — Differential Diagnosis and Emergency Approach\n\n"
            "Chest pain is one of the most critical chief complaints requiring immediate evaluation "
            "to rule out life-threatening causes. The approach follows: Is this cardiac or non-cardiac?\n\n"
            "Cardiac Causes: Acute Coronary Syndrome (Unstable Angina, NSTEMI, STEMI) — crushing "
            "substernal pain radiating to left arm/jaw, associated with sweating, nausea, dyspnea. "
            "Pericarditis — sharp pleuritic pain, worse lying down, relieved sitting forward. "
            "Aortic Dissection — sudden tearing pain radiating to back, BP differential between arms.\n\n"
            "Pulmonary Causes: Pulmonary Embolism — sudden pleuritic chest pain, dyspnea, tachycardia, "
            "history of DVT or immobilization. Pneumothorax — sudden sharp pain with dyspnea. "
            "Pneumonia — chest pain with cough, fever, sputum.\n\n"
            "GI Causes: GERD — burning retrosternal pain worse after meals/lying down. Esophageal "
            "spasm can mimic cardiac pain.\n\n"
            "Musculoskeletal: Costochondritis — reproducible tenderness on palpation of chest wall.\n\n"
            "Key Tests: ECG (first test, within 10 min), Troponin I/T (cardiac biomarker), Chest X-Ray, "
            "D-Dimer (for PE), CT Pulmonary Angiography (if PE suspected), Echocardiography, "
            "Coronary Angiography for confirmed ACS. CBC, BMP for baseline.\n\n"
            "Red Flags: Pain at rest, diaphoresis, syncope, hemodynamic instability, new murmur."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "cardiovascular",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Heart Failure — Types, Diagnosis, and Management\n\n"
            "Heart Failure (HF) is a clinical syndrome where the heart cannot pump enough blood to "
            "meet the body's metabolic demands. Classified as HFrEF (reduced ejection fraction ≤40%) "
            "and HFpEF (preserved ejection fraction ≥50%).\n\n"
            "Symptoms: Dyspnea (especially on exertion and orthopnea), paroxysmal nocturnal dyspnea "
            "(PND), fatigue, peripheral edema (swollen ankles/legs), weight gain (fluid retention), "
            "cough (especially at night), reduced exercise tolerance, abdominal distension (ascites).\n\n"
            "Diagnostic Tests: BNP or NT-proBNP (elevated in heart failure — key biomarker), "
            "Echocardiography (assess EF, valvular function, wall motion), Chest X-Ray (cardiomegaly, "
            "pulmonary congestion, pleural effusion), ECG, CBC, Renal Function, Liver Function, "
            "Thyroid Function, Iron Studies.\n\n"
            "Common Causes: Coronary Artery Disease (most common), Hypertension, Valvular Heart Disease, "
            "Cardiomyopathy (dilated, hypertrophic, restrictive), Arrhythmias.\n\n"
            "Treatment: Diuretics (Furosemide for symptom relief), ACE inhibitors/ARBs, Beta-blockers "
            "(Carvedilol, Metoprolol), Aldosterone antagonists (Spironolactone), SGLT2 inhibitors "
            "(Dapagliflozin — new evidence), Hydralazine + Nitrate. Device therapy: ICD, CRT."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "cardiovascular",
            "doc_type": "hand_written",
        },
    },
    # ---- RESPIRATORY ----
    {
        "page_content": (
            "Asthma — Diagnosis, Classification, and Treatment\n\n"
            "Asthma is a chronic inflammatory airway disease characterized by reversible airflow "
            "obstruction, bronchial hyperresponsiveness, and airway remodeling.\n\n"
            "Presenting Symptoms: Recurrent episodes of wheezing, breathlessness, chest tightness, "
            "and cough (especially at night or early morning). Symptoms are often triggered by "
            "allergens (dust, pollen, pet dander), exercise, cold air, respiratory infections, "
            "smoke, and stress. Symptom-free intervals between attacks are characteristic.\n\n"
            "Diagnostic Tests: Spirometry with bronchodilator reversibility (FEV1 improvement ≥12% "
            "and ≥200 mL post-bronchodilator), Peak Expiratory Flow Rate (PEFR) variability >20%, "
            "Methacholine challenge test, FeNO (Fractional Exhaled Nitric Oxide), Chest X-Ray "
            "(to rule out other causes), Allergy testing (Skin Prick Test, IgE levels), CBC "
            "(eosinophilia suggests allergic component).\n\n"
            "Classification (GINA): Intermittent, Mild Persistent, Moderate Persistent, Severe "
            "Persistent — based on symptom frequency and lung function.\n\n"
            "Treatment: Step-up approach. Reliever: SABA (Salbutamol/Albuterol). Controller: "
            "Low-dose ICS (Budesonide), ICS + LABA (Formoterol), Medium/High-dose ICS + LABA, "
            "add-on LAMA (Tiotropium), Biologics (Omalizumab for severe allergic asthma). "
            "Allergen avoidance and asthma action plans are essential.\n\n"
            "Related History: Family history of asthma/atopy, allergic rhinitis, eczema, "
            "childhood respiratory infections, smoking exposure, occupational exposures."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "respiratory",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Pneumonia — Types, Diagnosis, and Treatment\n\n"
            "Pneumonia is an infection of the lung parenchyma causing inflammation and fluid/pus "
            "accumulation in the alveoli. It is classified as Community-Acquired (CAP), "
            "Hospital-Acquired (HAP), and Aspiration Pneumonia.\n\n"
            "Symptoms: Fever with chills and rigors, productive cough (purulent/rusty sputum), "
            "dyspnea, pleuritic chest pain, tachypnea, tachycardia. In elderly: confusion, "
            "falls, and hypothermia may be the only signs (atypical presentation).\n\n"
            "Diagnostic Tests: Chest X-Ray (consolidation, air bronchograms — gold standard for "
            "diagnosis), CBC with Differential (leukocytosis with neutrophilia), Blood Cultures "
            "(before starting antibiotics), Sputum Culture and Sensitivity, Procalcitonin (bacterial "
            "vs viral differentiation), CRP, ABG (for severity assessment), Legionella and Pneumococcal "
            "Urinary Antigens, CT Chest (if complications suspected).\n\n"
            "Common Organisms: Strep. pneumoniae (most common CAP), H. influenzae, Mycoplasma "
            "pneumoniae (atypical — dry cough, younger patients), Legionella, Staph. aureus (post-"
            "influenza), Klebsiella (alcoholics, thick red-currant jelly sputum).\n\n"
            "Treatment: CAP outpatient — Amoxicillin or Azithromycin. CAP inpatient — Ceftriaxone + "
            "Azithromycin. Severe — add Fluoroquinolone or ICU care. Duration typically 5-7 days."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "respiratory",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "COPD (Chronic Obstructive Pulmonary Disease) — Diagnosis and Management\n\n"
            "COPD is a chronic, progressive lung disease characterized by persistent airflow "
            "limitation that is not fully reversible. It encompasses chronic bronchitis (productive "
            "cough for ≥3 months in 2 consecutive years) and emphysema (alveolar destruction).\n\n"
            "Symptoms: Progressive dyspnea (initially on exertion, later at rest), chronic cough "
            "with sputum production, wheezing, frequent respiratory infections, barrel chest "
            "(hyperinflation), use of accessory muscles, pursed-lip breathing, cyanosis (advanced).\n\n"
            "Diagnostic Tests: Spirometry (FEV1/FVC <0.70 post-bronchodilator — gold standard), "
            "Chest X-Ray (hyperinflation, flat diaphragm, increased AP diameter), HRCT Chest "
            "(emphysematous changes), ABG (hypoxemia, hypercapnia in advanced disease), "
            "Alpha-1 Antitrypsin level (in young patients or non-smokers), CBC (polycythemia "
            "from chronic hypoxia), 6-Minute Walk Test.\n\n"
            "Risk Factors: Smoking (primary cause, 85-90%), occupational dust/chemical exposure, "
            "indoor air pollution (biomass fuel), Alpha-1 Antitrypsin deficiency (genetic).\n\n"
            "Treatment (GOLD guidelines): Smoking cessation (most important intervention), "
            "Bronchodilators (SABA, LABA, LAMA), ICS + LABA for frequent exacerbators, "
            "Pulmonary rehabilitation, Long-term oxygen therapy (PaO2 <55 mmHg), "
            "Vaccinations (Influenza, Pneumococcal)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "respiratory",
            "doc_type": "hand_written",
        },
    },
    # ---- GASTROINTESTINAL ----
    {
        "page_content": (
            "Abdominal Pain — Systematic Approach by Location\n\n"
            "Abdominal pain is one of the most common chief complaints. Localizing the pain "
            "helps narrow the differential diagnosis significantly.\n\n"
            "Right Upper Quadrant (RUQ): Biliary colic, Cholecystitis (Murphy's sign positive), "
            "Hepatitis, Liver abscess, Right-sided pneumonia (referred pain). Tests: LFT, "
            "Ultrasound Abdomen, HIDA scan, Amylase/Lipase.\n\n"
            "Epigastric: Peptic Ulcer Disease (NSAID/H.pylori), Gastritis, GERD, Pancreatitis "
            "(pain radiating to back), Myocardial infarction (referred). Tests: Upper GI Endoscopy, "
            "H.pylori testing (Urea Breath Test, Stool Antigen), Amylase, Lipase, ECG.\n\n"
            "Left Upper Quadrant (LUQ): Splenic pathology, Pancreatitis (tail), Gastric ulcer. "
            "Tests: CT Abdomen, Ultrasound.\n\n"
            "Right Lower Quadrant (RLQ): Appendicitis (McBurney's point tenderness — surgical "
            "emergency), Ovarian cyst (women), Ectopic pregnancy (women of childbearing age — "
            "ALWAYS check urine pregnancy test), Mesenteric lymphadenitis. Tests: CBC, CRP, "
            "CT Abdomen, Ultrasound Pelvis, Urine pregnancy test.\n\n"
            "Left Lower Quadrant (LLQ): Diverticulitis (especially >50 years), Sigmoid volvulus, "
            "Ovarian pathology. Tests: CT Abdomen, Colonoscopy (after acute phase).\n\n"
            "Diffuse/Periumbilical: Early appendicitis (migrates to RLQ), Small bowel obstruction, "
            "Mesenteric ischemia, Gastroenteritis, IBS. Tests: Abdominal X-Ray, CT Abdomen, "
            "Lactate (ischemia)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "gastrointestinal",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Gastroesophageal Reflux Disease (GERD) and Peptic Ulcer Disease\n\n"
            "GERD: Chronic condition where stomach acid refluxes into the esophagus causing mucosal "
            "damage. Symptoms include heartburn (burning retrosternal pain worse after meals and "
            "lying down), regurgitation, dysphagia, chronic cough, hoarseness, and dental erosion.\n\n"
            "GERD Diagnostic Tests: Clinical diagnosis primarily. Upper GI Endoscopy (if alarm "
            "symptoms: dysphagia, weight loss, anemia, vomiting), 24-hour pH monitoring (gold "
            "standard for acid exposure), Esophageal manometry (motility assessment), Barium swallow.\n\n"
            "GERD Treatment: Lifestyle modifications (elevate head of bed, avoid late meals, weight "
            "loss, avoid triggers — coffee, alcohol, spicy food, chocolate). PPIs (Omeprazole, "
            "Pantoprazole — most effective), H2 blockers (Ranitidine, Famotidine), Antacids for "
            "breakthrough symptoms. Surgery: Nissen Fundoplication for refractory cases.\n\n"
            "Peptic Ulcer Disease (PUD): Mucosal defect in stomach (Gastric Ulcer) or duodenum "
            "(Duodenal Ulcer). Causes: H.pylori infection (most common), NSAIDs, stress ulcers "
            "(ICU patients). Gastric ulcer pain worsens with food; duodenal ulcer pain improves "
            "with food (classically). Complications: GI bleeding (hematemesis, melena), perforation, "
            "obstruction.\n\n"
            "PUD Tests: H.pylori testing (Urea Breath Test, Stool Antigen — non-invasive; CLO test, "
            "biopsy — invasive), Upper GI Endoscopy with biopsy, CBC (anemia check)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "gastrointestinal",
            "doc_type": "hand_written",
        },
    },
    # ---- INFECTIOUS DISEASE ----
    {
        "page_content": (
            "Urinary Tract Infection (UTI) — Diagnosis and Management\n\n"
            "UTI is an infection of any part of the urinary system. Lower UTI (cystitis) affects "
            "the bladder; Upper UTI (pyelonephritis) affects the kidneys. More common in women "
            "due to shorter urethra.\n\n"
            "Cystitis Symptoms: Dysuria (burning during urination), increased frequency, urgency, "
            "suprapubic pain, cloudy or foul-smelling urine, hematuria. No systemic symptoms.\n\n"
            "Pyelonephritis Symptoms: All cystitis symptoms PLUS high fever with chills, flank pain "
            "(costovertebral angle tenderness), nausea, vomiting. This is a serious condition "
            "requiring prompt treatment.\n\n"
            "Diagnostic Tests: Urinalysis (nitrites positive, leukocyte esterase positive, pyuria, "
            "bacteriuria), Urine Culture and Sensitivity (gold standard — identifies organism and "
            "antibiotic sensitivity, >10^5 CFU/mL significant), CBC (leukocytosis in pyelonephritis), "
            "Blood Culture (if systemic sepsis suspected), Renal Ultrasound (rule out obstruction), "
            "CT KUB (if stone suspected as cause).\n\n"
            "Common Organisms: E. coli (75-90% of uncomplicated UTIs), Klebsiella, Proteus "
            "(struvite stones association), Enterococcus, Staphylococcus saprophyticus (young women).\n\n"
            "Treatment: Uncomplicated cystitis — Nitrofurantoin (5 days) or TMP-SMX (3 days). "
            "Pyelonephritis — Fluoroquinolone (Ciprofloxacin) or Ceftriaxone. Complicated UTI or "
            "urosepsis — IV antibiotics + hospitalization."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "infectious",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Fever — Systematic Approach to Evaluation\n\n"
            "Fever (temperature >38°C or 100.4°F) is one of the most common chief complaints. "
            "It is a physiological response to infection, inflammation, or tissue damage.\n\n"
            "Acute Fever (<7 days): Most commonly infectious. Upper Respiratory Tract Infection "
            "(URTI), UTI, Pneumonia, Gastroenteritis, Dengue, Malaria (in endemic areas), "
            "Typhoid (enteric fever — step-ladder pattern).\n\n"
            "Fever with Rash: Measles, Chickenpox, Dengue (petechiae), Meningococcemia (purpuric "
            "rash — emergency), Drug reaction, Scarlet fever.\n\n"
            "Fever of Unknown Origin (FUO): Temperature >38.3°C for >3 weeks without diagnosis "
            "after 1 week of investigation. Causes: Infections (TB, endocarditis, abscess), "
            "Malignancy (lymphoma, leukemia), Autoimmune (SLE, Adult-onset Still's disease).\n\n"
            "Essential Diagnostic Tests: CBC with Differential (leukocytosis → bacterial; "
            "lymphocytosis → viral; eosinophilia → parasitic/allergic), Blood Culture, Urine "
            "Routine and Culture, CRP and ESR, Chest X-Ray, Peripheral Smear for Malaria, "
            "Widal Test / Blood Culture for Typhoid, Dengue NS1 Antigen and IgM/IgG.\n\n"
            "Red Flags: High-grade fever with altered sensorium, petechial/purpuric rash, "
            "neck stiffness (meningitis), severe headache, respiratory distress, "
            "immunocompromised patient, returning traveler."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "infectious",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Dengue Fever — Diagnosis, Warning Signs, and Management\n\n"
            "Dengue is a mosquito-borne viral infection (Aedes aegypti) common in tropical and "
            "subtropical regions. Four serotypes (DENV 1-4); second infection with different "
            "serotype carries higher risk of severe dengue.\n\n"
            "Clinical Phases: 1) Febrile phase (days 1-3): high fever, severe headache, "
            "retro-orbital pain, myalgia, arthralgia ('breakbone fever'), maculopapular rash. "
            "2) Critical phase (days 3-7): defervescence with risk of plasma leakage, "
            "hemorrhage, organ damage. 3) Recovery phase: fluid reabsorption, rash recovery.\n\n"
            "Warning Signs (transition to severe): Abdominal pain/tenderness, persistent vomiting, "
            "clinical fluid accumulation (ascites, pleural effusion), mucosal bleeding, lethargy, "
            "hepatomegaly >2cm, rising hematocrit with falling platelets.\n\n"
            "Diagnostic Tests: Dengue NS1 Antigen (positive days 1-5 — early detection), "
            "Dengue IgM Antibody (positive after day 5), Dengue IgG Antibody (secondary infection), "
            "CBC (thrombocytopenia — hallmark, leukopenia, rising hematocrit), Liver Function Tests "
            "(elevated transaminases), Ultrasound (pleural effusion, ascites).\n\n"
            "Treatment: Supportive — oral rehydration, paracetamol for fever (AVOID aspirin and "
            "NSAIDs — increase bleeding risk), IV fluids if warning signs, platelet transfusion "
            "if <10,000 or active bleeding, monitor hematocrit every 4-6 hours in critical phase."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "infectious",
            "doc_type": "hand_written",
        },
    },
    # ---- NEUROLOGICAL ----
    {
        "page_content": (
            "Headache — Types, Differential Diagnosis, and Red Flags\n\n"
            "Headache is among the most common neurological complaints. Classification: Primary "
            "(no underlying cause) vs Secondary (caused by another condition).\n\n"
            "Primary Headaches:\n"
            "1. Tension-type: Most common. Bilateral, band-like pressure, mild-moderate, not "
            "worsened by activity. Treatment: NSAIDs, stress management.\n"
            "2. Migraine: Unilateral, pulsating, moderate-severe, worsened by activity, "
            "associated nausea/vomiting, photophobia, phonophobia. With aura (visual disturbances) "
            "in 25%. Treatment: Acute — Triptans (Sumatriptan), NSAIDs. Preventive — Propranolol, "
            "Topiramate, Amitriptyline, CGRP inhibitors.\n"
            "3. Cluster: Severe unilateral orbital/temporal pain, 15-180 min attacks, associated "
            "lacrimation, rhinorrhea, ptosis. Treatment: High-flow O2, Sumatriptan injection.\n\n"
            "Secondary Headache Red Flags (SNOOP): Systemic symptoms (fever, weight loss), "
            "Neurological deficits, Onset sudden/thunderclap (SAH until proven otherwise), "
            "Onset after age 50 (temporal arteritis), Pattern change (progressive worsening).\n\n"
            "Diagnostic Tests: CT Head (acute — rule out hemorrhage), MRI Brain (better for "
            "soft tissue, tumors, demyelination), CT Angiography (vascular causes), Lumbar "
            "Puncture (meningitis, SAH with negative CT), ESR + CRP (temporal arteritis)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "neurological",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Stroke — Types, Emergency Management, and Diagnosis\n\n"
            "Stroke is a neurological emergency caused by disruption of blood supply to the brain. "
            "Time is brain — every minute without treatment, ~1.9 million neurons die.\n\n"
            "Types: 1) Ischemic Stroke (85%): Thrombotic or embolic occlusion of cerebral artery. "
            "2) Hemorrhagic Stroke (15%): Intracerebral hemorrhage (ICH) or Subarachnoid "
            "hemorrhage (SAH).\n\n"
            "Symptoms (FAST): Face drooping (unilateral), Arm weakness (drift test), Speech "
            "difficulty (slurred or aphasia), Time to call emergency. Other: sudden severe headache, "
            "visual field deficits, vertigo, ataxia, confusion.\n\n"
            "Emergency Diagnostic Tests: CT Head without contrast (FIRST test — rule out "
            "hemorrhage, must be done within 25 min of arrival), CT Angiography (identify "
            "vessel occlusion), MRI with DWI (most sensitive for acute ischemia), CBC, "
            "Coagulation Profile (PT/INR, aPTT), Blood Glucose (hypoglycemia can mimic stroke), "
            "Serum Electrolytes, Troponin, ECG (AF as source of embolus).\n\n"
            "Treatment: Ischemic — IV tPA (Alteplase) within 4.5 hours of symptom onset "
            "(thrombolysis), Mechanical thrombectomy within 24 hours for large vessel occlusion. "
            "Hemorrhagic — BP control, reverse anticoagulation, neurosurgical consultation. "
            "Secondary prevention: Antiplatelets (Aspirin + Clopidogrel), Statins, BP control, "
            "Anticoagulation for AF (Warfarin or DOACs)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "neurological",
            "doc_type": "hand_written",
        },
    },
    # ---- MUSCULOSKELETAL ----
    {
        "page_content": (
            "Joint Pain — Differential Diagnosis and Approach\n\n"
            "Joint pain (arthralgia) is a common complaint. Key questions: Acute vs chronic? "
            "Monoarticular (one joint) vs polyarticular (multiple)? Inflammatory vs mechanical?\n\n"
            "Inflammatory signs: Warmth, swelling, erythema, morning stiffness >30 min, improves "
            "with activity. Mechanical: Pain worsens with activity, improves with rest, no warmth.\n\n"
            "Acute Monoarthritis: Septic arthritis (medical emergency — joint aspiration mandatory), "
            "Gout (1st MTP joint — podagra, tophi), Pseudogout (calcium pyrophosphate, knee), Trauma.\n\n"
            "Chronic Polyarthritis: Rheumatoid Arthritis (symmetric, small joints, morning stiffness "
            ">1 hour, RF and Anti-CCP positive), Osteoarthritis (asymmetric, large joints — knee/hip, "
            "worse with activity, Heberden's and Bouchard's nodes), Psoriatic Arthritis (asymmetric, "
            "DIP joints, nail changes, psoriasis history), SLE (symmetric, with multisystem involvement).\n\n"
            "Diagnostic Tests: CBC, ESR, CRP (inflammatory markers), Rheumatoid Factor (RF), "
            "Anti-CCP Antibodies (most specific for RA), ANA (SLE screening), Serum Uric Acid "
            "(gout), Joint X-Ray (joint space narrowing, erosions, osteophytes), Synovial Fluid "
            "Analysis (cell count, crystals, culture), MRI (soft tissue, early erosions), "
            "HLA-B27 (ankylosing spondylitis).\n\n"
            "Red Flags: Hot swollen joint + fever (septic arthritis until proven otherwise)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "musculoskeletal",
            "doc_type": "hand_written",
        },
    },
    # ---- RENAL ----
    {
        "page_content": (
            "Chronic Kidney Disease (CKD) — Staging, Diagnosis, and Management\n\n"
            "CKD is defined as kidney damage or GFR <60 mL/min/1.73m² for ≥3 months. "
            "Staging by eGFR: Stage 1 (≥90, with kidney damage), Stage 2 (60-89), Stage 3a "
            "(45-59), Stage 3b (30-44), Stage 4 (15-29), Stage 5 (<15 — End Stage Renal Disease).\n\n"
            "Symptoms: Early stages often asymptomatic. Progressive: fatigue, nausea, decreased "
            "appetite, edema (periorbital, pedal), foamy urine (proteinuria), nocturia, pruritus, "
            "muscle cramps, cognitive impairment. Late: uremic syndrome (metallic taste, nausea, "
            "vomiting, pericarditis, encephalopathy, bleeding tendency).\n\n"
            "Common Causes: Diabetic Nephropathy (most common — 40%), Hypertensive Nephrosclerosis "
            "(25%), Glomerulonephritis, Polycystic Kidney Disease, Obstructive Uropathy.\n\n"
            "Diagnostic Tests: Serum Creatinine and eGFR (calculated), Blood Urea Nitrogen (BUN), "
            "Urinalysis (proteinuria, hematuria, casts), Urine Albumin-to-Creatinine Ratio (UACR), "
            "24-hour Urine Protein, Serum Electrolytes (K+, Ca2+, Phosphate), CBC (anemia — "
            "decreased EPO), PTH (secondary hyperparathyroidism), Vitamin D levels, Renal "
            "Ultrasound (size, echogenicity, obstruction), Kidney Biopsy (if cause unclear).\n\n"
            "Management: Treat underlying cause, BP control (<130/80 — ACE/ARB preferred for "
            "proteinuria reduction), Glycemic control in diabetics, Dietary modification (protein, "
            "sodium, potassium restriction), Anemia management (EPO, iron), Phosphate binders, "
            "Dialysis or transplant for ESRD."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "renal",
            "doc_type": "hand_written",
        },
    },
    # ---- HEMATOLOGY ----
    {
        "page_content": (
            "Anemia — Types, Diagnosis, and Interpretation of CBC\n\n"
            "Anemia is defined as hemoglobin <13 g/dL in men and <12 g/dL in women. "
            "Classification by MCV (Mean Corpuscular Volume) is the most practical approach.\n\n"
            "Microcytic (MCV <80): Iron Deficiency Anemia (most common globally — look for low "
            "ferritin, low iron, high TIBC), Thalassemia (target cells, elevated HbA2), Anemia of "
            "chronic disease (can be microcytic, normal/low iron, low TIBC, high ferritin), "
            "Sideroblastic anemia (ring sideroblasts on bone marrow).\n\n"
            "Normocytic (MCV 80-100): Anemia of chronic disease (most common in hospitalized), "
            "Acute blood loss, Hemolytic anemia (elevated LDH, indirect bilirubin, low haptoglobin, "
            "reticulocytosis), Bone marrow failure, Renal failure (low EPO).\n\n"
            "Macrocytic (MCV >100): Megaloblastic — B12 deficiency (neurological symptoms: "
            "paresthesias, ataxia, dementia; hypersegmented neutrophils) and Folate deficiency "
            "(no neuro symptoms). Non-megaloblastic — Liver disease, Hypothyroidism, MDS, "
            "Alcohol, Drugs (Methotrexate, Phenytoin).\n\n"
            "Key Diagnostic Tests: CBC with indices (Hb, MCV, MCH, MCHC, RDW), Peripheral Blood "
            "Smear, Reticulocyte Count (production vs destruction), Iron Studies (Serum Iron, "
            "Ferritin, TIBC, Transferrin Saturation), Vitamin B12 and Folate levels, LDH and "
            "Haptoglobin (hemolysis), Hemoglobin Electrophoresis (thalassemia), Direct Coombs "
            "Test (autoimmune hemolysis), Bone Marrow Biopsy (if unclear)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "hematology",
            "doc_type": "hand_written",
        },
    },
    # ---- DERMATOLOGY ----
    {
        "page_content": (
            "Common Skin Conditions — Rashes and Dermatological Diagnosis\n\n"
            "Skin complaints are extremely common. Key approach: describe the lesion morphology "
            "(macule, papule, vesicle, bulla, plaque, nodule, wheal), distribution, and associated "
            "symptoms.\n\n"
            "Eczema (Atopic Dermatitis): Chronic itchy, dry, erythematous patches. Flexural "
            "distribution in adults (antecubital, popliteal fossa). History of atopy triad: "
            "eczema, asthma, allergic rhinitis. Treatment: Emollients (mainstay), topical "
            "steroids, calcineurin inhibitors (Tacrolimus), Dupilumab for severe cases.\n\n"
            "Psoriasis: Well-defined, silvery-scaled erythematous plaques. Extensor surfaces "
            "(elbows, knees), scalp, nails (pitting, onycholysis). Auspitz sign (pinpoint bleeding "
            "on scale removal). Treatment: Topical steroids, Vitamin D analogues (Calcipotriol), "
            "Phototherapy, Methotrexate, Biologics (TNF inhibitors, IL-17/IL-23 inhibitors).\n\n"
            "Urticaria (Hives): Transient wheals (raised, pruritic, blanching). Acute (<6 weeks) — "
            "often allergic (food, drugs). Chronic (>6 weeks) — often idiopathic. Treatment: "
            "Antihistamines (Cetirizine, Fexofenadine), avoid triggers, Omalizumab for chronic.\n\n"
            "Diagnostic Tests: Skin Biopsy (gold standard for uncertain diagnoses), Patch Testing "
            "(contact dermatitis), KOH mount (fungal infections), Skin Prick Test (allergies), "
            "IgE levels, CBC with eosinophil count, ANA (if autoimmune suspected)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "dermatology",
            "doc_type": "hand_written",
        },
    },
    # ---- PSYCHIATRIC ----
    {
        "page_content": (
            "Depression and Anxiety — Screening, Diagnosis, and Management\n\n"
            "Mental health conditions are common comorbidities in medical practice. Depression and "
            "anxiety frequently co-occur and can present with somatic complaints.\n\n"
            "Major Depressive Disorder: Diagnosed when ≥5 of 9 criteria (SIG E CAPS) present for "
            "≥2 weeks: Sleep changes, Interest loss (anhedonia), Guilt/worthlessness, Energy loss, "
            "Concentration difficulty, Appetite/weight changes, Psychomotor agitation/retardation, "
            "Suicidal ideation. Must include depressed mood or anhedonia.\n\n"
            "Generalized Anxiety Disorder: Excessive worry about multiple domains for ≥6 months. "
            "Associated: restlessness, fatigue, difficulty concentrating, irritability, muscle "
            "tension, sleep disturbance. Often presents as: chest pain, palpitations, GI symptoms, "
            "dizziness, chronic pain.\n\n"
            "Screening Tools: PHQ-9 (depression — score ≥10 moderate, ≥20 severe), GAD-7 (anxiety "
            "— score ≥10 moderate), PHQ-2 (quick screen).\n\n"
            "Diagnostic Tests: Primarily clinical. Rule out medical causes: TSH (thyroid), CBC "
            "(anemia), Vitamin B12/Folate, Blood Glucose, Liver/Renal function, Cortisol "
            "(Cushing's), Calcium, Drug screening.\n\n"
            "Treatment: Mild — CBT, exercise, sleep hygiene. Moderate-Severe — SSRIs first-line "
            "(Sertraline, Escitalopram), SNRIs (Venlafaxine, Duloxetine), + psychotherapy. "
            "Severe/refractory — augmentation (Lithium, atypical antipsychotics), ECT."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "psychiatric",
            "doc_type": "hand_written",
        },
    },
    # ---- OBSTETRICS / GYNECOLOGY ----
    {
        "page_content": (
            "Common Gynecological Conditions — PCOS, Menstrual Disorders, and Pregnancy\n\n"
            "Polycystic Ovarian Syndrome (PCOS): Most common endocrine disorder in reproductive-age "
            "women. Rotterdam criteria (≥2 of 3): Oligo/anovulation, Clinical/biochemical "
            "hyperandrogenism (acne, hirsutism, elevated testosterone), Polycystic ovaries on "
            "ultrasound (≥12 follicles or volume >10 mL). Associated: obesity, insulin resistance, "
            "infertility, increased T2DM risk.\n\n"
            "PCOS Tests: Serum Testosterone, DHEA-S, LH/FSH ratio (often >2:1), Fasting Glucose "
            "and Insulin, Lipid Profile, Pelvic Ultrasound, TSH (rule out thyroid), Prolactin.\n\n"
            "Abnormal Uterine Bleeding (AUB): PALM-COEIN classification. Structural: Polyp, "
            "Adenomyosis, Leiomyoma, Malignancy. Non-structural: Coagulopathy, Ovulatory "
            "dysfunction, Endometrial, Iatrogenic, Not yet classified. Tests: CBC, Coagulation "
            "Profile, Pelvic Ultrasound, Endometrial Biopsy (age >45 or risk factors), "
            "Hysteroscopy, TSH, Prolactin, Pregnancy test.\n\n"
            "Pregnancy Screening: Urine hCG (qualitative — first test for any woman of "
            "reproductive age with amenorrhea or abdominal symptoms), Serum Beta-hCG (quantitative "
            "— doubling time for viability), Obstetric Ultrasound, CBC, Blood Group and Rh type, "
            "VDRL, HIV, HBsAg, Rubella IgG, Urine Routine."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "gynecology",
            "doc_type": "hand_written",
        },
    },
    # ---- PEDIATRICS ----
    {
        "page_content": (
            "Common Pediatric Conditions — Fever, Respiratory Infections, and Growth\n\n"
            "Fever in Children: Most common reason for pediatric emergency visits. Neonates (<28 "
            "days) with fever — treat as sepsis until proven otherwise (full septic workup + "
            "empiric antibiotics). Infants 1-3 months — careful evaluation, consider UTI, "
            "meningitis. Children >3 months — most fevers are viral and self-limiting.\n\n"
            "Pediatric Respiratory Infections: Croup (barking cough, stridor, 6mo-3yr, "
            "parainfluenza virus, steeple sign on X-ray, treatment: Dexamethasone + nebulized "
            "epinephrine if severe). Bronchiolitis (wheezing, tachypnea, <2yr, RSV most common, "
            "treatment: supportive — O2, hydration). Epiglottitis (drooling, tripod position, "
            "muffled voice — emergency, thumbprint sign, H.influenzae type B).\n\n"
            "Growth Assessment: Weight, Height, Head circumference plotted on growth charts "
            "(WHO <2yr, CDC 2-20yr). Failure to Thrive: weight <3rd percentile or crossing ≥2 "
            "major percentile lines downward. Causes: inadequate intake, malabsorption (celiac, "
            "CF), increased metabolic demand (heart disease), psychosocial.\n\n"
            "Common Pediatric Tests: CBC, Peripheral Smear, Reticulocyte Count (anemia), "
            "Stool Routine (diarrhea), Blood Culture, Urine Culture (UTI — always consider in "
            "unexplained fever <2yr), RSV rapid test, Throat Swab (strep pharyngitis)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "pediatrics",
            "doc_type": "hand_written",
        },
    },
    # ---- OPHTHALMOLOGY ----
    {
        "page_content": (
            "Eye Complaints — Red Eye, Vision Loss, and Common Conditions\n\n"
            "Red Eye Differential: Conjunctivitis (most common — viral: watery discharge, "
            "bacterial: purulent discharge, allergic: bilateral itching), Subconjunctival "
            "hemorrhage (painless, no treatment), Acute Angle-Closure Glaucoma (EMERGENCY — "
            "severe pain, halos around lights, rock-hard eye, mid-dilated fixed pupil), "
            "Anterior Uveitis/Iritis (pain, photophobia, consensual pain, cells/flare), "
            "Corneal Ulcer (pain, foreign body sensation, photophobia, white spot on cornea), "
            "Scleritis/Episcleritis.\n\n"
            "Acute Vision Loss: Retinal Detachment (floaters, flashes, curtain-like shadow), "
            "Central Retinal Artery Occlusion (painless, sudden, cherry-red spot on fundoscopy), "
            "Optic Neuritis (pain with eye movement, young women, MS association), Vitreous "
            "Hemorrhage (sudden floaters/dark vision, diabetic patients), Temporal Arteritis "
            "(age >50, headache, jaw claudication, elevated ESR — EMERGENCY: prevent blindness).\n\n"
            "Diabetic Eye Screening: Fundoscopy/Fundus Photography (annual for all diabetics), "
            "OCT (macular edema), Fluorescein Angiography (vessel leakage, ischemia). Stages: "
            "Non-proliferative (microaneurysms, hemorrhages, hard exudates) → Proliferative "
            "(neovascularization — laser treatment needed).\n\n"
            "Common Eye Tests: Visual Acuity (Snellen chart), Tonometry (IOP — glaucoma), "
            "Slit Lamp Examination, Fundoscopy, OCT, Visual Field Test (perimetry)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "ophthalmology",
            "doc_type": "hand_written",
        },
    },
    # ---- EMERGENCY / CRITICAL CARE ----
    {
        "page_content": (
            "Medical Emergencies — Initial Assessment and Critical Actions\n\n"
            "Emergency approach follows ABCDE: Airway, Breathing, Circulation, Disability "
            "(neurological), Exposure (full examination).\n\n"
            "Anaphylaxis: Acute allergic reaction — urticaria, angioedema, bronchospasm, "
            "hypotension. IMMEDIATE: Epinephrine IM (0.3-0.5 mg, anterolateral thigh), "
            "IV fluids, O2, Antihistamines, Steroids. Monitor for biphasic reaction (4-6 hr).\n\n"
            "Sepsis: SIRS + suspected infection. qSOFA: altered mental status, SBP ≤100, "
            "respiratory rate ≥22. Septic shock: sepsis + vasopressors needed + lactate >2. "
            "Hour-1 Bundle: Blood cultures, Lactate, Broad-spectrum antibiotics, IV crystalloid "
            "(30 mL/kg if hypotensive), Vasopressors if MAP <65 despite fluids.\n\n"
            "Diabetic Ketoacidosis (DKA): Hyperglycemia + ketosis + acidosis. Presents with: "
            "nausea, vomiting, abdominal pain, Kussmaul breathing, fruity breath, dehydration. "
            "Treatment: IV Normal Saline (aggressive hydration), IV Insulin drip, Potassium "
            "replacement (check K+ before insulin), Monitor glucose hourly, Correct precipitant "
            "(infection, missed insulin, new-onset T1DM).\n\n"
            "Key Emergency Tests: ABG (acid-base status), Lactate (perfusion), CBC, BMP (glucose, "
            "electrolytes, creatinine), Coagulation Profile, Blood Type and Crossmatch, "
            "Troponin, ECG (always in acute presentations)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "emergency",
            "doc_type": "hand_written",
        },
    },
    # ---- LIVER ----
    {
        "page_content": (
            "Liver Disease — Hepatitis, Cirrhosis, and Liver Function Tests\n\n"
            "Understanding Liver Function Tests (LFTs):\n"
            "- ALT (SGPT): Most specific for liver damage. Elevated in hepatitis.\n"
            "- AST (SGOT): Liver AND muscle/heart. AST:ALT >2:1 suggests alcoholic liver disease.\n"
            "- Alkaline Phosphatase (ALP): Elevated in biliary obstruction and bone disease.\n"
            "- GGT: Confirmsthat elevated ALP is hepatobiliary (not bone). Elevated in alcohol use.\n"
            "- Bilirubin: Direct (conjugated) — biliary obstruction. Indirect — hemolysis, Gilbert's.\n"
            "- Albumin and PT/INR: Reflect synthetic function. Low albumin and prolonged PT = "
            "chronic liver disease.\n\n"
            "Hepatitis: Inflammation of liver. Viral (A — fecal-oral, B — blood/sexual, C — blood, "
            "E — fecal-oral/pregnancy risk), Alcoholic, Drug-induced (Paracetamol overdose — "
            "N-acetylcysteine is antidote), Autoimmune. Tests: Hepatitis panel (HBsAg, Anti-HCV, "
            "HAV IgM), Autoimmune markers (ANA, Anti-smooth muscle, Anti-LKM).\n\n"
            "Cirrhosis: End-stage chronic liver disease with fibrosis and nodular regeneration. "
            "Complications: Portal Hypertension (varices, ascites, splenomegaly), Hepatic "
            "Encephalopathy (confusion, flapping tremor), Hepatocellular Carcinoma. Child-Pugh "
            "score for severity (A/B/C). Tests: Fibroscan (non-invasive fibrosis), Ultrasound "
            "with Doppler, AFP (HCC screening), Upper GI Endoscopy (varices)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "hepatology",
            "doc_type": "hand_written",
        },
    },
    # ---- COMMON TESTS INTERPRETATION ----
    {
        "page_content": (
            "Complete Blood Count (CBC) — Interpretation Guide\n\n"
            "The CBC is the most commonly ordered blood test. Understanding its components:\n\n"
            "Hemoglobin (Hb): Normal: Men 13-17 g/dL, Women 12-16 g/dL. Low = anemia. "
            "High = polycythemia (dehydration, COPD, polycythemia vera).\n\n"
            "WBC Count: Normal 4,000-11,000/µL. Leukocytosis (>11,000): bacterial infection, "
            "inflammation, stress, steroids, leukemia. Leukopenia (<4,000): viral infection, "
            "bone marrow failure, chemotherapy, autoimmune.\n\n"
            "WBC Differential: Neutrophilia — bacterial infection, steroids. Lymphocytosis — viral "
            "infection, CLL. Eosinophilia — allergies, parasites, drug reactions. Monocytosis — "
            "chronic infections (TB), autoimmune. Basophilia — rare, CML.\n\n"
            "Platelet Count: Normal 150,000-400,000/µL. Thrombocytopenia (<150,000): Dengue, ITP, "
            "DIC, TTP/HUS, liver disease, drugs, bone marrow suppression. Thrombocytosis (>400,000): "
            "reactive (infection, iron deficiency, post-splenectomy), essential thrombocythemia.\n\n"
            "RBC Indices: MCV (size — micro/normo/macrocytic), MCH (hemoglobin per cell), MCHC "
            "(concentration), RDW (variation — elevated in iron deficiency, mixed deficiency).\n\n"
            "Peripheral Blood Smear: Adds morphological information — target cells (thalassemia, "
            "liver disease), schistocytes (DIC, TTP), spherocytes (autoimmune hemolysis), "
            "sickle cells, hypersegmented neutrophils (B12/folate deficiency)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "test",
            "subcategory": "hematology",
            "doc_type": "hand_written",
        },
    },
    {
        "page_content": (
            "Common Blood Chemistry Tests — What They Mean\n\n"
            "Basic Metabolic Panel (BMP):\n"
            "- Glucose: Fasting 70-100 mg/dL. High: diabetes. Low: insulin excess, adrenal insufficiency.\n"
            "- Sodium (Na): 136-145 mEq/L. Low: SIADH, diuretics, heart failure. High: dehydration, "
            "diabetes insipidus.\n"
            "- Potassium (K): 3.5-5.0 mEq/L. Low: diuretics, vomiting, diarrhea (ECG: U waves). "
            "High: renal failure, ACE inhibitors, acidosis (ECG: peaked T waves, fatal arrhythmias).\n"
            "- Creatinine: 0.7-1.3 mg/dL (men). Reflects kidney function. Used to calculate eGFR.\n"
            "- BUN: 7-20 mg/dL. Elevated: renal failure, dehydration, GI bleeding, high protein diet.\n"
            "- Calcium: 8.5-10.5 mg/dL. High: hyperparathyroidism, malignancy, vitamin D excess. "
            "Low: hypoparathyroidism, vitamin D deficiency, CKD.\n\n"
            "Inflammatory Markers:\n"
            "- CRP (C-Reactive Protein): <10 mg/L normal. Rises rapidly (6-8 hr) in infection/"
            "inflammation. More specific than ESR. High-sensitivity CRP (hs-CRP) for cardiac risk.\n"
            "- ESR (Erythrocyte Sedimentation Rate): <20 mm/hr (age-dependent). Non-specific marker "
            "of inflammation. Very high (>100): malignancy, temporal arteritis, multiple myeloma, "
            "severe infection. Slow to rise and fall.\n\n"
            "Coagulation: PT/INR (extrinsic pathway — monitors Warfarin), aPTT (intrinsic — monitors "
            "Heparin), D-Dimer (fibrin degradation — elevated in PE, DVT, DIC, but non-specific)."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "test",
            "subcategory": "biochemistry",
            "doc_type": "hand_written",
        },
    },
    # ---- MALARIA / TROPICAL ----
    {
        "page_content": (
            "Malaria — Diagnosis and Management in Endemic Areas\n\n"
            "Malaria is caused by Plasmodium species transmitted by female Anopheles mosquitoes. "
            "Species: P. falciparum (most severe/fatal), P. vivax (most common in South Asia, "
            "relapse from liver hypnozoites), P. ovale (relapse), P. malariae, P. knowlesi.\n\n"
            "Symptoms: Cyclic high-grade fever with chills and rigors (tertian — P. vivax/falciparum "
            "every 48hr, quartan — P. malariae every 72hr), headache, myalgia, nausea, vomiting, "
            "sweating. Severe malaria (P. falciparum): cerebral malaria (altered sensorium, seizures), "
            "severe anemia, renal failure, ARDS, hypoglycemia, DIC.\n\n"
            "Diagnostic Tests: Peripheral Blood Smear — thick film (detection) and thin film (species "
            "identification) — GOLD STANDARD. Rapid Diagnostic Test (RDT) — detects HRP2 "
            "(P. falciparum) and pLDH (all species). CBC (thrombocytopenia very common, anemia), "
            "LFT, Renal Function, Blood Glucose, Lactate (severity markers).\n\n"
            "Treatment: Uncomplicated P. vivax — Chloroquine + Primaquine (14 days, check G6PD first "
            "to prevent hemolysis). Uncomplicated P. falciparum — ACT (Artemisinin-based Combination "
            "Therapy: Artemether-Lumefantrine or Artesunate-Mefloquine). Severe malaria — IV "
            "Artesunate (drug of choice), ICU care, blood transfusion if needed."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "infectious",
            "doc_type": "hand_written",
        },
    },
    # ---- BACK PAIN ----
    {
        "page_content": (
            "Back Pain — Red Flags, Differential Diagnosis, and Management\n\n"
            "Back pain is one of the most common complaints in primary care. Most cases (90%) are "
            "mechanical/non-specific and resolve within 4-6 weeks.\n\n"
            "Mechanical (Common): Muscle strain/spasm, Degenerative disc disease, Facet joint "
            "arthropathy, Lumbar spondylosis, Herniated disc (sciatica — radiculopathy L4/L5/S1).\n\n"
            "Red Flags — DO NOT MISS:\n"
            "- Cauda Equina Syndrome (SURGICAL EMERGENCY): bilateral leg weakness, saddle anesthesia, "
            "bladder/bowel dysfunction (retention or incontinence). MRI URGENT.\n"
            "- Malignancy: age >50, unexplained weight loss, history of cancer, pain at rest/night.\n"
            "- Infection (Spinal Abscess/Discitis): fever, IV drug use, immunocompromised, recent procedure.\n"
            "- Fracture: trauma, osteoporosis, steroid use.\n"
            "- Abdominal Aortic Aneurysm: sudden back pain + pulsatile abdominal mass → vascular emergency.\n\n"
            "Diagnostic Tests: Usually NO imaging needed for acute non-specific back pain (<6 weeks). "
            "MRI Lumbar Spine (gold standard if red flags or persistent >6 weeks, radiculopathy). "
            "X-Ray Lumbar Spine (degenerative changes, fractures, spondylolisthesis). CT (if MRI "
            "contraindicated). Nerve Conduction Studies/EMG (if radiculopathy). ESR, CRP (infection/"
            "malignancy). CBC, PSA if malignancy suspected.\n\n"
            "Treatment: Reassurance (most cases self-limiting), NSAIDs (first-line analgesic), "
            "Muscle relaxants (short course), Physical therapy, Avoid bed rest. Surgery only for "
            "cauda equina, progressive neurological deficit, or refractory radiculopathy."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "symptom",
            "subcategory": "musculoskeletal",
            "doc_type": "hand_written",
        },
    },
    # ---- DIABETES COMPLICATIONS ----
    {
        "page_content": (
            "Diabetic Complications — Screening and Prevention\n\n"
            "Diabetes affects virtually every organ system. Regular screening prevents morbidity.\n\n"
            "Microvascular Complications:\n"
            "1. Diabetic Retinopathy: Leading cause of blindness in working-age adults. Screen: "
            "Annual dilated fundoscopy or fundus photography. Stages: non-proliferative → "
            "proliferative. Treatment: Laser photocoagulation, Anti-VEGF injections.\n"
            "2. Diabetic Nephropathy: Screen: Annual Urine Albumin-to-Creatinine Ratio (UACR) "
            "and eGFR. Microalbuminuria (30-300 mg/g) is earliest sign. ACE inhibitors/ARBs "
            "are renoprotective. SGLT2 inhibitors show kidney benefits.\n"
            "3. Diabetic Neuropathy: Distal symmetric polyneuropathy (glove-and-stocking pattern, "
            "burning, tingling, numbness). Screening: 10g monofilament test, vibration sense. "
            "Autonomic neuropathy: postural hypotension, gastroparesis, erectile dysfunction.\n\n"
            "Macrovascular Complications: Coronary Artery Disease, Cerebrovascular Disease, "
            "Peripheral Arterial Disease (claudication, non-healing ulcers). Screen: Lipid Profile "
            "(annually), ECG, ABI (Ankle-Brachial Index) if symptomatic.\n\n"
            "Diabetic Foot: Combination of neuropathy + vascular disease + infection. Daily foot "
            "examination, proper footwear, monofilament testing, ABI. Ulcer classification: "
            "Wagner grade 0-5. Treat aggressively — may lead to amputation if neglected.\n\n"
            "Monitoring Schedule: HbA1c every 3 months (target <7%), FBS and PPBS, Annual eye exam, "
            "Annual kidney screen (UACR + eGFR), Annual foot exam, Lipid Profile, BP every visit."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "diagnosis",
            "subcategory": "endocrine",
            "doc_type": "hand_written",
        },
    },
    # ---- COMMON MEDICAL HISTORY ITEMS ----
    {
        "page_content": (
            "Medical History Taking — Key Elements and Their Clinical Significance\n\n"
            "A thorough medical history is the foundation of diagnosis. Key components:\n\n"
            "Past Medical History (PMH): Chronic diseases like Diabetes, Hypertension, Asthma, "
            "Heart Disease, CKD, Thyroid disorders, Cancer, HIV/AIDS, Hepatitis B/C, Tuberculosis, "
            "Epilepsy, Psychiatric conditions. Each has implications for current presentation and "
            "drug interactions.\n\n"
            "Surgical History: Previous surgeries (appendectomy, cholecystectomy, C-section, "
            "cardiac surgery), anesthesia complications, blood transfusion reactions.\n\n"
            "Medication History: Current medications (prescription and OTC), drug allergies "
            "(CRITICAL — always document type of reaction), herbal/traditional medicines. "
            "Common drug interactions: Warfarin (many interactions), MAOIs (tyramine-rich food), "
            "Metformin (contrast dye, alcohol), Statins (grapefruit, CYP3A4 inhibitors).\n\n"
            "Family History: Diabetes, Hypertension, Heart Disease, Cancer (especially breast, "
            "colon, ovarian), Autoimmune conditions, Genetic disorders (Sickle Cell, Thalassemia, "
            "G6PD deficiency). First-degree relatives most relevant.\n\n"
            "Social History: Smoking (pack-years = packs/day × years), Alcohol (units/week, CAGE "
            "questionnaire), Recreational drug use, Occupation (asbestos → mesothelioma, "
            "coal dust → pneumoconiosis), Travel history (malaria, dengue endemic areas), "
            "Sexual history (STI risk).\n\n"
            "Allergy Documentation: Drug allergies must specify: drug name, reaction type "
            "(anaphylaxis vs intolerance vs side effect), severity, when it occurred."
        ),
        "metadata": {
            "source": "vaidyabarta_knowledge_base",
            "category": "history",
            "subcategory": "general",
            "doc_type": "hand_written",
        },
    },
]


# =============================================================================
# TEMPLATE-BASED DOCUMENT GENERATION
# =============================================================================
# For items not covered by hand-written scenarios, we create template-based
# documents grouped by medical category. These are less detailed but ensure
# the RAG system has some knowledge about every item in the VaidyaBarta data.
#
# GROUPING STRATEGY:
#   Instead of one document per item (too granular, bad for retrieval),
#   we group related items into category documents (5-15 items each).
#   This gives chunks more context and meaning.
# =============================================================================

# Medical categories for grouping symptoms
SYMPTOM_CATEGORIES = {
    "Pain Symptoms": [
        "chest pain", "abdominal pain", "back pain", "headache", "joint pain",
        "neck pain", "pelvic pain", "muscle pain", "ear pain", "eye pain",
        "facial pain", "flank pain", "groin pain", "shoulder pain", "knee pain",
        "hip pain", "leg pain", "arm pain", "bone pain", "testicular pain",
    ],
    "Respiratory Symptoms": [
        "cough", "shortness of breath", "wheezing", "breathlessness", "dyspnea",
        "sputum", "hemoptysis", "stridor", "snoring", "nasal congestion",
        "sore throat", "hoarseness", "runny nose",
    ],
    "Gastrointestinal Symptoms": [
        "nausea", "vomiting", "diarrhea", "constipation", "bloating",
        "heartburn", "dysphagia", "loss of appetite", "blood in stool",
        "abdominal distension", "rectal bleeding", "indigestion",
    ],
    "Neurological Symptoms": [
        "dizziness", "vertigo", "seizure", "numbness", "tingling",
        "weakness", "tremor", "confusion", "memory loss", "fainting",
        "syncope", "paralysis", "speech difficulty",
    ],
    "Skin Symptoms": [
        "rash", "itching", "swelling", "bruising", "skin lesion",
        "hair loss", "nail changes", "wound", "ulcer", "discoloration",
    ],
    "Cardiovascular Symptoms": [
        "palpitation", "chest tightness", "edema", "swollen legs",
        "irregular heartbeat", "high blood pressure", "low blood pressure",
    ],
    "Urinary Symptoms": [
        "burning urination", "frequent urination", "blood in urine",
        "incontinence", "urinary retention", "nocturia", "cloudy urine",
    ],
    "Constitutional Symptoms": [
        "fever", "fatigue", "weight loss", "weight gain", "night sweats",
        "malaise", "loss of appetite", "dehydration",
    ],
    "Eye Symptoms": [
        "blurred vision", "double vision", "eye redness", "eye discharge",
        "visual loss", "photophobia", "floaters",
    ],
    "ENT Symptoms": [
        "hearing loss", "tinnitus", "ear discharge", "nasal bleeding",
        "mouth ulcer", "difficulty swallowing", "lump in throat",
    ],
    "Mental Health Symptoms": [
        "anxiety", "depression", "insomnia", "mood changes", "irritability",
        "suicidal thoughts", "hallucinations", "panic attacks",
    ],
    "Reproductive Symptoms": [
        "menstrual irregularity", "vaginal bleeding", "vaginal discharge",
        "breast lump", "erectile dysfunction", "infertility",
    ],
}

# Medical categories for grouping diagnoses
DIAGNOSIS_CATEGORIES = {
    "Cardiovascular Diseases": [
        "hypertension", "heart failure", "coronary artery disease", "atrial fibrillation",
        "myocardial infarction", "angina", "cardiomyopathy", "valvular heart disease",
        "deep vein thrombosis", "pulmonary embolism",
    ],
    "Respiratory Diseases": [
        "asthma", "copd", "pneumonia", "tuberculosis", "bronchitis",
        "lung cancer", "pleural effusion", "pulmonary fibrosis",
    ],
    "Endocrine Disorders": [
        "diabetes", "thyroid", "cushing", "addison", "pcos",
        "growth hormone", "pituitary", "adrenal",
    ],
    "Gastrointestinal Diseases": [
        "gerd", "peptic ulcer", "inflammatory bowel", "irritable bowel",
        "celiac", "pancreatitis", "cholecystitis", "appendicitis",
        "hepatitis", "cirrhosis", "gallstone",
    ],
    "Infectious Diseases": [
        "malaria", "dengue", "typhoid", "tuberculosis", "hiv",
        "hepatitis", "pneumonia", "uti", "sepsis", "meningitis",
    ],
    "Neurological Diseases": [
        "stroke", "epilepsy", "parkinson", "alzheimer", "migraine",
        "multiple sclerosis", "neuropathy", "meningitis",
    ],
    "Musculoskeletal Diseases": [
        "arthritis", "osteoporosis", "gout", "fracture", "spondylosis",
        "disc herniation", "fibromyalgia", "lupus",
    ],
    "Renal Diseases": [
        "chronic kidney", "nephrotic", "nephritic", "renal stone",
        "acute kidney injury", "pyelonephritis",
    ],
    "Hematological Disorders": [
        "anemia", "leukemia", "lymphoma", "thalassemia", "sickle cell",
        "thrombocytopenia", "hemophilia", "myeloma",
    ],
    "Psychiatric Disorders": [
        "depression", "anxiety", "schizophrenia", "bipolar", "ocd",
        "ptsd", "adhd", "eating disorder",
    ],
    "Dermatological Conditions": [
        "eczema", "psoriasis", "acne", "dermatitis", "vitiligo",
        "fungal", "scabies", "urticaria",
    ],
    "Oncological Conditions": [
        "cancer", "carcinoma", "tumor", "malignancy", "neoplasm",
        "sarcoma", "melanoma",
    ],
}

# Medical test categories
TEST_CATEGORIES = {
    "Blood Chemistry Tests": [
        "glucose", "sugar", "hba1c", "cholesterol", "triglyceride",
        "creatinine", "urea", "bun", "uric acid", "bilirubin",
        "albumin", "protein", "calcium", "phosphate", "magnesium",
        "sodium", "potassium", "chloride", "bicarbonate",
    ],
    "Hematology Tests": [
        "cbc", "hemoglobin", "platelet", "wbc", "rbc", "esr",
        "reticulocyte", "peripheral smear", "coagulation", "pt", "inr",
        "aptt", "d-dimer", "fibrinogen", "bleeding time",
    ],
    "Liver Function Tests": [
        "alt", "ast", "sgpt", "sgot", "alkaline phosphatase", "ggt",
        "bilirubin", "albumin", "protein", "ldh",
    ],
    "Kidney Function Tests": [
        "creatinine", "urea", "bun", "egfr", "cystatin",
        "urine routine", "urine culture", "microalbumin",
    ],
    "Thyroid Tests": [
        "tsh", "t3", "t4", "free t3", "free t4", "thyroid",
        "anti-tpo", "thyroglobulin",
    ],
    "Cardiac Markers": [
        "troponin", "ck-mb", "bnp", "nt-probnp", "ecg",
        "echo", "stress test", "holter",
    ],
    "Hormone Tests": [
        "cortisol", "acth", "testosterone", "estrogen", "progesterone",
        "lh", "fsh", "prolactin", "growth hormone", "insulin",
        "hcg", "dhea", "aldosterone", "renin",
    ],
    "Immunology Tests": [
        "ana", "anti-ccp", "rheumatoid factor", "complement",
        "immunoglobulin", "ige", "autoimmune", "hla",
    ],
    "Microbiology Tests": [
        "culture", "sensitivity", "gram stain", "afb", "fungal",
        "blood culture", "urine culture", "sputum culture",
    ],
    "Imaging Studies": [
        "x-ray", "ct scan", "mri", "ultrasound", "doppler",
        "mammography", "dexa", "pet scan", "angiography",
    ],
    "Tumor Markers": [
        "psa", "cea", "ca-125", "ca 19-9", "afp", "hcg",
        "ca 15-3", "ldh",
    ],
    "Infectious Disease Tests": [
        "hiv", "hbsag", "anti-hcv", "vdrl", "malaria", "dengue",
        "widal", "mantoux", "covid", "rapid test",
    ],
}


def categorize_item(item, categories):
    """
    Find which category a medical item belongs to by keyword matching.

    Args:
        item: The medical term (string) to categorize
        categories: Dict of {category_name: [keywords]}

    Returns:
        Category name if found, else "Other"
    """
    item_lower = item.lower()
    for category, keywords in categories.items():
        for keyword in keywords:
            if keyword in item_lower:
                return category
    return "Other"


def create_template_documents(raw_data):
    """
    Create template-based documents by grouping related items.

    STRATEGY:
        1. Group each item by medical category using keyword matching
        2. For each group, create a single document listing all items
           with a template description
        3. This ensures every item in VaidyaBarta data is searchable

    WHY GROUP instead of one-doc-per-item?
        - A document with just "Chest pain" has zero context for RAG
        - Grouped documents provide related terms together
        - Better chunk quality → better retrieval
        - Fewer, richer documents > many empty documents

    Args:
        raw_data: dict with complaints, diagnoses, tests, history lists

    Returns:
        list of document dicts with page_content and metadata
    """
    documents = []

    # --- GROUP SYMPTOMS ---
    symptom_groups = {}
    for complaint in raw_data["complaints"]:
        category = categorize_item(complaint, SYMPTOM_CATEGORIES)
        if category not in symptom_groups:
            symptom_groups[category] = []
        symptom_groups[category].append(complaint)

    for category, items in symptom_groups.items():
        items_list = ", ".join(items[:30])  # Cap at 30 to avoid too-long docs
        remaining = f" (and {len(items) - 30} more)" if len(items) > 30 else ""
        doc = {
            "page_content": (
                f"Chief Complaints — {category}\n\n"
                f"The following symptoms/chief complaints fall under {category} and are commonly "
                f"encountered in clinical practice. These are used in the VaidyaBarta medical "
                f"application for patient intake and symptom documentation.\n\n"
                f"Symptoms in this category: {items_list}{remaining}.\n\n"
                f"When a patient presents with any of these symptoms, a systematic approach "
                f"should be followed: detailed history (onset, duration, severity, aggravating/"
                f"relieving factors), physical examination, and appropriate investigations "
                f"based on the clinical context."
            ),
            "metadata": {
                "source": "vaidyabarta_knowledge_base",
                "category": "symptom",
                "subcategory": category.lower().replace(" ", "_"),
                "doc_type": "template_based",
            },
        }
        documents.append(doc)

    # --- GROUP DIAGNOSES ---
    diagnosis_groups = {}
    for diagnosis in raw_data["diagnoses"]:
        category = categorize_item(diagnosis, DIAGNOSIS_CATEGORIES)
        if category not in diagnosis_groups:
            diagnosis_groups[category] = []
        diagnosis_groups[category].append(diagnosis)

    for category, items in diagnosis_groups.items():
        items_list = ", ".join(items[:30])
        remaining = f" (and {len(items) - 30} more)" if len(items) > 30 else ""
        doc = {
            "page_content": (
                f"Medical Diagnoses — {category}\n\n"
                f"The following diagnoses fall under {category} and are part of the VaidyaBarta "
                f"medical application's diagnostic database.\n\n"
                f"Conditions in this category: {items_list}{remaining}.\n\n"
                f"Each condition requires specific diagnostic criteria, laboratory investigations, "
                f"imaging studies, and a tailored treatment plan. Differential diagnosis should "
                f"always be considered within the clinical context."
            ),
            "metadata": {
                "source": "vaidyabarta_knowledge_base",
                "category": "diagnosis",
                "subcategory": category.lower().replace(" ", "_"),
                "doc_type": "template_based",
            },
        }
        documents.append(doc)

    # --- GROUP MEDICAL TESTS ---
    test_groups = {}
    for test in raw_data["tests"]:
        category = categorize_item(test, TEST_CATEGORIES)
        if category not in test_groups:
            test_groups[category] = []
        test_groups[category].append(test)

    for category, items in test_groups.items():
        items_list = ", ".join(items[:30])
        remaining = f" (and {len(items) - 30} more)" if len(items) > 30 else ""
        doc = {
            "page_content": (
                f"Medical Tests — {category}\n\n"
                f"The following laboratory tests and investigations fall under {category}. "
                f"These are available in the VaidyaBarta medical application for ordering "
                f"and tracking patient investigations.\n\n"
                f"Tests in this category: {items_list}{remaining}.\n\n"
                f"Test selection should be guided by the clinical presentation, differential "
                f"diagnosis, and cost-effectiveness. Results should always be interpreted "
                f"in the clinical context, not in isolation."
            ),
            "metadata": {
                "source": "vaidyabarta_knowledge_base",
                "category": "test",
                "subcategory": category.lower().replace(" ", "_"),
                "doc_type": "template_based",
            },
        }
        documents.append(doc)

    # --- MEDICAL HISTORY (grouped into fewer categories) ---
    history_categories = {
        "Chronic Conditions": [
            "diabetes", "hypertension", "asthma", "copd", "heart",
            "kidney", "liver", "thyroid", "epilepsy", "cancer",
        ],
        "Lifestyle Factors": [
            "smoking", "alcohol", "tobacco", "drug", "exercise",
            "diet", "obesity", "sedentary",
        ],
        "Surgical History": [
            "surgery", "appendectomy", "cholecystectomy", "cesarean",
            "bypass", "transplant", "amputation",
        ],
        "Medications": [
            "inhaler", "insulin", "aspirin", "warfarin", "statin",
            "metformin", "steroid", "antibiotic",
        ],
        "Family and Genetic": [
            "family", "genetic", "hereditary", "congenital",
        ],
    }

    history_groups = {}
    for item in raw_data["history"]:
        category = categorize_item(item, history_categories)
        if category not in history_groups:
            history_groups[category] = []
        history_groups[category].append(item)

    for category, items in history_groups.items():
        items_list = ", ".join(items[:30])
        remaining = f" (and {len(items) - 30} more)" if len(items) > 30 else ""
        doc = {
            "page_content": (
                f"Medical History Items — {category}\n\n"
                f"The following medical history items under {category} are commonly documented "
                f"during patient intake in the VaidyaBarta application.\n\n"
                f"Items: {items_list}{remaining}.\n\n"
                f"A thorough medical history is the cornerstone of clinical diagnosis. Each "
                f"item should be explored in detail: duration, severity, current status, "
                f"medications, and impact on current presentation."
            ),
            "metadata": {
                "source": "vaidyabarta_knowledge_base",
                "category": "history",
                "subcategory": category.lower().replace(" ", "_"),
                "doc_type": "template_based",
            },
        }
        documents.append(doc)

    return documents


def main():
    """
    Main pipeline: Load raw data → Create documents → Save to JSON.
    """
    print("=" * 60)
    print("  Medical Knowledge Base — Data Preparation")
    print("=" * 60)

    # Step 1: Load raw data
    raw_data = load_raw_data()

    # Step 2: Combine hand-written + template-based documents
    print(f"\n📝 Hand-written medical scenarios: {len(HAND_WRITTEN_SCENARIOS)}")

    template_docs = create_template_documents(raw_data)
    print(f"📄 Template-based category documents: {len(template_docs)}")

    all_documents = HAND_WRITTEN_SCENARIOS + template_docs
    print(f"📚 Total documents: {len(all_documents)}")

    # Step 3: Save to processed directory
    output_path = PROCESSED_DIR / "medical_knowledge_base.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_documents, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved to: {output_path}")

    # Step 4: Print summary statistics
    print("\n📊 Document Statistics:")
    categories = {}
    doc_types = {}
    for doc in all_documents:
        cat = doc["metadata"]["category"]
        dtype = doc["metadata"]["doc_type"]
        categories[cat] = categories.get(cat, 0) + 1
        doc_types[dtype] = doc_types.get(dtype, 0) + 1

    print("   By category:")
    for cat, count in sorted(categories.items()):
        print(f"     {cat}: {count}")
    print("   By type:")
    for dtype, count in sorted(doc_types.items()):
        print(f"     {dtype}: {count}")

    # Step 5: Quick content preview
    print("\n📖 Sample document (first hand-written):")
    print(f"   Title: {all_documents[0]['page_content'][:60]}...")
    print(f"   Length: {len(all_documents[0]['page_content'])} chars")
    print(f"   Metadata: {all_documents[0]['metadata']}")

    print("\n" + "=" * 60)
    print("  ✅ Data preparation complete!")
    print("  Next: Run src/1_basic_chain.py to start learning LCEL")
    print("=" * 60)


if __name__ == "__main__":
    main()
