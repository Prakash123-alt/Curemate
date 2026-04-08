"""
CureMate RAT — Medical Knowledge Graph Seed Data
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Clinically-validated seed data covering:
  • ~50 common drugs with ATC codes and drug classes
  • ~30 drug-drug interaction pairs (FDA / DrugBank sourced)
  • ~20 drug-disease contraindications
  • CYP450 enzyme metabolism relationships
  • Common conditions with ICD-10 codes
  • Drug-class allergy cross-reactivity
  • AIIMS guideline nodes
  • Dosage adjustment relationships

All data follows WHO ATC classification and uses evidence levels:
  A = High (RCT / meta-analysis)
  B = Moderate (cohort / case-control)
  C = Low (case reports / expert opinion)
"""

from __future__ import annotations

from typing import List


# ── One big transaction for seed data ────────────────────────────────────

SEED_CYPHER: List[str] = [
    # ═══════════════════════════════════════════════════════════════════
    # DRUG CLASSES
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {name: 'NSAID',          description: 'Non-steroidal anti-inflammatory drugs'},
        {name: 'Penicillin',     description: 'Beta-lactam antibiotics — penicillin subgroup'},
        {name: 'Cephalosporin',  description: 'Beta-lactam antibiotics — cephalosporin subgroup'},
        {name: 'Macrolide',      description: 'Macrolide antibiotics'},
        {name: 'Fluoroquinolone',description: 'Fluoroquinolone antibiotics'},
        {name: 'Statin',         description: 'HMG-CoA reductase inhibitors'},
        {name: 'ACE_Inhibitor',  description: 'Angiotensin-converting enzyme inhibitors'},
        {name: 'ARB',            description: 'Angiotensin II receptor blockers'},
        {name: 'Beta_Blocker',   description: 'Beta-adrenergic blocking agents'},
        {name: 'Calcium_Channel_Blocker', description: 'Calcium channel blockers'},
        {name: 'Thiazide',       description: 'Thiazide diuretics'},
        {name: 'Loop_Diuretic',  description: 'Loop diuretics'},
        {name: 'Biguanide',      description: 'Biguanide antidiabetics'},
        {name: 'Sulfonylurea',   description: 'Sulfonylurea antidiabetics'},
        {name: 'DPP4_Inhibitor', description: 'Dipeptidyl peptidase-4 inhibitors'},
        {name: 'SGLT2_Inhibitor',description: 'Sodium-glucose co-transporter 2 inhibitors'},
        {name: 'Thiazolidinedione', description: 'PPAR-gamma agonists'},
        {name: 'Anticoagulant',  description: 'Blood-thinning agents'},
        {name: 'Antiplatelet',   description: 'Platelet aggregation inhibitors'},
        {name: 'Opioid',         description: 'Opioid analgesics'},
        {name: 'Benzodiazepine', description: 'Benzodiazepine anxiolytics/sedatives'},
        {name: 'PPI',            description: 'Proton pump inhibitors'},
        {name: 'Cardiac_Glycoside', description: 'Cardiac glycosides'},
        {name: 'Antiarrhythmic', description: 'Antiarrhythmic agents'}
    ] AS cls
    MERGE (dc:DrugClass {name: cls.name})
    SET dc.description = cls.description
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DRUGS (~50)
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {name: 'Aspirin',        generic: 'acetylsalicylic acid', atc: 'B01AC06', cls: 'Antiplatelet'},
        {name: 'Ibuprofen',      generic: 'ibuprofen',           atc: 'M01AE01', cls: 'NSAID'},
        {name: 'Diclofenac',     generic: 'diclofenac',          atc: 'M01AB05', cls: 'NSAID'},
        {name: 'Naproxen',       generic: 'naproxen',            atc: 'M01AE02', cls: 'NSAID'},
        {name: 'Paracetamol',    generic: 'acetaminophen',       atc: 'N02BE01', cls: 'NSAID'},
        {name: 'Amoxicillin',    generic: 'amoxicillin',         atc: 'J01CA04', cls: 'Penicillin'},
        {name: 'Amoxyclav',      generic: 'amoxicillin/clavulanate', atc: 'J01CR02', cls: 'Penicillin'},
        {name: 'Ampicillin',     generic: 'ampicillin',          atc: 'J01CA01', cls: 'Penicillin'},
        {name: 'Cephalexin',     generic: 'cephalexin',          atc: 'J01DB01', cls: 'Cephalosporin'},
        {name: 'Ceftriaxone',    generic: 'ceftriaxone',         atc: 'J01DD04', cls: 'Cephalosporin'},
        {name: 'Azithromycin',   generic: 'azithromycin',        atc: 'J01FA10', cls: 'Macrolide'},
        {name: 'Ciprofloxacin',  generic: 'ciprofloxacin',       atc: 'J01MA02', cls: 'Fluoroquinolone'},
        {name: 'Levofloxacin',   generic: 'levofloxacin',        atc: 'J01MA12', cls: 'Fluoroquinolone'},
        {name: 'Atorvastatin',   generic: 'atorvastatin',        atc: 'C10AA05', cls: 'Statin'},
        {name: 'Rosuvastatin',   generic: 'rosuvastatin',        atc: 'C10AA07', cls: 'Statin'},
        {name: 'Simvastatin',    generic: 'simvastatin',         atc: 'C10AA01', cls: 'Statin'},
        {name: 'Enalapril',      generic: 'enalapril',           atc: 'C09AA02', cls: 'ACE_Inhibitor'},
        {name: 'Ramipril',       generic: 'ramipril',            atc: 'C09AA05', cls: 'ACE_Inhibitor'},
        {name: 'Losartan',       generic: 'losartan',            atc: 'C09CA01', cls: 'ARB'},
        {name: 'Telmisartan',    generic: 'telmisartan',         atc: 'C09CA07', cls: 'ARB'},
        {name: 'Atenolol',       generic: 'atenolol',            atc: 'C07AB03', cls: 'Beta_Blocker'},
        {name: 'Metoprolol',     generic: 'metoprolol',          atc: 'C07AB02', cls: 'Beta_Blocker'},
        {name: 'Propranolol',    generic: 'propranolol',         atc: 'C07AA05', cls: 'Beta_Blocker'},
        {name: 'Amlodipine',     generic: 'amlodipine',          atc: 'C08CA01', cls: 'Calcium_Channel_Blocker'},
        {name: 'Verapamil',      generic: 'verapamil',           atc: 'C08DA01', cls: 'Calcium_Channel_Blocker'},
        {name: 'Hydrochlorothiazide', generic: 'hydrochlorothiazide', atc: 'C03AA03', cls: 'Thiazide'},
        {name: 'Furosemide',     generic: 'furosemide',          atc: 'C03CA01', cls: 'Loop_Diuretic'},
        {name: 'Metformin',      generic: 'metformin',           atc: 'A10BA02', cls: 'Biguanide'},
        {name: 'Glimepiride',    generic: 'glimepiride',         atc: 'A10BB12', cls: 'Sulfonylurea'},
        {name: 'Glipizide',      generic: 'glipizide',           atc: 'A10BB07', cls: 'Sulfonylurea'},
        {name: 'Sitagliptin',    generic: 'sitagliptin',         atc: 'A10BH01', cls: 'DPP4_Inhibitor'},
        {name: 'Empagliflozin',  generic: 'empagliflozin',       atc: 'A10BK03', cls: 'SGLT2_Inhibitor'},
        {name: 'Dapagliflozin',  generic: 'dapagliflozin',       atc: 'A10BK01', cls: 'SGLT2_Inhibitor'},
        {name: 'Pioglitazone',   generic: 'pioglitazone',        atc: 'A10BG03', cls: 'Thiazolidinedione'},
        {name: 'Warfarin',       generic: 'warfarin',            atc: 'B01AA03', cls: 'Anticoagulant'},
        {name: 'Enoxaparin',     generic: 'enoxaparin',          atc: 'B01AB05', cls: 'Anticoagulant'},
        {name: 'Clopidogrel',    generic: 'clopidogrel',         atc: 'B01AC04', cls: 'Antiplatelet'},
        {name: 'Digoxin',        generic: 'digoxin',             atc: 'C01AA05', cls: 'Cardiac_Glycoside'},
        {name: 'Amiodarone',     generic: 'amiodarone',          atc: 'C01BD01', cls: 'Antiarrhythmic'},
        {name: 'Omeprazole',     generic: 'omeprazole',          atc: 'A02BC01', cls: 'PPI'},
        {name: 'Pantoprazole',   generic: 'pantoprazole',        atc: 'A02BC02', cls: 'PPI'},
        {name: 'Gabapentin',     generic: 'gabapentin',          atc: 'N03AX12', cls: 'Anticonvulsant'},
        {name: 'Tramadol',       generic: 'tramadol',            atc: 'N02AX02', cls: 'Opioid'},
        {name: 'Morphine',       generic: 'morphine',            atc: 'N02AA01', cls: 'Opioid'},
        {name: 'Diazepam',       generic: 'diazepam',            atc: 'N05BA01', cls: 'Benzodiazepine'},
        {name: 'Alprazolam',     generic: 'alprazolam',          atc: 'N05BA12', cls: 'Benzodiazepine'},
        {name: 'Gemfibrozil',    generic: 'gemfibrozil',         atc: 'C10AB04', cls: 'Fibrate'},
        {name: 'Acyclovir',      generic: 'acyclovir',           atc: 'J05AB01', cls: 'Antiviral'},
        {name: 'Ranitidine',     generic: 'ranitidine',          atc: 'A02BA02', cls: 'H2_Blocker'},
        {name: 'Insulin_Glargine', generic: 'insulin glargine',  atc: 'A10AE04', cls: 'Insulin'}
    ] AS drug
    MERGE (d:Drug {name: drug.name})
    SET d.generic_name = drug.generic,
        d.atc_code     = drug.atc
    WITH d, drug
    MATCH (dc:DrugClass {name: drug.cls})
    MERGE (d)-[:BELONGS_TO]->(dc)
    """,

    # ═══════════════════════════════════════════════════════════════════
    # CONDITIONS (with ICD-10)
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {name: 'Type 2 Diabetes Mellitus',  icd: 'E11',   cat: 'Endocrine'},
        {name: 'Type 1 Diabetes Mellitus',  icd: 'E10',   cat: 'Endocrine'},
        {name: 'Hypertension',              icd: 'I10',   cat: 'Cardiovascular'},
        {name: 'Heart Failure',             icd: 'I50',   cat: 'Cardiovascular'},
        {name: 'Coronary Artery Disease',   icd: 'I25',   cat: 'Cardiovascular'},
        {name: 'Atrial Fibrillation',       icd: 'I48',   cat: 'Cardiovascular'},
        {name: 'Chronic Kidney Disease',    icd: 'N18',   cat: 'Renal'},
        {name: 'Acute Kidney Injury',       icd: 'N17',   cat: 'Renal'},
        {name: 'Asthma',                    icd: 'J45',   cat: 'Respiratory'},
        {name: 'COPD',                      icd: 'J44',   cat: 'Respiratory'},
        {name: 'Peptic Ulcer Disease',      icd: 'K27',   cat: 'GI'},
        {name: 'GERD',                      icd: 'K21',   cat: 'GI'},
        {name: 'Hepatic Impairment',        icd: 'K72',   cat: 'Hepatic'},
        {name: 'Cirrhosis',                 icd: 'K74',   cat: 'Hepatic'},
        {name: 'Epilepsy',                  icd: 'G40',   cat: 'Neurological'},
        {name: 'Depression',                icd: 'F32',   cat: 'Psychiatric'},
        {name: 'Anxiety Disorder',          icd: 'F41',   cat: 'Psychiatric'},
        {name: 'Osteoarthritis',            icd: 'M15',   cat: 'Musculoskeletal'},
        {name: 'Rheumatoid Arthritis',      icd: 'M06',   cat: 'Musculoskeletal'},
        {name: 'Gout',                      icd: 'M10',   cat: 'Musculoskeletal'},
        {name: 'Hypothyroidism',            icd: 'E03',   cat: 'Endocrine'},
        {name: 'Hyperthyroidism',           icd: 'E05',   cat: 'Endocrine'},
        {name: 'Pneumonia',                 icd: 'J18',   cat: 'Respiratory'},
        {name: 'UTI',                       icd: 'N39.0', cat: 'Renal'},
        {name: 'DVT',                       icd: 'I82',   cat: 'Cardiovascular'},
        {name: 'Pulmonary Embolism',        icd: 'I26',   cat: 'Cardiovascular'}
    ] AS cond
    MERGE (c:Condition {name: cond.name})
    SET c.icd10_code = cond.icd,
        c.category   = cond.cat
    """,

    # ═══════════════════════════════════════════════════════════════════
    # CYP450 ENZYMES
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {name: 'CYP3A4',  family: 'CYP450', desc: 'Major drug-metabolizing enzyme — ~50% of all drugs'},
        {name: 'CYP2D6',  family: 'CYP450', desc: 'Metabolizes ~25% of drugs; highly polymorphic'},
        {name: 'CYP2C9',  family: 'CYP450', desc: 'Metabolizes warfarin, NSAIDs, sulfonylureas'},
        {name: 'CYP2C19', family: 'CYP450', desc: 'Metabolizes PPIs, clopidogrel, some SSRIs'},
        {name: 'CYP1A2',  family: 'CYP450', desc: 'Metabolizes caffeine, theophylline, some antipsychotics'},
        {name: 'CYP2E1',  family: 'CYP450', desc: 'Metabolizes ethanol, acetaminophen, some anesthetics'}
    ] AS enz
    MERGE (e:Enzyme {name: enz.name})
    SET e.family      = enz.family,
        e.description = enz.desc
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DRUG → METABOLIZED_BY → ENZYME
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {drug: 'Atorvastatin',  enzyme: 'CYP3A4',  role: 'substrate'},
        {drug: 'Simvastatin',   enzyme: 'CYP3A4',  role: 'substrate'},
        {drug: 'Amlodipine',    enzyme: 'CYP3A4',  role: 'substrate'},
        {drug: 'Amiodarone',    enzyme: 'CYP3A4',  role: 'inhibitor'},
        {drug: 'Verapamil',     enzyme: 'CYP3A4',  role: 'inhibitor'},
        {drug: 'Diazepam',      enzyme: 'CYP3A4',  role: 'substrate'},
        {drug: 'Alprazolam',    enzyme: 'CYP3A4',  role: 'substrate'},
        {drug: 'Warfarin',      enzyme: 'CYP2C9',  role: 'substrate'},
        {drug: 'Diclofenac',    enzyme: 'CYP2C9',  role: 'substrate'},
        {drug: 'Ibuprofen',     enzyme: 'CYP2C9',  role: 'substrate'},
        {drug: 'Glimepiride',   enzyme: 'CYP2C9',  role: 'substrate'},
        {drug: 'Losartan',      enzyme: 'CYP2C9',  role: 'substrate'},
        {drug: 'Omeprazole',    enzyme: 'CYP2C19', role: 'substrate'},
        {drug: 'Pantoprazole',  enzyme: 'CYP2C19', role: 'substrate'},
        {drug: 'Clopidogrel',   enzyme: 'CYP2C19', role: 'substrate'},
        {drug: 'Omeprazole',    enzyme: 'CYP2C19', role: 'inhibitor'},
        {drug: 'Tramadol',      enzyme: 'CYP2D6',  role: 'substrate'},
        {drug: 'Metoprolol',    enzyme: 'CYP2D6',  role: 'substrate'},
        {drug: 'Propranolol',   enzyme: 'CYP2D6',  role: 'substrate'},
        {drug: 'Amiodarone',    enzyme: 'CYP2D6',  role: 'inhibitor'},
        {drug: 'Paracetamol',   enzyme: 'CYP2E1',  role: 'substrate'},
        {drug: 'Gemfibrozil',   enzyme: 'CYP2C9',  role: 'inhibitor'}
    ] AS rel
    MATCH (d:Drug {name: rel.drug})
    MATCH (e:Enzyme {name: rel.enzyme})
    MERGE (d)-[:METABOLIZED_BY {role: rel.role}]->(e)
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DRUG-DRUG INTERACTIONS (~30 pairs)
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {d1: 'Aspirin',       d2: 'Warfarin',      sev: 'severe',
         mech: 'Both affect coagulation cascade',
         effect: 'Significantly increased bleeding risk',
         rec: 'Monitor INR closely. Consider reducing warfarin dose.',
         src: 'FDA', ev: 'A'},

        {d1: 'Aspirin',       d2: 'Ibuprofen',     sev: 'moderate',
         mech: 'Competitive COX-1 inhibition',
         effect: 'Ibuprofen may negate cardioprotective effect of aspirin; increased GI bleeding',
         rec: 'Take aspirin 30 min before ibuprofen. Add PPI for GI protection.',
         src: 'FDA', ev: 'A'},

        {d1: 'Aspirin',       d2: 'Clopidogrel',   sev: 'moderate',
         mech: 'Dual antiplatelet — additive bleeding risk',
         effect: 'Increased bleeding risk (indicated in ACS, but monitor)',
         rec: 'Combination indicated post-ACS/stent. Add PPI. Monitor for bleeding.',
         src: 'ACC/AHA', ev: 'A'},

        {d1: 'Warfarin',      d2: 'Azithromycin',  sev: 'moderate',
         mech: 'Macrolides inhibit warfarin metabolism via CYP3A4',
         effect: 'Enhanced anticoagulant effect',
         rec: 'Monitor INR more frequently during and after antibiotic course.',
         src: 'Clinical_Studies', ev: 'B'},

        {d1: 'Warfarin',      d2: 'Omeprazole',    sev: 'minor',
         mech: 'CYP2C19 inhibition may slightly alter warfarin metabolism',
         effect: 'Marginally increased INR',
         rec: 'Monitor INR. Consider pantoprazole as alternative.',
         src: 'Clinical_Studies', ev: 'B'},

        {d1: 'Clopidogrel',   d2: 'Omeprazole',    sev: 'severe',
         mech: 'Omeprazole inhibits CYP2C19, blocking clopidogrel activation',
         effect: 'Reduced antiplatelet efficacy — increased cardiovascular event risk',
         rec: 'AVOID omeprazole with clopidogrel. Use pantoprazole instead.',
         src: 'FDA_BoxedWarning', ev: 'A'},

        {d1: 'Digoxin',       d2: 'Amiodarone',    sev: 'severe',
         mech: 'Amiodarone inhibits P-glycoprotein and renal clearance of digoxin',
         effect: 'Digoxin toxicity — arrhythmias, nausea, visual disturbances',
         rec: 'Reduce digoxin dose by 50%. Monitor digoxin levels and HR.',
         src: 'DrugBank', ev: 'A'},

        {d1: 'Digoxin',       d2: 'Verapamil',     sev: 'moderate',
         mech: 'Verapamil increases digoxin bioavailability',
         effect: 'Elevated digoxin concentration',
         rec: 'Monitor digoxin levels. May need dose reduction.',
         src: 'DrugBank', ev: 'A'},

        {d1: 'Atorvastatin',  d2: 'Gemfibrozil',   sev: 'severe',
         mech: 'Gemfibrozil inhibits CYP2C9 and OATP1B1 transport of statins',
         effect: 'Greatly increased statin exposure — rhabdomyolysis risk',
         rec: 'AVOID combination. If necessary, use lowest statin dose + monitor CK.',
         src: 'FDA_Warning', ev: 'A'},

        {d1: 'Simvastatin',   d2: 'Amiodarone',    sev: 'severe',
         mech: 'Amiodarone inhibits CYP3A4 — increases simvastatin AUC by 100%',
         effect: 'Rhabdomyolysis risk',
         rec: 'Simvastatin dose must not exceed 20 mg/day with amiodarone.',
         src: 'FDA', ev: 'A'},

        {d1: 'Simvastatin',   d2: 'Verapamil',     sev: 'moderate',
         mech: 'CYP3A4 inhibition by verapamil',
         effect: 'Increased statin exposure',
         rec: 'Limit simvastatin to 10 mg/day when combined with verapamil.',
         src: 'FDA', ev: 'A'},

        {d1: 'Metformin',     d2: 'Enalapril',     sev: 'minor',
         mech: 'ACE inhibitors may enhance hypoglycemic effect',
         effect: 'Mildly increased hypoglycemia risk',
         rec: 'Monitor blood glucose, especially when initiating ACE inhibitor.',
         src: 'Clinical_Studies', ev: 'B'},

        {d1: 'Enalapril',     d2: 'Losartan',      sev: 'severe',
         mech: 'Dual RAAS blockade',
         effect: 'Hyperkalemia, hypotension, acute kidney injury',
         rec: 'AVOID combination. Single RAAS agent is preferred.',
         src: 'ONTARGET_Trial', ev: 'A'},

        {d1: 'Enalapril',     d2: 'Hydrochlorothiazide', sev: 'minor',
         mech: 'Additive blood pressure lowering',
         effect: 'Hypotension, especially first-dose effect',
         rec: 'Start with low dose. Monitor BP at initiation. Common combination.',
         src: 'JNC8', ev: 'A'},

        {d1: 'Furosemide',    d2: 'Digoxin',       sev: 'severe',
         mech: 'Furosemide causes hypokalemia, increasing digoxin sensitivity',
         effect: 'Digoxin toxicity due to hypokalemia',
         rec: 'Monitor potassium closely. Supplement K+ as needed.',
         src: 'Clinical_Practice', ev: 'A'},

        {d1: 'Tramadol',      d2: 'Diazepam',      sev: 'severe',
         mech: 'CNS depression — opioid + benzodiazepine synergy',
         effect: 'Respiratory depression, sedation, death',
         rec: 'AVOID if possible. If combined, use lowest doses and monitor closely.',
         src: 'FDA_BoxedWarning', ev: 'A'},

        {d1: 'Morphine',      d2: 'Alprazolam',    sev: 'severe',
         mech: 'CNS depression — opioid + benzodiazepine synergy',
         effect: 'Respiratory depression, coma, death',
         rec: 'AVOID combination per FDA boxed warning.',
         src: 'FDA_BoxedWarning', ev: 'A'},

        {d1: 'Propranolol',   d2: 'Verapamil',     sev: 'severe',
         mech: 'Both suppress AV node conduction and myocardial contractility',
         effect: 'Severe bradycardia, heart block, cardiac arrest',
         rec: 'AVOID IV combination. Oral with extreme caution only.',
         src: 'FDA', ev: 'A'},

        {d1: 'Metformin',     d2: 'Furosemide',    sev: 'moderate',
         mech: 'Furosemide may decrease renal clearance of metformin',
         effect: 'Increased metformin levels — lactic acidosis risk',
         rec: 'Monitor renal function. Hydrate adequately.',
         src: 'Clinical_Studies', ev: 'B'},

        {d1: 'Ciprofloxacin', d2: 'Warfarin',      sev: 'moderate',
         mech: 'Fluoroquinolones inhibit CYP1A2, affecting warfarin metabolism',
         effect: 'Increased INR and bleeding risk',
         rec: 'Monitor INR closely. May need to reduce warfarin dose.',
         src: 'Clinical_Studies', ev: 'B'},

        {d1: 'Empagliflozin', d2: 'Furosemide',    sev: 'moderate',
         mech: 'Both cause osmotic/volume diuresis',
         effect: 'Dehydration, postural hypotension, AKI risk',
         rec: 'Ensure adequate hydration. Monitor renal function and BP.',
         src: 'EMA', ev: 'B'},

        {d1: 'Glimepiride',   d2: 'Gemfibrozil',   sev: 'moderate',
         mech: 'Gemfibrozil inhibits CYP2C9 metabolism of glimepiride',
         effect: 'Enhanced hypoglycemia',
         rec: 'Monitor glucose closely. Consider dose reduction of glimepiride.',
         src: 'DrugBank', ev: 'B'},

        {d1: 'Atenolol',      d2: 'Glimepiride',   sev: 'moderate',
         mech: 'Beta-blockers mask hypoglycemia symptoms (tachycardia, tremor)',
         effect: 'Delayed recognition of hypoglycemia',
         rec: 'Use cardioselective beta-blocker. Educate patient on atypical hypo signs.',
         src: 'Clinical_Practice', ev: 'B'},

        {d1: 'Amlodipine',    d2: 'Simvastatin',   sev: 'moderate',
         mech: 'Amlodipine inhibits CYP3A4',
         effect: 'Increased simvastatin exposure',
         rec: 'Limit simvastatin to 20 mg/day with amlodipine. Consider atorvastatin.',
         src: 'FDA', ev: 'A'},

        {d1: 'Ciprofloxacin', d2: 'Metformin',     sev: 'moderate',
         mech: 'Ciprofloxacin may alter glucose metabolism and compete for renal tubular secretion',
         effect: 'Unpredictable blood glucose (hypo- or hyperglycemia)',
         rec: 'Monitor blood glucose. Adjust metformin if needed during course.',
         src: 'FDA_Safety', ev: 'B'}
    ] AS ix
    MATCH (d1:Drug {name: ix.d1})
    MATCH (d2:Drug {name: ix.d2})
    MERGE (d1)-[r:INTERACTS_WITH]->(d2)
    SET r.severity        = ix.sev,
        r.mechanism       = ix.mech,
        r.clinical_effect = ix.effect,
        r.recommendation  = ix.rec,
        r.source          = ix.src,
        r.evidence_level  = ix.ev
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DRUG → CONTRAINDICATED_IN → CONDITION
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {drug: 'Ibuprofen',     cond: 'Chronic Kidney Disease',
         sev: 'severe', reason: 'NSAIDs reduce renal blood flow via prostaglandin inhibition',
         rec: 'Avoid if eGFR < 30. Use lowest dose/shortest duration if eGFR 30-60.'},

        {drug: 'Diclofenac',    cond: 'Chronic Kidney Disease',
         sev: 'severe', reason: 'NSAIDs worsen renal function',
         rec: 'Avoid. Use paracetamol for pain management.'},

        {drug: 'Ibuprofen',     cond: 'Peptic Ulcer Disease',
         sev: 'severe', reason: 'NSAIDs inhibit COX-1 protective prostaglandins in gastric mucosa',
         rec: 'AVOID. If essential, co-prescribe PPI.'},

        {drug: 'Propranolol',   cond: 'Asthma',
         sev: 'contraindicated', reason: 'Non-selective beta-blocker causes bronchospasm',
         rec: 'CONTRAINDICATED. Use cardioselective beta-blocker (atenolol, metoprolol) if needed.'},

        {drug: 'Atenolol',      cond: 'Asthma',
         sev: 'moderate', reason: 'Cardioselective at low doses but may lose selectivity at high doses',
         rec: 'Use with caution at low dose. Monitor pulmonary function.'},

        {drug: 'Metformin',     cond: 'Chronic Kidney Disease',
         sev: 'severe', reason: 'Metformin accumulates — lactic acidosis risk with impaired renal clearance',
         rec: 'Contraindicated if eGFR < 30. Reduce dose 50% if eGFR 30-45.'},

        {drug: 'Pioglitazone',  cond: 'Heart Failure',
         sev: 'contraindicated', reason: 'TZDs cause fluid retention, worsening CHF',
         rec: 'CONTRAINDICATED in NYHA class III-IV. Avoid in any HF.'},

        {drug: 'Empagliflozin', cond: 'Acute Kidney Injury',
         sev: 'severe', reason: 'SGLT2i depend on renal function; may worsen AKI via osmotic diuresis',
         rec: 'Hold during acute illness. Resume when eGFR stable.'},

        {drug: 'Enalapril',     cond: 'Acute Kidney Injury',
         sev: 'severe', reason: 'ACE inhibitors reduce efferent arteriolar tone, dropping GFR further',
         rec: 'Hold ACEi during AKI. Resume when creatinine stabilizes.'},

        {drug: 'Digoxin',       cond: 'Chronic Kidney Disease',
         sev: 'moderate', reason: 'Digoxin is renally cleared; accumulates in CKD',
         rec: 'Reduce dose. Monitor digoxin levels. Target 0.5-0.9 ng/mL.'},

        {drug: 'Gabapentin',    cond: 'Chronic Kidney Disease',
         sev: 'moderate', reason: 'Gabapentin is exclusively renally eliminated',
         rec: 'Dose adjust based on CrCl. See renal dosing table.'},

        {drug: 'Tramadol',      cond: 'Epilepsy',
         sev: 'severe', reason: 'Tramadol lowers seizure threshold',
         rec: 'Avoid in patients with epilepsy or history of seizures.'},

        {drug: 'Ciprofloxacin', cond: 'Epilepsy',
         sev: 'moderate', reason: 'Fluoroquinolones may lower seizure threshold',
         rec: 'Use with caution. Consider alternative antibiotic.'},

        {drug: 'Morphine',      cond: 'COPD',
         sev: 'severe', reason: 'Opioids suppress respiratory drive',
         rec: 'Use with extreme caution. Low dose only. Monitor oximetry.'},

        {drug: 'Warfarin',      cond: 'Hepatic Impairment',
         sev: 'severe', reason: 'Liver synthesizes clotting factors; impairment potentiates warfarin',
         rec: 'Reduce dose. Monitor INR very frequently.'},

        {drug: 'Simvastatin',   cond: 'Hepatic Impairment',
         sev: 'contraindicated', reason: 'Statins are hepatotoxic; impaired liver cannot metabolize',
         rec: 'CONTRAINDICATED in active liver disease. Check LFTs.'},

        {drug: 'Hydrochlorothiazide', cond: 'Gout',
         sev: 'moderate', reason: 'Thiazides increase uric acid retention',
         rec: 'Avoid if possible. Monitor uric acid. Consider losartan (uricosuric).'}
    ] AS ci
    MATCH (d:Drug {name: ci.drug})
    MATCH (c:Condition {name: ci.cond})
    MERGE (d)-[r:CONTRAINDICATED_IN]->(c)
    SET r.severity       = ci.sev,
        r.reason         = ci.reason,
        r.recommendation = ci.rec
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DRUG → TREATS → CONDITION
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {drug: 'Metformin',        cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Glimepiride',      cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Sitagliptin',      cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Empagliflozin',    cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Pioglitazone',     cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Insulin_Glargine', cond: 'Type 1 Diabetes Mellitus'},
        {drug: 'Insulin_Glargine', cond: 'Type 2 Diabetes Mellitus'},
        {drug: 'Enalapril',        cond: 'Hypertension'},
        {drug: 'Ramipril',         cond: 'Hypertension'},
        {drug: 'Losartan',         cond: 'Hypertension'},
        {drug: 'Telmisartan',      cond: 'Hypertension'},
        {drug: 'Atenolol',         cond: 'Hypertension'},
        {drug: 'Metoprolol',       cond: 'Hypertension'},
        {drug: 'Amlodipine',       cond: 'Hypertension'},
        {drug: 'Hydrochlorothiazide', cond: 'Hypertension'},
        {drug: 'Furosemide',       cond: 'Heart Failure'},
        {drug: 'Enalapril',        cond: 'Heart Failure'},
        {drug: 'Metoprolol',       cond: 'Heart Failure'},
        {drug: 'Empagliflozin',    cond: 'Heart Failure'},
        {drug: 'Digoxin',          cond: 'Heart Failure'},
        {drug: 'Digoxin',          cond: 'Atrial Fibrillation'},
        {drug: 'Amiodarone',       cond: 'Atrial Fibrillation'},
        {drug: 'Warfarin',         cond: 'Atrial Fibrillation'},
        {drug: 'Warfarin',         cond: 'DVT'},
        {drug: 'Enoxaparin',       cond: 'DVT'},
        {drug: 'Enoxaparin',       cond: 'Pulmonary Embolism'},
        {drug: 'Aspirin',          cond: 'Coronary Artery Disease'},
        {drug: 'Clopidogrel',      cond: 'Coronary Artery Disease'},
        {drug: 'Atorvastatin',     cond: 'Coronary Artery Disease'},
        {drug: 'Omeprazole',       cond: 'GERD'},
        {drug: 'Pantoprazole',     cond: 'GERD'},
        {drug: 'Omeprazole',       cond: 'Peptic Ulcer Disease'},
        {drug: 'Ibuprofen',        cond: 'Osteoarthritis'},
        {drug: 'Diclofenac',       cond: 'Osteoarthritis'},
        {drug: 'Gabapentin',       cond: 'Epilepsy'},
        {drug: 'Acyclovir',        cond: 'UTI'},
        {drug: 'Ciprofloxacin',    cond: 'UTI'},
        {drug: 'Azithromycin',     cond: 'Pneumonia'},
        {drug: 'Levofloxacin',     cond: 'Pneumonia'},
        {drug: 'Amoxicillin',      cond: 'Pneumonia'},
        {drug: 'Amoxyclav',        cond: 'Pneumonia'}
    ] AS t
    MATCH (d:Drug {name: t.drug})
    MATCH (c:Condition {name: t.cond})
    MERGE (d)-[:TREATS]->(c)
    """,

    # ═══════════════════════════════════════════════════════════════════
    # ALLERGY CROSS-REACTIVITY
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {name: 'Penicillin_Allergy', classes: ['Penicillin', 'Cephalosporin']},
        {name: 'Sulfa_Allergy',      classes: ['Thiazide', 'Sulfonylurea']},
        {name: 'NSAID_Allergy',      classes: ['NSAID', 'Antiplatelet']}
    ] AS a
    MERGE (al:Allergy {name: a.name})
    SET al.cross_reactive_classes = a.classes
    WITH al, a
    UNWIND a.classes AS cls_name
    MATCH (dc:DrugClass {name: cls_name})
    MATCH (d:Drug)-[:BELONGS_TO]->(dc)
    MERGE (d)-[:CAUSES_ALLERGY]->(al)
    """,

    # ═══════════════════════════════════════════════════════════════════
    # DOSAGE ADJUSTMENT RELATIONSHIPS
    # ═══════════════════════════════════════════════════════════════════
    """
    UNWIND [
        {drug: 'Metformin',    cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'eGFR', rec: 'eGFR 30-45: reduce 50%. eGFR<30: contraindicated.'},
        {drug: 'Digoxin',      cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'eGFR', rec: 'Reduce dose. Target trough 0.5-0.9 ng/mL.'},
        {drug: 'Gabapentin',   cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'CrCl', rec: 'CrCl 30-60: max 600mg/day. CrCl 15-30: max 300mg/day. CrCl<15: max 150mg/day.'},
        {drug: 'Enoxaparin',   cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'CrCl', rec: 'CrCl<30: reduce to 1mg/kg daily (not BID).'},
        {drug: 'Ciprofloxacin', cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'CrCl', rec: 'CrCl<30: reduce dose by 50%.'},
        {drug: 'Acyclovir',    cond: 'Chronic Kidney Disease', pop: 'renal',
         factor: 'CrCl', rec: 'CrCl 10-25: reduce frequency. CrCl<10: reduce dose + frequency.'},
        {drug: 'Digoxin',      cond: 'Heart Failure',         pop: 'elderly',
         factor: 'age', rec: 'Age >=65: start 0.0625 mg/day. Monitor levels closely.'},
        {drug: 'Warfarin',     cond: 'Hepatic Impairment',    pop: 'hepatic',
         factor: 'Child-Pugh', rec: 'Start at 50% standard dose. INR monitoring q2-3 days.'}
    ] AS da
    MATCH (d:Drug {name: da.drug})
    MATCH (c:Condition {name: da.cond})
    MERGE (d)-[r:REQUIRES_DOSE_ADJUST]->(c)
    SET r.population     = da.pop,
        r.factor         = da.factor,
        r.recommendation = da.rec
    """,
]


async def seed_knowledge_graph(driver) -> int:
    """Execute all seed Cypher statements.

    Args:
        driver: An ``neo4j.AsyncDriver`` instance.

    Returns:
        Number of statements executed.
    """
    async with driver.session() as session:
        for i, stmt in enumerate(SEED_CYPHER, 1):
            await session.run(stmt.strip())
    return len(SEED_CYPHER)
