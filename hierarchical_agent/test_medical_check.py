import re

def is_medical_related(query: str) -> bool:
    medical_keywords = [
        "pain", "symptom", "disease", "condition", "disorder", "illness", "sick", "sickness",
        "headache", "migraine", "fever", "cough", "cold", "flu", "ache", "aching",
        "nausea", "vomiting", "dizziness", "dizzying", "fatigue", "weakness", "cramp",
        "rash", "allergic", "allergy", "asthma", "diabetes", "cancer", "heart", "stroke",
        "arthritis", "anxiety", "depression", "blood pressure", "cholesterol",
        "sleep deprivation", "insomnia", "apnea",
        "medicine", "drug", "medication", "pill", "tablet", "aspirin", "ibuprofen",
        "paracetamol", "lisinopril", "metformin", "antibiotic", "vaccine", "injection",
        "treatment", "therapy", "cure", "remedy", "supplement", "vitamin", "herbs",
        "treat", "diagnose", "diagnosis", "symptom", "side effect", "allergy",
        "interact", "contraindication", "dosage", "dose", "prescription",
        "consult physician", "medical advice", "health care", "healthcare",
        "head", "heart", "lung", "liver", "kidney", "brain", "intestine", "stomach",
        "back", "arm", "leg", "chest", "breast", "tooth", "eye", "skin",
        "emergency", "urgent", "critical", "severe", "serious", "hospital", "icu",
        "poison", "overdose", "toxic", "toxin", "danger", "dangerous",
        "venom", "bite", "sting", "snake", "insect", "spider", "burn", "wound",
    ]
    
    query_lower = query.strip().lower()
    for keyword in medical_keywords:
        # Match root word with optional medical-ish suffixes
        pattern = r"\b" + re.escape(keyword) + r"(s|es|ous|ousness|ic|ical|y|ity|ed|ing|e|us)?\b"
        if re.search(pattern, query_lower):
            print(f"Matched keyword: {keyword}")
            return True
    return False

test_queries = [
    "is snake is venomus or poisnose",
    "is dog venomus",
    "how to treat snake bite",
    "i was bitten by a spider",
    "is it poisonus"
]

for q in test_queries:
    res = is_medical_related(q)
    print(f"Query: '{q}' -> Medical: {res}")
