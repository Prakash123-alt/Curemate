"""
Sister Nani — Vitals Alert + Lab Value Interpreter Node
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Parses numeric vitals (BP, SpO2, pulse, temperature, glucose) and lab results
(creatinine, HbA1c, potassium, sodium, WBC, haemoglobin) from free-text user
messages.  Flags values that exceed AIIMS / WHO danger thresholds and routes
appropriately:

  • Critical vitals / labs  → sets needs_human_review = True + adds red flags
                              → human_in_the_loop node
  • Concerning but stable   → adds warnings to clinical_assessment risks
                              → normal clinical pipeline

Patterns handled (case-insensitive):
  BP / blood pressure:  "BP 180/110", "bp is 140/90", "my pressure 135/85"
  SpO2 / oxygen:        "spo2 92", "oxygen 89%"
  Pulse / heart rate:   "pulse 120", "heart rate 115 bpm"
  Temperature:          "fever 103 F", "temp 38.9 C", "temperature 104"
  Glucose:              "sugar 340 mg", "blood sugar is 420"
  Creatinine:           "creatinine 3.2", "creat 4.1 mg/dl"
  HbA1c:                "hba1c 9.8", "a1c 10.2"
  Potassium:            "potassium 6.1 meq"
  Sodium:               "sodium 120"
  WBC:                  "wbc 14", "white cells 15.2"
  Haemoglobin:          "hb 7.2", "hemoglobin 6.8 g/dl"
"""
from __future__ import annotations

import re
import logging
from typing import Any, Dict, List, Optional, Tuple

from medical_ai_agent.state import AgentState
from medical_ai_agent.models import ClinicalAssessment
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# REGEX PATTERNS  (all case-insensitive)
# ──────────────────────────────────────────────────────────────────────────────
_BP_RE      = re.compile(r"(?:bp|blood\s*pressure|pressure)\s*(?:is|was|=|:)?\s*(\d{2,3})\s*/\s*(\d{2,3})", re.I)
_SPO2_RE    = re.compile(r"(?:spo2|oxygen\s*(?:level)?|o2\s*sat(?:uration)?)\s*(?:is|was|=|:)?\s*(\d{2,3})\s*%?", re.I)
_PULSE_RE   = re.compile(r"(?:pulse|heart\s*rate|hr)\s*(?:is|was|=|:)?\s*(\d{2,3})\s*(?:bpm)?", re.I)
_TEMP_F_RE  = re.compile(r"(?:fever|temp(?:erature)?)\s*(?:is|was|=|:)?\s*(\d{2,3}(?:\.\d)?)\s*(?:f|°f)?", re.I)
_TEMP_C_RE  = re.compile(r"(?:fever|temp(?:erature)?)\s*(?:is|was|=|:)?\s*(\d{2}(?:\.\d)?)\s*(?:c|°c)", re.I)
_GLUCOSE_RE = re.compile(r"(?:sugar|blood\s*sugar|glucose|random\s*blood\s*sugar|fbs|ppbs)\s*(?:is|was|=|:)?\s*(\d{2,4})\s*(?:mg)?", re.I)
_CREAT_RE   = re.compile(r"(?:creatinine|creat)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:mg/dl|mg)?", re.I)
_HBA1C_RE   = re.compile(r"(?:hba1c|a1c|glycated\s*haemoglobin|glycated\s*hemoglobin)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)\s*%?", re.I)
_K_RE       = re.compile(r"(?:potassium|k\+?)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:meq|mmol)?", re.I)
_NA_RE      = re.compile(r"(?:sodium|na\+?)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:meq|mmol)?", re.I)
_WBC_RE     = re.compile(r"(?:wbc|white\s*(?:blood\s*)?cells?|leukocytes)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)", re.I)
_HB_RE      = re.compile(r"(?:hb|hemoglobin|haemoglobin)\s*(?:is|was|=|:)?\s*(\d+(?:\.\d+)?)\s*(?:g/dl|gm)?", re.I)


def parse_vitals_and_labs(text: str) -> Tuple[Dict[str, Any], Dict[str, float], List[str]]:
    """
    Parse vitals and lab values from free-text.
    Returns:
        vitals_dict  : {'bp_systolic': 180, 'bp_diastolic': 110, ...}
        labs_dict    : {'creatinine': 3.2, 'hba1c': 9.5, ...}
        critical_flags: ['CRITICAL: BP 180/110 mmHg - Hypertensive Emergency', ...]
    """
    vitals: Dict[str, Any] = {}
    labs:   Dict[str, float] = {}
    flags:  List[str] = []

    # ── Vitals ──────────────────────────────────────────────────────────────

    m = _BP_RE.search(text)
    if m:
        sys_val, dia_val = int(m.group(1)), int(m.group(2))
        vitals["bp_systolic"]  = sys_val
        vitals["bp_diastolic"] = dia_val
        if sys_val >= config.VITALS_HIGH_BP_SYSTOLIC:
            level = "Hypertensive Emergency" if sys_val >= 180 else "Hypertensive Urgency"
            flags.append(f"CRITICAL: BP {sys_val}/{dia_val} mmHg — {level}. Needs immediate medical review.")

    m = _SPO2_RE.search(text)
    if m:
        val = int(m.group(1))
        vitals["spo2"] = val
        if val <= config.VITALS_LOW_SPO2:
            flags.append(f"CRITICAL: SpO2 {val}% — Life-threatening hypoxemia. Escalate immediately.")
        elif val <= 95:
            flags.append(f"WARNING: SpO2 {val}% — Below normal (95–100%). Monitor closely.")

    m = _PULSE_RE.search(text)
    if m:
        val = int(m.group(1))
        vitals["pulse"] = val
        if val >= config.VITALS_HIGH_PULSE:
            flags.append(f"WARNING: Pulse {val} bpm — Tachycardia. Needs clinical assessment.")
        elif val < 50:
            flags.append(f"WARNING: Pulse {val} bpm — Bradycardia. Needs clinical assessment.")

    m = _TEMP_C_RE.search(text)
    if m:
        val_c = float(m.group(1))
        val_f = val_c * 9/5 + 32
        vitals["temp_celsius"] = val_c
        if val_c >= 38.9:
            flags.append(f"WARNING: Temperature {val_c}°C ({val_f:.1f}°F) — High-grade fever.")

    m_f = _TEMP_F_RE.search(text)
    if m_f and "temp_celsius" not in vitals:
        raw = float(m_f.group(1))
        # Heuristic: values ≥ 90 are Fahrenheit, others Celsius
        if raw >= 90:
            vitals["temp_fahrenheit"] = raw
            if raw >= config.VITALS_HIGH_TEMP_F:
                flags.append(f"WARNING: Temperature {raw}°F — Significant fever.")
        else:
            val_f = raw * 9/5 + 32
            vitals["temp_celsius"] = raw
            if raw >= 38.9:
                flags.append(f"WARNING: Temperature {raw}°C ({val_f:.1f}°F) — High-grade fever.")

    m = _GLUCOSE_RE.search(text)
    if m:
        val = int(m.group(1))
        vitals["glucose_mg_dl"] = val
        if val >= config.VITALS_HIGH_GLUCOSE:
            flags.append(f"CRITICAL: Blood Glucose {val} mg/dL — Possible Hyperglycaemic Crisis.")
        elif val >= 200:
            flags.append(f"WARNING: Blood Glucose {val} mg/dL — Above normal. Monitor and consult doctor.")
        elif val < 70:
            flags.append(f"CRITICAL: Blood Glucose {val} mg/dL — Hypoglycaemia. Eat sugar immediately.")

    # ── Labs ────────────────────────────────────────────────────────────────

    m = _CREAT_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["creatinine"] = val
        if val >= config.LAB_CREATININE_DANGER:
            flags.append(f"CRITICAL: Creatinine {val} mg/dL — CKD danger zone. Immediate nephrology review.")
        elif val >= 1.3:
            flags.append(f"WARNING: Creatinine {val} mg/dL — Mildly elevated. Monitor kidney function.")

    m = _HBA1C_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["hba1c"] = val
        if val >= config.LAB_HBA1C_POOR:
            flags.append(f"WARNING: HbA1c {val}% — Poor glycaemic control. Diabetes management review needed.")

    m = _K_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["potassium"] = val
        if val >= config.LAB_POTASSIUM_HIGH:
            flags.append(f"CRITICAL: Potassium {val} mEq/L — Hyperkalaemia. Risk of fatal arrhythmia.")
        elif val <= config.LAB_POTASSIUM_LOW:
            flags.append(f"CRITICAL: Potassium {val} mEq/L — Hypokalaemia. Risk of cardiac arrest.")

    m = _NA_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["sodium"] = val
        if val <= config.LAB_SODIUM_LOW:
            flags.append(f"CRITICAL: Sodium {val} mEq/L — Severe hyponatraemia. Risk of seizures/coma.")

    m = _WBC_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["wbc"] = val
        if val >= config.LAB_WBC_HIGH:
            flags.append(f"WARNING: WBC {val}×10³/µL — Elevated. Possible infection or inflammatory process.")

    m = _HB_RE.search(text)
    if m:
        val = float(m.group(1))
        labs["hemoglobin"] = val
        if val <= config.LAB_HEMOGLOBIN_LOW:
            flags.append(f"CRITICAL: Haemoglobin {val} g/dL — Severe anaemia. Immediate medical attention.")
        elif val <= 10:
            flags.append(f"WARNING: Haemoglobin {val} g/dL — Moderate anaemia. Doctor review needed.")

    return vitals, labs, flags


def needs_vitals_parse(user_input: str) -> bool:
    """Quick check: does the text contain any numeric vitals/lab patterns?"""
    return bool(
        _BP_RE.search(user_input)
        or _SPO2_RE.search(user_input)
        or _PULSE_RE.search(user_input)
        or _TEMP_F_RE.search(user_input)
        or _TEMP_C_RE.search(user_input)
        or _GLUCOSE_RE.search(user_input)
        or _CREAT_RE.search(user_input)
        or _HBA1C_RE.search(user_input)
        or _K_RE.search(user_input)
        or _NA_RE.search(user_input)
        or _WBC_RE.search(user_input)
        or _HB_RE.search(user_input)
    )


async def vitals_parser_node(state: AgentState) -> dict:
    """
    LangGraph node: Vitals & Lab Value Interpreter.
    Runs when user input contains numeric health measurements.

    Returns updated state keys:
      - vitals_detected
      - reported_labs
      - critical_lab_flags
      - needs_human_review (True if any CRITICAL flag)
      - clinical_assessment (injects flags as risks)
    """
    print("--- VITALS PARSER: Detecting BP / SpO2 / Labs ---")

    user_input = state.get("user_input", "")
    if not user_input:
        # Fall back to latest chat message
        chat_history = state.get("chat_history", [])
        user_msgs = [m["content"] for m in chat_history if m.get("role") == "user"]
        user_input = user_msgs[-1] if user_msgs else ""

    vitals, labs, flags = parse_vitals_and_labs(user_input)

    if not vitals and not labs:
        print("Vitals Parser: no measurement patterns detected. Passing through.")
        return {}

    print(f"Vitals: {vitals}")
    print(f"Labs:   {labs}")

    is_critical = any(f.startswith("CRITICAL") for f in flags)
    if flags:
        for f in flags:
            level = "🚨" if "CRITICAL" in f else "⚠️"
            print(f"  {level} {f}")

    result: dict = {
        "vitals_detected":    vitals if vitals else None,
        "reported_labs":      labs   if labs   else None,
        "critical_lab_flags": flags,
    }

    # Inject critical flags into existing (or new) ClinicalAssessment
    existing_assessment = state.get("clinical_assessment")
    if flags:
        if existing_assessment:
            for flag in flags:
                if flag not in existing_assessment.risks_identified:
                    existing_assessment.risks_identified.append(flag)
            if is_critical and "Vitals/Lab Critical Alert" not in existing_assessment.red_flags:
                existing_assessment.red_flags.append("Vitals/Lab Critical Alert")
                existing_assessment.needs_human_review = True
            result["clinical_assessment"] = existing_assessment
        else:
            result["clinical_assessment"] = ClinicalAssessment(
                risks_identified=flags,
                assessment_summary=f"Critical vitals / lab values detected: {'; '.join(flags)}",
                triage_instructions=(
                    "Please seek IMMEDIATE medical attention. Go to the nearest ER or call 112."
                    if is_critical else
                    "Please consult your doctor today regarding these readings."
                ),
                red_flags=["Vitals/Lab Critical Alert"] if is_critical else [],
                needs_human_review=is_critical,
            )

    if is_critical:
        result["needs_human_review"] = True
        result["triage_level"] = 3

    return result
