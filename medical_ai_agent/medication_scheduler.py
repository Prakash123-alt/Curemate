"""
Medication Schedule Generator

Creates detailed medication schedules with specific times, accounting for:
- Meal timing (before/after meals)
- Drug interactions (spacing out conflicting meds)
- Patient's daily routine
- Optimal absorption times
"""

import logging
from typing import List, Dict, Tuple
from datetime import datetime, timedelta, time
from medical_ai_agent.models import Medicine, ScheduleEntry, MedicationSchedule, PatientContext

logger = logging.getLogger(__name__)


class MedicationScheduleGenerator:
    """Generates detailed medication schedules with optimal timing."""
    
    # Default meal times
    DEFAULT_MEAL_TIMES = {
        "breakfast": "08:00",
        "lunch": "13:00",
        "dinner": "20:00"
    }
    
    # Spacing requirements (minutes)
    MIN_SPACING_SAME_DRUG = 6 * 60  # 6 hours minimum between same drug doses
    MIN_SPACING_INTERACTIONS = 2 * 60  # 2 hours between interacting drugs
    
    def __init__(self, meal_times: Dict[str, str] = None):
        """
        Initialize schedule generator.
        
        Args:
            meal_times: Custom meal times dict {"breakfast": "HH:MM", ...}
        """
        self.meal_times = meal_times or self.DEFAULT_MEAL_TIMES
    
    def generate_schedule(
        self,
        medicines: List[Medicine],
        patient_context: PatientContext,
        start_date: str,
        interactions: List = None
    ) -> List[MedicationSchedule]:
        """
        Generate complete medication schedule for all medicines.
        
        Args:
            medicines: List of prescribed medicines
            patient_context: Patient context for personalization
            start_date: Start date in YYYY-MM-DD format
            interactions: Known drug interactions for spacing
        
        Returns:
            List of MedicationSchedule objects
        """
        schedules = []
        
        for medicine in medicines:
            schedule = self._create_medicine_schedule(
                medicine=medicine,
                patient_context=patient_context,
                start_date=start_date,
                other_medicines=medicines,
                interactions=interactions or []
            )
            schedules.append(schedule)
        
        return schedules
    
    def _create_medicine_schedule(
        self,
        medicine: Medicine,
        patient_context: PatientContext,
        start_date: str,
        other_medicines: List[Medicine],
        interactions: List
    ) -> MedicationSchedule:
        """Create schedule for a single medicine."""
        
        # Parse frequency to get doses per day
        times_per_day, specific_times = self._parse_frequency(medicine.frequency or "1-0-1")
        
        # Get meal timing requirement
        meal_timing = self._extract_meal_timing(medicine.instructions or "")
        
        # Calculate optimal times
        scheduled_times = self._calculate_optimal_times(
            times_per_day=times_per_day,
            meal_timing=meal_timing,
            specific_times=specific_times
        )
        
        # Adjust for interactions
        scheduled_times = self._adjust_for_interactions(
            medicine=medicine,
            scheduled_times=scheduled_times,
            other_medicines=other_medicines,
            interactions=interactions
        )
        
        # Determine duration
        duration = medicine.duration_days or self._estimate_duration(medicine)
        
        # Create schedule entries
        entries = self._create_schedule_entries(
            medicine=medicine,
            scheduled_times=scheduled_times,
            start_date=start_date,
            duration_days=duration
        )
        
        return MedicationSchedule(
            medicine=medicine,
            scheduled_times=scheduled_times,
            duration_days=duration,
            start_date=start_date,
            patient_id=patient_context.patient_id,
            phone_number=patient_context.phone_number or "",
            language=patient_context.preferred_language,
            entries=entries,
            triage_instructions="",
            red_flags=[],
            needs_human_review=False
        )
    
    def _parse_frequency(self, frequency: str) -> Tuple[int, List[str]]:
        """
        Parse frequency notation to doses per day and specific times.
        
        Args:
            frequency: Frequency string (e.g., "1-0-1", "twice daily")
        
        Returns:
            Tuple of (doses_per_day, specific_times_if_any)
        """
        freq = frequency.lower().strip()
        
        # Parse numeric notation (e.g., "1-0-1")
        if "-" in freq:
            parts = freq.split("-")
            if len(parts) == 3:
                morning, afternoon, night = parts
                doses = sum(1 for x in [morning, afternoon, night] if x != "0")
                specific_times = []
                if morning != "0":
                    specific_times.append("morning")
                if afternoon != "0":
                    specific_times.append("afternoon")
                if night != "0":
                    specific_times.append("night")
                return doses, specific_times
        
        # Parse text descriptions
        if "four times" in freq or "qid" in freq:
            return 4, ["morning", "afternoon", "evening", "night"]
        elif "three times" in freq or "thrice" in freq or "tid" in freq:
            return 3, ["morning", "afternoon", "night"]
        elif "twice" in freq or "two times" in freq or "bid" in freq:
            return 2, ["morning", "night"]
        elif "once" in freq or "daily" in freq or "qd" in freq:
            return 1, ["morning"]
        elif "night" in freq or "bedtime" in freq or "hs" in freq:
            return 1, ["night"]
        elif "morning" in freq:
            return 1, ["morning"]
        elif "as needed" in freq or "prn" in freq:
            return 0, []  # PRN, no fixed schedule
        
        # Default: once daily
        return 1, ["morning"]
    
    def _extract_meal_timing(self, instructions: str) -> str:
        """
        Extract meal timing from instructions.
        
        Returns: "before", "after", "with", or "independent"
        """
        instr = instructions.lower()
        
        if "before" in instr and ("meal" in instr or "food" in instr):
            return "before"
        elif "after" in instr and ("meal" in instr or "food" in instr):
            return "after"
        elif "with" in instr and ("meal" in instr or "food" in instr):
            return "with"
        elif "empty stomach" in instr:
            return "before"
        elif "food" in instr or "meal" in instr:
            return "with"
        
        return "independent"
    
    def _calculate_optimal_times(
        self,
        times_per_day: int,
        meal_timing: str,
        specific_times: List[str]
    ) -> List[str]:
        """Calculate optimal medication times."""
        
        if times_per_day == 0:  # PRN
            return []
        
        scheduled_times = []
        
        if specific_times:
            # Use specific time slots
            time_map = {
                "morning": self.meal_times["breakfast"],
                "afternoon": self.meal_times["lunch"],
                "evening": "18:00",
                "night": self.meal_times["dinner"]
            }
            
            for slot in specific_times:
                base_time = time_map.get(slot, "09:00")
                adjusted_time = self._adjust_for_meal_timing(base_time, meal_timing, slot)
                scheduled_times.append(adjusted_time)
        
        else:
            # Evenly space throughout the day
            hour_spacing = 24 // times_per_day
            start_hour = 8  # Start at 8 AM
            
            for i in range(times_per_day):
                hour = (start_hour + i * hour_spacing) % 24
                scheduled_times.append(f"{hour:02d}:00")
        
        return sorted(scheduled_times)
    
    def _adjust_for_meal_timing(
        self,
        base_time: str,
        meal_timing: str,
        time_slot: str
    ) -> str:
        """Adjust time based on meal timing requirements."""
        
        hour, minute = map(int, base_time.split(":"))
        
        if meal_timing == "before":
            # 30 minutes before meal
            hour = (hour - 1 if minute < 30 else hour)
            minute = (minute - 30) % 60
        elif meal_timing == "after":
            # 30 minutes after meal
            minute = (minute + 30) % 60
            hour = (hour + 1) if minute < 30 else hour
        # "with" or "independent" - keep base time
        
        return f"{hour:02d}:{minute:02d}"
    
    def _adjust_for_interactions(
        self,
        medicine: Medicine,
        scheduled_times: List[str],
        other_medicines: List[Medicine],
        interactions: List
    ) -> List[str]:
        """
        Adjust timing to avoid drug interactions.
        
        Some drugs need to be spaced apart (e.g., calcium and antibiotics).
        """
        # Find interacting medicines
        interacting_drugs = []
        for interaction in interactions:
            if interaction.drug1.lower() == medicine.name.lower():
                interacting_drugs.append(interaction.drug2)
            elif interaction.drug2 and interaction.drug2.lower() == medicine.name.lower():
                interacting_drugs.append(interaction.drug1)
        
        if not interacting_drugs:
            return scheduled_times
        
        # Get schedules of interacting drugs
        # For now, just add a note - full implementation would reschedule
        logger.info(f"Drug {medicine.name} interacts with {interacting_drugs}. Consider spacing doses.")
        
        return scheduled_times
    
    def _estimate_duration(self, medicine: Medicine) -> int:
        """Estimate treatment duration if not specified."""
        
        name = medicine.name.lower()
        
        # Antibiotics: typically 5-7 days
        antibiotics = ["azithromycin", "amoxicillin", "ciprofloxacin", "doxycycline"]
        if any(abx in name for abx in antibiotics):
            return 5
        
        # Pain relievers: short term
        if any(drug in name for drug in ["paracetamol", "ibuprofen", "aspirin"]):
            return 3
        
        # Chronic medications: 30 days (will need refill)
        chronic_drugs = ["metformin", "atorvastatin", "amlodipine", "losartan"]
        if any(drug in name for drug in chronic_drugs):
            return 30
        
        # Default: 7 days
        return 7
    
    def _create_schedule_entries(
        self,
        medicine: Medicine,
        scheduled_times: List[str],
        start_date: str,
        duration_days: int
    ) -> List[ScheduleEntry]:
        """Create individual schedule entries for each dose."""
        
        entries = []
        start = datetime.strptime(start_date, "%Y-%m-%d")
        
        for day in range(duration_days):
            current_date = start + timedelta(days=day)
            
            for time_str in scheduled_times:
                entries.append(ScheduleEntry(
                    medicine_name=medicine.name,
                    time=time_str,
                    dosage=medicine.strength or "As prescribed",
                    instructions=medicine.instructions or "",
                    taken=False,
                    taken_at=None
                ))
        
        return entries
    
    def generate_daily_summary(
        self,
        schedules: List[MedicationSchedule],
        date: str = None
    ) -> str:
        """
        Generate a daily summary of medications.
        
        Args:
            schedules: List of medication schedules
            date: Date in YYYY-MM-DD format (default: today)
        
        Returns:
            Formatted summary string
        """
        if date is None:
            date = datetime.now().strftime("%Y-%m-%d")
        
        summary_lines = [f"Medications for {date}:\n"]
        
        # Group by time
        time_groups = {}
        for schedule in schedules:
            for time_str in schedule.scheduled_times:
                if time_str not in time_groups:
                    time_groups[time_str] = []
                time_groups[time_str].append({
                    "name": schedule.medicine.name,
                    "dosage": schedule.medicine.strength,
                    "instructions": schedule.medicine.instructions
                })
        
        # Sort by time
        for time_str in sorted(time_groups.keys()):
            summary_lines.append(f"\n{time_str}:")
            for med in time_groups[time_str]:
                summary_lines.append(
                    f"  • {med['name']} ({med['dosage']}) - {med['instructions']}"
                )
        
        return "\n".join(summary_lines)


# Singleton
_schedule_generator = None

def get_schedule_generator(meal_times: Dict[str, str] = None) -> MedicationScheduleGenerator:
    """Get or create schedule generator singleton."""
    global _schedule_generator
    if _schedule_generator is None:
        _schedule_generator = MedicationScheduleGenerator(meal_times)
    return _schedule_generator
