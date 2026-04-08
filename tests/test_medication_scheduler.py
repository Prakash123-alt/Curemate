"""
Unit Tests for Medication Schedule Generator

Tests frequency parsing, meal timing, schedule generation, and daily summaries.
"""

import pytest
from datetime import datetime
from medical_ai_agent.medication_scheduler import MedicationScheduleGenerator
from medical_ai_agent.models import Medicine, PatientContext


@pytest.fixture
def scheduler():
    """Create medication schedule generator instance."""
    return MedicationScheduleGenerator()


@pytest.fixture
def sample_patient():
    """Create sample patient context."""
    return PatientContext(
        patient_id="TEST_001",
        age=45,
        gender="Female",
        weight_kg=65.0,
        height_cm=160.0,
        chronic_conditions=["Type 2 Diabetes"],
        allergies=[],
        phone_number="+919876543210",
        preferred_language="en"
    )


def test_parse_frequency_numeric_notation(scheduler):
    """Test parsing of numeric frequency notation (1-0-1)."""
    # Morning and night
    times, specific = scheduler._parse_frequency("1-0-1")
    assert times == 2
    assert "morning" in specific
    assert "night" in specific
    
    # Three times daily
    times, specific = scheduler._parse_frequency("1-1-1")
    assert times == 3
    
    # Night only
    times, specific = scheduler._parse_frequency("0-0-1")
    assert times == 1
    assert "night" in specific


def test_parse_frequency_text_notation(scheduler):
    """Test parsing of text frequency descriptions."""
    # Twice daily
    times, specific = scheduler._parse_frequency("twice daily")
    assert times == 2
    
    # Once daily
    times, specific = scheduler._parse_frequency("once daily")
    assert times == 1
    
    # Three times
    times, specific = scheduler._parse_frequency("three times daily")
    assert times == 3


def test_meal_timing_extraction(scheduler):
    """Test extraction of meal timing from instructions."""
    # Before meals
    timing = scheduler._extract_meal_timing("Take before meals")
    assert timing == "before"
    
    # After meals
    timing = scheduler._extract_meal_timing("Take after food")
    assert timing == "after"
    
    # With meals
    timing = scheduler._extract_meal_timing("Take with meals")
    assert timing == "with"
    
    # Empty stomach
    timing = scheduler._extract_meal_timing("Take on empty stomach")
    assert timing == "before"
    
    # Independent
    timing = scheduler._extract_meal_timing("Take as prescribed")
    assert timing == "independent"


def test_calculate_optimal_times(scheduler):
    """Test calculation of optimal medication times."""
    # Twice daily
    times = scheduler._calculate_optimal_times(
        times_per_day=2,
        meal_timing="independent",
        specific_times=["morning", "night"]
    )
    assert len(times) == 2
    assert all(":" in t for t in times)  # Check HH:MM format
    
    # Before meals, three times daily
    times = scheduler._calculate_optimal_times(
        times_per_day=3,
        meal_timing="before",
        specific_times=["morning", "afternoon", "night"]
    )
    assert len(times) == 3


def test_adjust_for_meal_timing(scheduler):
    """Test time adjustment for meal requirements."""
    # Before meals - should be 30 min earlier
    adjusted = scheduler._adjust_for_meal_timing("09:00", "before", "morning")
    assert adjusted == "08:30"
    
    # After meals - should be 30 min later
    adjusted = scheduler._adjust_for_meal_timing("09:00", "after", "morning")
    assert adjusted == "09:30"
    
    # With meals - no change
    adjusted = scheduler._adjust_for_meal_timing("09:00", "with", "morning")
    assert adjusted == "09:00"


def test_generate_medicine_schedule(scheduler, sample_patient):
    """Test complete schedule generation for a single medicine."""
    medicine = Medicine(
        name="Metformin",
        strength="500mg",
        frequency="1-0-1",
        instructions="Take with meals",
        duration_days=30
    )
    
    start_date = "2024-02-01"
    schedule = scheduler._create_medicine_schedule(
        medicine=medicine,
        patient_context=sample_patient,
        start_date=start_date,
        other_medicines=[],
        interactions=[]
    )
    
    assert schedule.medicine.name == "Metformin"
    assert len(schedule.scheduled_times) == 2  # Morning and night
    assert schedule.duration_days == 30
    assert len(schedule.entries) == 60  # 2 times × 30 days


def test_generate_full_schedule(scheduler, sample_patient):
    """Test generation of complete schedule for multiple medicines."""
    medicines = [
        Medicine(
            name="Metformin",
            strength="500mg",
            frequency="1-0-1",
            instructions="Take with meals"
        ),
        Medicine(
            name="Aspirin",
            strength="75mg",
            frequency="1-0-0",
            instructions="Take in morning"
        ),
        Medicine(
            name="Atorvastatin",
            strength="10mg",
            frequency="0-0-1",
            instructions="Take at bedtime"
        )
    ]
    
    start_date = "2024-02-01"
    schedules = scheduler.generate_schedule(
        medicines=medicines,
        patient_context=sample_patient,
        start_date=start_date
    )
    
    assert len(schedules) == 3
    assert all(s.start_date == start_date for s in schedules)
    
    # Check different timing patterns
    metformin_schedule = next(s for s in schedules if s.medicine.name == "Metformin")
    assert len(metformin_schedule.scheduled_times) == 2
    
    aspirin_schedule = next(s for s in schedules if s.medicine.name == "Aspirin")
    assert len(aspirin_schedule.scheduled_times) == 1
    
    statin_schedule = next(s for s in schedules if s.medicine.name == "Atorvastatin")
    assert len(statin_schedule.scheduled_times) == 1


def test_estimate_duration(scheduler):
    """Test duration estimation for different drug types."""
    # Antibiotic
    antibiotic = Medicine(name="Azithromycin", strength="500mg", frequency="1-0-0")
    duration = scheduler._estimate_duration(antibiotic)
    assert duration == 5
    
    # Pain reliever
    pain_med = Medicine(name="Ibuprofen", strength="400mg", frequency="1-1-1")
    duration = scheduler._estimate_duration(pain_med)
    assert duration == 3
    
    # Chronic medication
    chronic = Medicine(name="Metformin", strength="500mg", frequency="1-0-1")
    duration = scheduler._estimate_duration(chronic)
    assert duration == 30


def test_daily_summary_generation(scheduler, sample_patient):
    """Test generation of daily medication summary."""
    medicines = [
        Medicine(
            name="Metformin",
            strength="500mg",
            frequency="1-0-1",
            instructions="Take with meals"
        ),
        Medicine(
            name="Aspirin",
            strength="75mg",
            frequency="1-0-0",
            instructions="Take in morning"
        )
    ]
    
    start_date = "2024-02-01"
    schedules = scheduler.generate_schedule(
        medicines=medicines,
        patient_context=sample_patient,
        start_date=start_date
    )
    
    summary = scheduler.generate_daily_summary(schedules, date=start_date)
    
    assert "Metformin" in summary
    assert "Aspirin" in summary
    assert "500mg" in summary
    assert ":" in summary  # Should contain time references


def test_custom_meal_times(sample_patient):
    """Test scheduler with custom meal times."""
    custom_meals = {
        "breakfast": "07:00",
        "lunch": "12:00",
        "dinner": "19:00"
    }
    
    scheduler = MedicationScheduleGenerator(meal_times=custom_meals)
    
    medicine = Medicine(
        name="Metformin",
        strength="500mg",
        frequency="1-1-1",
        instructions="Take with meals"
    )
    
    schedule = scheduler._create_medicine_schedule(
        medicine=medicine,
        patient_context=sample_patient,
        start_date="2024-02-01",
        other_medicines=[],
        interactions=[]
    )
    
    # Check that times align with custom meal times
    assert len(schedule.scheduled_times) == 3


def test_prn_medication_handling(scheduler, sample_patient):
    """Test handling of PRN (as needed) medications."""
    prn_medicine = Medicine(
        name="Cetrizine",
        strength="10mg",
        frequency="as needed",
        instructions="Take for allergy symptoms"
    )
    
    schedule = scheduler._create_medicine_schedule(
        medicine=prn_medicine,
        patient_context=sample_patient,
        start_date="2024-02-01",
        other_medicines=[],
        interactions=[]
    )
    
    # PRN should have no scheduled times
    assert len(schedule.scheduled_times) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
