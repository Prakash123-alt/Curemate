"""
Patient Data Retrieval Tests

Tests for the patient data retrieval system with database integration.
"""

import pytest
from unittest.mock import Mock, AsyncMock, patch
from medical_ai_agent.patient_data_retriever import (
    PatientDataRetriever,
    get_patient_data,
    get_mock_patient_context
)
from medical_ai_agent.models import PatientContext, Medicine, LabResult


@pytest.fixture
def mock_engine():
    """Create mock database engine."""
    engine = AsyncMock()
    connection = AsyncMock()
    result = AsyncMock()
    
    engine.connect.return_value.__aenter__.return_value = connection
    connection.execute.return_value = result
    
    return engine, connection, result


@pytest.mark.asyncio
async def test_patient_data_retriever_initialization():
    """Test PatientDataRetriever initialization."""
    with patch('medical_ai_agent.patient_data_retriever.PostgresEngine') as MockEngine:
        mock_engine = AsyncMock()
        MockEngine.afrom_instance.return_value = mock_engine
        
        retriever = PatientDataRetriever()
        await retriever.initialize()
        
        assert retriever._initialized is True
        assert retriever.engine is not None
        MockEngine.afrom_instance.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_patient_demographics_success(mock_engine):
    """Test successful patient demographics retrieval."""
    engine, connection, result = mock_engine
    
    # Mock database row
    result.fetchone.return_value = (
        "PT-12345",
        "John Doe",
        55,
        "Male",
        75.0,
        170.0,
        "+919876543210",
        "en",
        {}
    )
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    patient_data = await retriever._fetch_patient_demographics("PT-12345")
    
    assert patient_data is not None
    assert patient_data["patient_id"] == "PT-12345"
    assert patient_data["patient_name"] == "John Doe"
    assert patient_data["age"] == 55
    assert patient_data["gender"] == "Male"


@pytest.mark.asyncio
async def test_fetch_patient_demographics_not_found(mock_engine):
    """Test patient not found scenario."""
    engine, connection, result = mock_engine
    result.fetchone.return_value = None
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    patient_data = await retriever._fetch_patient_demographics("INVALID_ID")
    
    assert patient_data is None


@pytest.mark.asyncio
async def test_fetch_current_medications(mock_engine):
    """Test fetching active medications."""
    engine, connection, result = mock_engine
    
    # Mock medication rows
    result.fetchall.return_value = [
        ("Metformin", "500mg", "1-0-1", "Take with meals", 30, "2024-01-01", "active"),
        ("Aspirin", "75mg", "1-0-0", "Take in morning", 90, "2024-01-01", "active")
    ]
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    medications = await retriever._fetch_current_medications("PT-12345")
    
    assert len(medications) == 2
    assert medications[0].name == "Metformin"
    assert medications[0].strength == "500mg"
    assert medications[1].name == "Aspirin"


@pytest.mark.asyncio
async def test_fetch_lab_results(mock_engine):
    """Test fetching lab results."""
    engine, connection, result = mock_engine
    
    # Mock lab result rows
    from datetime import datetime
    result.fetchall.return_value = [
        ("HbA1c", 7.8, "%", "<5.7", datetime(2024, 1, 15), True),
        ("Creatinine", 1.2, "mg/dL", "0.7-1.3", datetime(2024, 1, 15), False)
    ]
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    lab_results = await retriever._fetch_lab_results("PT-12345")
    
    assert len(lab_results) == 2
    assert lab_results[0].test_name == "HbA1c"
    assert lab_results[0].is_abnormal is True
    assert lab_results[1].test_name == "Creatinine"
    assert lab_results[1].is_abnormal is False


@pytest.mark.asyncio
async def test_fetch_medical_history(mock_engine):
    """Test fetching medical history."""
    engine, connection, result = mock_engine
    
    # Mock medical history row
    result.fetchone.return_value = (
        ["Type 2 Diabetes", "Hypertension"],
        ["Penicillin"],
        ["Appendectomy (2010)"],
        ["Father: CAD"]
    )
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    history = await retriever._fetch_medical_history("PT-12345")
    
    assert len(history["chronic_conditions"]) == 2
    assert "Type 2 Diabetes" in history["chronic_conditions"]
    assert "Penicillin" in history["allergies"]
    assert len(history["past_surgeries"]) == 1


@pytest.mark.asyncio
async def test_get_patient_context_complete(mock_engine):
    """Test retrieving complete patient context."""
    engine, connection, result = mock_engine
    
    # Mock all database calls
    from datetime import datetime
    
    # Demographics
    result.fetchone.side_effect = [
        ("PT-12345", "John Doe", 55, "Male", 75.0, 170.0, "+919876543210", "en", {}),
        (["Type 2 Diabetes"], ["Penicillin"], ["Appendectomy (2010)"], ["Father: CAD"])
    ]
    
    # Medications and lab results
    result.fetchall.side_effect = [
        [("Metformin", "500mg", "1-0-1", "Take with meals", 30, "2024-01-01", "active")],
        [("HbA1c", 7.8, "%", "<5.7", datetime(2024, 1, 15), True)]
    ]
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    patient_context = await retriever.get_patient_context("PT-12345")
    
    assert patient_context is not None
    assert patient_context.patient_id == "PT-12345"
    assert patient_context.patient_name == "John Doe"
    assert patient_context.age == 55
    assert len(patient_context.current_medications) == 1
    assert len(patient_context.latest_lab_results) == 1
    assert patient_context.BMI is not None


@pytest.mark.asyncio
async def test_get_patient_data_convenience_function():
    """Test convenience function."""
    with patch('medical_ai_agent.patient_data_retriever.PatientDataRetriever') as MockRetriever:
        mock_instance = AsyncMock()
        mock_context = Mock(spec=PatientContext)
        mock_instance.get_patient_context.return_value = mock_context
        MockRetriever.get_instance.return_value = mock_instance
        
        result = await get_patient_data("PT-12345")
        
        assert result == mock_context
        mock_instance.get_patient_context.assert_called_once_with("PT-12345")


def test_get_mock_patient_context():
    """Test mock patient context generator."""
    mock_patient = get_mock_patient_context("TEST-001")
    
    assert mock_patient.patient_id == "TEST-001"
    assert mock_patient.patient_name == "Test Patient"
    assert mock_patient.age == 55
    assert len(mock_patient.current_medications) > 0
    assert len(mock_patient.latest_lab_results) > 0
    assert mock_patient.BMI is not None
    assert mock_patient.creatinine_clearance is not None


@pytest.mark.asyncio
async def test_database_connection_error():
    """Test graceful handling of database connection errors."""
    with patch('medical_ai_agent.patient_data_retriever.PostgresEngine') as MockEngine:
        MockEngine.afrom_instance.side_effect = Exception("Connection failed")
        
        retriever = PatientDataRetriever()
        
        with pytest.raises(Exception, match="Connection failed"):
            await retriever.initialize()


@pytest.mark.asyncio
async def test_patient_not_found_returns_none():
    """Test that None is returned when patient doesn't exist."""
    with patch('medical_ai_agent.patient_data_retriever.PatientDataRetriever') as MockRetriever:
        mock_instance = AsyncMock()
        mock_instance.get_patient_context.return_value = None
        MockRetriever.get_instance.return_value = mock_instance
        
        result = await get_patient_data("NONEXISTENT")
        
        assert result is None


@pytest.mark.asyncio
async def test_partial_data_handling(mock_engine):
    """Test handling when some patient data is missing."""
    engine, connection, result = mock_engine
    
    # Demographics present
    result.fetchone.side_effect = [
        ("PT-12345", "John Doe", 55, "Male", None, None, "+919876543210", "en", {}),
        ([], [], [], [])  # Empty medical history
    ]
    
    # No medications or lab results
    result.fetchall.side_effect = [[], []]
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    patient_context = await retriever.get_patient_context("PT-12345")
    
    assert patient_context is not None
    assert patient_context.patient_name == "John Doe"
    assert len(patient_context.current_medications) == 0
    assert len(patient_context.latest_lab_results) == 0
    assert patient_context.BMI is None  # No weight/height


@pytest.mark.asyncio
async def test_error_handling_continues_execution(mock_engine):
    """Test that errors in non-critical data don't stop execution."""
    engine, connection, result = mock_engine
    
    # Demographics succeed
    result.fetchone.side_effect = [
        ("PT-12345", "John Doe", 55, "Male", 75.0, 170.0, "+919876543210", "en", {}),
        Exception("Medical history fetch failed")  # Medical history fails
    ]
    
    # Medications and labs succeed
    result.fetchall.side_effect = [
        [("Metformin", "500mg", "1-0-1", "Take with meals", 30, "2024-01-01", "active")],
        []
    ]
    
    retriever = PatientDataRetriever()
    retriever.engine = engine
    retriever._initialized = True
    
    patient_context = await retriever.get_patient_context("PT-12345")
    
    # Should still return patient with available data
    assert patient_context is not None
    assert patient_context.patient_name == "John Doe"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
