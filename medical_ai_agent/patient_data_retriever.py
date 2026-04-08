"""
Patient Data Retrieval Service

Handles fetching comprehensive patient data from PostgreSQL database.
Includes demographics, medical history, current medications, and lab results.
"""

import logging
from typing import Optional, List, Dict
from datetime import datetime
from langchain_google_cloud_sql_pg import PostgresEngine

from medical_ai_agent.config import (
    PROJECT_ID, REGION, INSTANCE, DB_NAME, DB_USER, DB_PASSWORD
)
from medical_ai_agent.models import PatientContext, Medicine, LabResult

logger = logging.getLogger(__name__)


class PatientDataRetriever:
    """Retrieves patient data from PostgreSQL database."""
    
    _instance = None
    _initialized = False
    
    def __init__(self):
        self.engine = None
    
    @classmethod
    async def get_instance(cls):
        """Singleton pattern to reuse database connection."""
        if cls._instance is None:
            cls._instance = cls()
            await cls._instance.initialize()
        return cls._instance
    
    async def initialize(self):
        """Initialize database connection."""
        if self._initialized:
            return
        
        logger.info("Initializing Patient Data Retriever...")
        
        try:
            # Initialize PostgreSQL Engine (same as RAG system)
            self.engine = await PostgresEngine.afrom_instance(
                project_id=PROJECT_ID,
                region=REGION,
                instance=INSTANCE,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD
            )
            
            self._initialized = True
            logger.info("Patient Data Retriever initialized successfully.")
            
        except Exception as e:
            logger.error(f"Failed to initialize Patient Data Retriever: {e}")
            raise
    
    async def get_patient_context(self, patient_id: str) -> Optional[PatientContext]:
        """
        Retrieve comprehensive patient context from database.
        
        Args:
            patient_id: Patient identifier
        
        Returns:
            PatientContext object with all patient data, or None if not found
        """
        if not self._initialized:
            await self.initialize()
        
        logger.info(f"Retrieving patient data for: {patient_id}")
        
        try:
            # Execute queries to fetch patient data
            patient_data = await self._fetch_patient_demographics(patient_id)
            if not patient_data:
                logger.warning(f"Patient {patient_id} not found in database")
                return None
            
            # Fetch related data
            medications = await self._fetch_current_medications(patient_id)
            lab_results = await self._fetch_lab_results(patient_id)
            medical_history = await self._fetch_medical_history(patient_id)
            
            # Construct PatientContext
            patient_context = PatientContext(
                patient_id=patient_id,
                patient_name=patient_data.get("patient_name"),
                age=patient_data.get("age"),
                gender=patient_data.get("gender"),
                weight_kg=patient_data.get("weight_kg"),
                height_cm=patient_data.get("height_cm"),
                chronic_conditions=medical_history.get("chronic_conditions", []),
                allergies=medical_history.get("allergies", []),
                past_surgeries=medical_history.get("past_surgeries", []),
                family_history=medical_history.get("family_history", []),
                current_medications=medications,
                latest_lab_results=lab_results,
                phone_number=patient_data.get("phone_number"),
                preferred_language=patient_data.get("preferred_language", "en"),
                notification_preferences=patient_data.get("notification_preferences", {})
            )
            
            logger.info(
                f"✓ Retrieved patient data: {len(medications)} medications, "
                f"{len(lab_results)} lab results, BMI: {patient_context.BMI:.1f}"
            )
            
            return patient_context
            
        except Exception as e:
            logger.error(f"Error retrieving patient data: {e}")
            return None
    
    async def _fetch_patient_demographics(self, patient_id: str) -> Optional[Dict]:
        """Fetch patient demographics from database."""
        query = """
            SELECT 
                patient_id,
                patient_name,
                age,
                gender,
                weight_kg,
                height_cm,
                phone_number,
                preferred_language,
                notification_preferences
            FROM patients
            WHERE patient_id = :patient_id
        """
        
        try:
            async with self.engine.connect() as conn:
                result = await conn.execute(query, {"patient_id": patient_id})
                row = await result.fetchone()
                
                if row:
                    return {
                        "patient_id": row[0],
                        "patient_name": row[1],
                        "age": row[2],
                        "gender": row[3],
                        "weight_kg": row[4],
                        "height_cm": row[5],
                        "phone_number": row[6],
                        "preferred_language": row[7],
                        "notification_preferences": row[8] or {}
                    }
                return None
                
        except Exception as e:
            logger.error(f"Error fetching demographics: {e}")
            raise
    
    async def _fetch_current_medications(self, patient_id: str) -> List[Medicine]:
        """Fetch active medications for patient."""
        query = """
            SELECT 
                medicine_name,
                strength,
                frequency,
                instructions,
                duration_days,
                started_date,
                status
            FROM patient_medications
            WHERE patient_id = :patient_id 
                AND status = 'active'
            ORDER BY started_date DESC
        """
        
        medications = []
        
        try:
            async with self.engine.connect() as conn:
                result = await conn.execute(query, {"patient_id": patient_id})
                rows = await result.fetchall()
                
                for row in rows:
                    medications.append(Medicine(
                        name=row[0],
                        strength=row[1],
                        frequency=row[2],
                        instructions=row[3],
                        duration_days=row[4],
                        started_date=row[5]
                    ))
                
        except Exception as e:
            logger.error(f"Error fetching medications: {e}")
            # Return empty list - not critical
        
        return medications
    
    async def _fetch_lab_results(self, patient_id: str, limit: int = 10) -> List[LabResult]:
        """Fetch recent lab results for patient."""
        query = """
            SELECT 
                test_name,
                value,
                unit,
                reference_range,
                test_date,
                is_abnormal
            FROM lab_results
            WHERE patient_id = :patient_id
            ORDER BY test_date DESC
            LIMIT :limit
        """
        
        lab_results = []
        
        try:
            async with self.engine.connect() as conn:
                result = await conn.execute(
                    query, 
                    {"patient_id": patient_id, "limit": limit}
                )
                rows = await result.fetchall()
                
                for row in rows:
                    lab_results.append(LabResult(
                        test_name=row[0],
                        value=str(row[1]),
                        unit=row[2],
                        reference_range=row[3],
                        date=row[4].strftime("%Y-%m-%d") if isinstance(row[4], datetime) else row[4],
                        is_abnormal=row[5]
                    ))
                
        except Exception as e:
            logger.error(f"Error fetching lab results: {e}")
            # Return empty list - not critical
        
        return lab_results
    
    async def _fetch_medical_history(self, patient_id: str) -> Dict:
        """Fetch medical history including conditions, allergies, surgeries."""
        query = """
            SELECT 
                chronic_conditions,
                allergies,
                past_surgeries,
                family_history
            FROM patient_medical_history
            WHERE patient_id = :patient_id
        """
        
        history = {
            "chronic_conditions": [],
            "allergies": [],
            "past_surgeries": [],
            "family_history": []
        }
        
        try:
            async with self.engine.connect() as conn:
                result = await conn.execute(query, {"patient_id": patient_id})
                row = await result.fetchone()
                
                if row:
                    # Assuming these are stored as arrays or JSON
                    history["chronic_conditions"] = row[0] or []
                    history["allergies"] = row[1] or []
                    history["past_surgeries"] = row[2] or []
                    history["family_history"] = row[3] or []
                
        except Exception as e:
            logger.error(f"Error fetching medical history: {e}")
            # Return empty history - not critical
        
        return history
    
    async def close(self):
        """Close database connection."""
        if self.engine:
            logger.info("Closing Patient Data Retriever connections...")
            self._initialized = False


# Convenience function
async def get_patient_data(patient_id: str) -> Optional[PatientContext]:
    """
    Convenience function to retrieve patient data.
    
    Args:
        patient_id: Patient identifier
    
    Returns:
        PatientContext or None if not found
    """
    retriever = await PatientDataRetriever.get_instance()
    return await retriever.get_patient_context(patient_id)


# Mock data fallback for development/testing
def get_mock_patient_context(patient_id: str) -> PatientContext:
    """
    Fallback function providing mock patient data for testing.
    Used when database is unavailable.
    """
    return PatientContext(
        patient_id=patient_id,
        patient_name="Test Patient",
        age=55,
        gender="Male",
        weight_kg=75.0,
        height_cm=170.0,
        chronic_conditions=["Type 2 Diabetes Mellitus (T2DM)", "Hypertension (HTN)"],
        allergies=["Penicillin"],
        past_surgeries=["Appendectomy (2010)"],
        family_history=["Father: CAD", "Mother: T2DM"],
        current_medications=[
            Medicine(
                name="Metformin",
                strength="500mg",
                frequency="1-0-1",
                instructions="Take with meals",
                duration_days=30,
                started_date="2024-01-01"
            ),
            Medicine(
                name="Amlodipine",
                strength="5mg",
                frequency="1-0-0",
                instructions="Take in morning",
                duration_days=30,
                started_date="2024-01-01"
            )
        ],
        latest_lab_results=[
            LabResult(
                test_name="Serum Creatinine",
                value="1.2",
                unit="mg/dL",
                reference_range="0.7-1.3",
                date="2024-01-15",
                is_abnormal=False
            ),
            LabResult(
                test_name="HbA1c",
                value="7.8",
                unit="%",
                reference_range="<5.7",
                date="2024-01-15",
                is_abnormal=True
            )
        ],
        phone_number="+919876543210",
        preferred_language="en"
    )
