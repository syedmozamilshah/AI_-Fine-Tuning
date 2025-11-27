import os
import math
from dotenv import load_dotenv
from mcp.server import FastMCP
from typing import List, Optional
from pydantic import BaseModel

from tools.ophthalmology_tools import (
    Question, UserAnswer, DoctorIdentification, QdrantResult, DoctorSummary,
    generate_followup_question, identify_doctor, query_qdrant, generate_doctor_summary
)

load_dotenv()

mcp = FastMCP("OphthalmologyAssistant")

# Define MCP tools
@mcp.tool()
def generate_question(condition: str, previous_answers: Optional[List[dict]] = None) -> dict:
    user_answers = None
    if previous_answers:
        user_answers = [UserAnswer(**answer) for answer in previous_answers]
    
    question = generate_followup_question(condition, user_answers)
    return question.dict()

@mcp.tool()
def identify_eye_doctor(condition: str, answers: List[dict]) -> dict:
    user_answers = [UserAnswer(**answer) for answer in answers]
    
    doctor_id = identify_doctor(condition, user_answers)
    
    return doctor_id.dict()

@mcp.tool()
def search_medical_knowledge(condition: str, answers: List[dict]) -> List[dict]:
    
    user_answers = [UserAnswer(**answer) for answer in answers]
    
    results = query_qdrant(condition, user_answers)
    
    return [result.dict() for result in results]

@mcp.tool()
def create_doctor_summary(condition: str, answers: List[dict], doctor_type: str, qdrant_results: List[dict]) -> dict:
    
    user_answers = [UserAnswer(**answer) for answer in answers]
    
    qdrant_docs = [QdrantResult(**result) for result in qdrant_results]
    
    summary = generate_doctor_summary(condition, user_answers, doctor_type, qdrant_docs)
    
    return summary.dict()

if __name__ == "__main__":
    mcp.run()