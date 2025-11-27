import asyncio
from typing import List, Dict, Any, Optional
import google.generativeai as genai
import os
from rag.qdrant.client import QdrantManager
from app.core.session_manager import Session, Answer

class QuestionGenerationService:
    
    def __init__(self):
        self.qdrant_manager = QdrantManager()
        self.gemini_api_key = os.getenv("GEMINI_API_KEY")
        self.reasoning_model = os.getenv("GEMINI_REASONING_MODEL", "gemini-2.0-flash-exp")
        
        if self.gemini_api_key:
            genai.configure(api_key=self.gemini_api_key)
    
    async def generate_first_question(self, symptoms: str, user_history: Optional[str] = None) -> Dict[str, Any]:
        try:
            rag_results = await self.qdrant_manager.search(symptoms)
            rag_context = self._format_rag_context(rag_results)
            
            doctor_guess = await self._generate_doctor_guess(symptoms, rag_context, user_history)
            
            prompt = self._create_first_question_prompt(symptoms, rag_context, user_history)
            
            question_data = await self._call_gemini_for_question(prompt)
            
            return {
                "question": question_data,
                "doctor_guess": doctor_guess,
                "rag_context": rag_context[:2]  
            }
            
        except Exception as e:
            print(f"Error generating first question: {e}")
            return self._get_fallback_first_question(symptoms)
    
    async def generate_followup_question(self, session: Session) -> Dict[str, Any]:

        try:
            conversation_context = self._build_conversation_context(session)
            
            search_query = f"{session.initial_symptoms} {conversation_context}"
            rag_results = await self.qdrant_manager.search(search_query)
            rag_context = self._format_rag_context(rag_results)
            
            prompt = self._create_followup_question_prompt(session, rag_context)
            
            question_data = await self._call_gemini_for_question(prompt)
            
            return {
                "question": question_data,
                "rag_context": rag_context[:2]
            }
            
        except Exception as e:
            print(f"Error generating follow-up question: {e}")
            return self._get_fallback_followup_question(session)
    
    def _format_rag_context(self, rag_results: List[Dict[str, Any]]) -> str:
        if not rag_results:
            return "No specific medical context found."
        
        context = "Relevant medical information:\n"
        for i, result in enumerate(rag_results[:3], 1): 
            context += f"{i}. {result.get('content', '')} (Relevance: {result.get('relevance_score', 0):.2f})\n"
        
        return context
    
    def _build_conversation_context(self, session: Session) -> str:
        context = ""
        for question, answer in zip(session.questions, session.answers):
            context += f"Q: {question.text} A: {answer.option_text}"
            if answer.custom_text:
                context += f" ({answer.custom_text})"
            context += ". "
        return context
    
    async def _generate_doctor_guess(self, symptoms: str, rag_context: str, user_history: Optional[str] = None) -> str:
        try:
            history_context = f"\n\nPatient's medical history: {user_history}" if user_history else ""
            
            prompt = f"""
            Based on these symptoms: {symptoms}
            
            And this medical context:
            {rag_context}
            {history_context}
            
            What type of doctor should the patient see? Choose from:
            - Ophthalmologist (eye diseases, serious conditions, retinal issues, glaucoma)
            - Optometrist (vision problems, glasses, contacts, routine eye exams)
            - Ocular Surgeon (surgical conditions, cataracts, corneal issues)
            - Optician (glasses fitting, basic vision aids)
            
            Consider:
            - Severity and urgency of symptoms
            - Patient's medical history (if provided)
            - Risk factors from the medical context
            - Previous eye conditions or treatments
            
            Respond with just the doctor type, no explanation.
            """
            
            model = genai.GenerativeModel(self.reasoning_model)
            response = await model.generate_content_async(prompt)
            
            doctor_types = ["Ophthalmologist", "Optometrist", "Ocular Surgeon", "Optician"]
            guess = response.text.strip()
            
            for doc_type in doctor_types:
                if doc_type.lower() in guess.lower():
                    return doc_type
            
            return "Ophthalmologist"  
            
        except Exception as e:
            print(f"Error generating doctor guess: {e}")
            return "Ophthalmologist"
    
    def _create_first_question_prompt(self, symptoms: str, rag_context: str, user_history: Optional[str]) -> str:
        history_context = ""
        if user_history:
            history_context = f"\n\nPatient's medical history: {user_history}"
        
        return f"""
        You are a medical assistant helping to assess eye conditions. Generate ONE focused question to better understand the patient's condition.
        
        Patient's initial symptoms: {symptoms}
        
        Medical context from database:
        {rag_context}
        {history_context}
        
        Generate a single, clear question with 4-5 specific answer options. The question should:
        1. Be easy to understand for a layperson
        2. Help narrow down the diagnosis based on the symptoms and any medical history provided
        3. Be clinically relevant to the medical context and patient background
        4. Consider the patient's medical history when formulating questions (if provided)
        5. Always include "Other" as the last option
        
        When medical history is provided, consider:
        - How current symptoms might relate to past conditions
        - Risk factors that could influence the assessment
        - Previous treatments or surgeries that might be relevant
        - Medications that could cause side effects
        - Family history or genetic predisposition
        
        Format your response as JSON:
        {{
            "question_text": "Your question here",
            "options": ["Option 1", "Option 2", "Option 3", "Option 4", "Other"]
        }}
        
        Make the question specific and tailored to the patient's complete profile.
        """
    
    def _create_followup_question_prompt(self, session: Session, rag_context: str) -> str:
        conversation = self._build_conversation_context(session)
        
        history_context = ""
        if session.user_history:
            history_context = f"\n\nPatient's medical history: {session.user_history}"
        
        return f"""
        You are a medical assistant continuing an eye condition assessment. Generate the NEXT question based on the conversation so far.
        
        Initial symptoms: {session.initial_symptoms}
        
        Conversation so far:
        {conversation}
        
        Medical context from database:
        {rag_context}
        {history_context}
        
        Generate ONE focused follow-up question that:
        1. Builds logically on previous answers
        2. Is easy to understand for a layperson  
        3. Helps further narrow the diagnosis
        4. Uses the medical context and patient background to be specific
        5. Considers the patient's complete medical profile (if provided)
        6. Always includes "Other" as the last option
        
        When medical history is available, consider:
        - How current symptoms might relate to past conditions
        - Progression patterns for chronic conditions
        - Medication-related side effects that might be relevant
        - Complications related to existing health conditions
        - Family history or genetic factors
        
        Format your response as JSON:
        {{
            "question_text": "Your follow-up question here",
            "options": ["Option 1", "Option 2", "Option 3", "Option 4", "Other"]
        }}
        
        Make sure the question is different from previous questions and progresses the assessment meaningfully.
        """
    
    async def _call_gemini_for_question(self, prompt: str) -> Dict[str, Any]:
        try:
            model = genai.GenerativeModel(self.reasoning_model)
            response = await model.generate_content_async(prompt)
            
            import json
            response_text = response.text.strip()
            
            if "```json" in response_text:
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif "```" in response_text:
                response_text = response_text.split("```")[1].strip()
            
            return json.loads(response_text)
            
        except Exception as e:
            print(f"Error calling Gemini for question: {e}")
            raise
    
    def _get_fallback_first_question(self, symptoms: str) -> Dict[str, Any]:
        if any(word in symptoms.lower() for word in ["pain", "hurt", "ache"]):
            return {
                "question": {
                    "question_text": "How would you rate your eye pain on a scale of 1-10?",
                    "options": ["1-3 (Mild)", "4-6 (Moderate)", "7-10 (Severe)", "No pain", "Other"]
                },
                "doctor_guess": "Ophthalmologist",
                "rag_context": []
            }
        else:
            return {
                "question": {
                    "question_text": "How long have you been experiencing these eye symptoms?",
                    "options": ["Less than 24 hours", "1-7 days", "1-4 weeks", "More than a month", "Other"]
                },
                "doctor_guess": "Optometrist", 
                "rag_context": []
            }
    
    def _get_fallback_followup_question(self, session: Session) -> Dict[str, Any]:
        question_count = len(session.questions)
        
        fallback_questions = [
            {
                "question_text": "Is your vision affected in one eye or both eyes?",
                "options": ["Left eye only", "Right eye only", "Both eyes", "Vision is fine", "Other"]
            },
            {
                "question_text": "Do you experience sensitivity to light?",
                "options": ["Yes, severe", "Yes, moderate", "Yes, mild", "No sensitivity", "Other"]
            },
            {
                "question_text": "Do you see any discharge from your eyes?",
                "options": ["Yes, yellow/green", "Yes, clear", "Yes, bloody", "No discharge", "Other"]
            },
            {
                "question_text": "Have you had any recent eye injuries or surgery?",
                "options": ["Recent injury", "Recent surgery", "Both", "Neither", "Other"]
            }
        ]
        
        if question_count < len(fallback_questions):
            return {
                "question": fallback_questions[question_count],
                "rag_context": []
            }
        else:
            return {
                "question": fallback_questions[-1],  
                "rag_context": []
            }

question_service = QuestionGenerationService()
