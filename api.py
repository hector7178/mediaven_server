import os
import json
import re
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
import io
import uvicorn
import uuid
from datetime import datetime
from supabase import create_client, Client

app = FastAPI(
    title="IA Médica Virtual",
    description="Asistente médico virtual que analiza síntomas y sugiere diagnósticos y tratamientos preliminares."
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configurar Gemini
api_key = "AIzaSyBw9Er1MYgz2TAYYaVk6dRqWuF7WCMFy9M"
if not api_key:
    raise RuntimeError("GOOGLE_API_KEY no configurada.")
genai.configure(api_key=api_key)


# ======================
# MOTOR DE DIAGNÓSTICO MÉDICO
# ======================

class MedicalDiagnosisEngine:
    def __init__(self, dataset_path="medical_dataset.json"):
        self.dataset_path = dataset_path
        self.diseases_df = self._load_dataset()
        self.vectorizer = None
        self.tfidf_matrix = None
        if not self.diseases_df.empty:
            self._build_index()

    def _load_dataset(self):
        """Carga el dataset de enfermedades y síntomas"""
        try:
            if not os.path.exists(self.dataset_path):
                print(f"Advertencia: Dataset '{self.dataset_path}' no encontrado.")
                return pd.DataFrame(columns=["disease", "symptoms", "treatment", "severity", "specialist"])

            with open(self.dataset_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Normalizar síntomas a string
            processed = []
            for item in data:
                symptoms_str = ", ".join([s.strip().lower() for s in item.get("symptoms", [])])
                processed.append({
                    "disease": item["disease"],
                    "symptoms": symptoms_str,
                    "treatment": item.get("treatment", "No disponible"),
                    "severity": item.get("severity", "unknown"),
                    "specialist": item.get("specialist", "General"),
                    "search_text": f"{item['disease'].lower()} {symptoms_str}"
                })
            return pd.DataFrame(processed)
        except Exception as e:
            print(f"Error cargando dataset médico: {str(e)}")
            return pd.DataFrame(columns=["disease", "symptoms", "treatment", "severity", "specialist", "search_text"])

    def _build_index(self):
        """Construye índice TF-IDF para búsqueda de similitud"""
        self.vectorizer = TfidfVectorizer(stop_words=["y", "el", "la", "de", "en", "un", "una"])
        self.tfidf_matrix = self.vectorizer.fit_transform(self.diseases_df["search_text"])

    def extract_symptoms_from_conversation(self, conversation, image_analysis=None):
        """Extrae síntomas del texto usando Gemini"""
        model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=(
                "Eres un médico especialista en diagnóstico. Analiza el texto y extrae SOLO los síntomas médicos "
                "mencionados por el paciente. Devuelve un array JSON con los síntomas en minúsculas y sin detalles. "
                "Ejemplo: ['fiebre', 'dolor de cabeza', 'tos']"
            )
        )

        prompt = f"Conversación del paciente: {conversation}"
        if image_analysis:
            prompt += f"\nAnálisis de imagen: {image_analysis}"

        try:
            response = model.generate_content(
                prompt,
                generation_config={"temperature": 0.1, "max_output_tokens": 100}
            )
            text = response.text.strip()
            symptoms = json.loads(text) if isinstance(json.loads(text), list) else []
            return [s.lower() for s in symptoms if isinstance(s, str)]
        except:
            return re.findall(r'\b(fiebre|tos|dolor de cabeza|náuseas|vómito|dolor abdominal|diarrea|mareo)\b', conversation.lower())

    def get_diagnosis_recommendations(self, symptoms, max_results=5):
        """Devuelve diagnósticos sugeridos basados en síntomas"""
        if not symptoms or self.diseases_df.empty:
            return {"diagnoses": [], "match_count": 0}

        query = ", ".join(symptoms)
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()

        top_indices = np.argsort(similarities)[::-1][:max_results]
        diagnoses = []

        for idx in top_indices:
            if similarities[idx] < 0.1:
                continue
            row = self.diseases_df.iloc[idx]
            diagnoses.append({
                "disease": row["disease"],
                "symptoms": row["symptoms"],
                "treatment": row["treatment"],
                "severity": row["severity"],
                "specialist": row["specialist"],
                "confidence": round(float(similarities[idx]), 2)
            })

        return {
            "diagnoses": diagnoses,
            "match_count": len(diagnoses),
            "provided_symptoms": symptoms
        }


# Inicializar motor médico
try:
    diagnosis_engine = MedicalDiagnosisEngine()
    print(f"Dataset médico cargado: {len(diagnosis_engine.diseases_df)} enfermedades")
except Exception as e:
    print(f"Error: {e}")
    diagnosis_engine = MedicalDiagnosisEngine()


# ======================
# GESTOR DE CONVERSACIONES
# ======================

class ConversationManager:
    def __init__(self):
        self.url = "https://ycaheghfuknswbavqgfx.supabase.co"
        self.key = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6InljYWhlZ2hmdWtuc3diYXZxZ2Z4Iiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTM3OTM3MTMsImV4cCI6MjA2OTM2OTcxM30.G_Q3_SmFwClsJMiREVJjj6brysF62W8Ecm5CtpewLwQ"
        self.client = create_client(self.url, self.key) if self.url and self.key else None

    def get_or_create_conversation(self, user_id, session_id=None):
        if not self.client:
            return {"id": f"temp_{uuid.uuid4()}", "messages": [], "current_symptoms": []}
        session_id = session_id or f"session_{user_id}_{datetime.now().strftime('%Y%m%d')}"
        res = self.client.table('medical_conversations').select("*").eq('user_id', user_id).eq('session_id', session_id).maybe_single().execute()
        if res.data:
            return res.data
        new = {"user_id": user_id, "session_id": session_id, "messages": [], "current_symptoms": []}
        return self.client.table('medical_conversations').insert(new).execute().data[0]

    def add_message(self, conv_id, role, content, symptoms=None):
        if not self.client:
            return
        res = self.client.table('medical_conversations').select("messages, current_symptoms").eq('id', conv_id).single().execute()
        if not res.data:
            return
        updated_messages = res.data["messages"] + [{"role": role, "content": content, "timestamp": datetime.now().isoformat()}]
        updated_symptoms = list(set(res.data["current_symptoms"] + (symptoms or [])))[:10]
        self.client.table('medical_conversations').update({
            "messages": updated_messages, "current_symptoms": updated_symptoms
        }).eq('id', conv_id).execute()

    def get_conversation_context(self, conv_id, max_msgs=5):
        if not self.client:
            return ""
        try:
            res = self.client.table('medical_conversations').select("messages").eq('id', conv_id).single().execute()
            msgs = res.data.get("messages", [])[-max_msgs:]
            return "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in msgs])
        except:
            return ""


conversation_manager = ConversationManager()


# ======================
# MODELO DE CHAT MÉDICO
# ======================

class MedicalChatModel:
    def __init__(self):
        self.model = genai.GenerativeModel(
            model_name="gemini-1.5-flash",
            system_instruction=(
                "Eres un médico virtual con 15 años de experiencia. Tu función es escuchar síntomas, "
                "sugerir posibles diagnósticos diferenciales y tratamientos generales. Siempre debes aclarar que "
                "esta no es una consulta médica oficial y que el paciente debe acudir a un profesional presencial "
                "para confirmar el diagnóstico. Sé empático, claro y evita dramatizar. Si hay riesgo vital, "
                "indica que debe ir a urgencias. No recomiendes medicamentos específicos sin contexto."
            )
        )

    def generate_response(self, message, image_analysis=None):
        content = [message]
        if image_analysis:
            content.append(image_analysis)
        try:
            response = self.model.generate_content(
                content,
                generation_config={"temperature": 0.5, "max_output_tokens": 400}
            )
            return (response.text.strip() +
                    "\n\n⚠️ *Nota: Esta es una sugerencia preliminar. Consulta a un médico para diagnóstico definitivo.*")
        except Exception as e:
            return f"Error generando respuesta: {str(e)}"


chat_model = MedicalChatModel()


# ======================
# ENDPOINTS
# ======================

class MessageRequest(BaseModel):
    message: str
    include_diagnosis: bool = False

@app.post("/chat", response_model=dict)
async def medical_chat(
    message: str = Form(...),
    image: UploadFile = File(None),
    include_diagnosis: bool = Form(False),
    user_id: str = Form(None),
    session_id: str = Form(None)
):
    if len(message.strip()) < 3:
        raise HTTPException(status_code=400, detail="Mensaje demasiado corto.")

    user_id = user_id or f"anon_{uuid.uuid4().hex[:8]}"

    conversation = conversation_manager.get_or_create_conversation(user_id, session_id)
    conversation_id = conversation["id"]

    image_analysis = None
    if image:
        if image.content_type not in ["image/jpeg", "image/png", "image/webp"]:
            raise HTTPException(status_code=400, detail="Formato de imagen no soportado.")
        img_bytes = await image.read()
        if len(img_bytes) > 5 * 1024 * 1024:
            raise HTTPException(status_code=400, detail="Imagen demasiado grande.")
        try:
            img = Image.open(io.BytesIO(img_bytes))
            img.verify()
            img_model = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                system_instruction="Describe hallazgos médicos en la imagen: lesiones, inflamación, coloración, etc."
            )
            resp = img_model.generate_content(
                ["Analiza esta imagen desde un punto de vista médico:", Image.open(io.BytesIO(img_bytes))],
                generation_config={"max_output_tokens": 150}
            )
            image_analysis = f"Análisis de imagen: {resp.text.strip()}" if resp.text else None
        except Exception as e:
            print(f"Error en análisis de imagen: {e}")

    # Contexto
    context = conversation_manager.get_conversation_context(conversation_id)
    full_message = f"{context}\nPaciente: {message}" if context else message

    # Respuesta del chat
    chat_response = chat_model.generate_response(full_message, image_analysis)

    # Extraer síntomas
    symptoms = diagnosis_engine.extract_symptoms_from_conversation(message, image_analysis)
    conversation_manager.add_message(conversation_id, "user", message, symptoms)
    conversation_manager.add_message(conversation_id, "assistant", chat_response, symptoms)

    # Diagnóstico si se solicita
    diagnosis = None
    if include_diagnosis and not diagnosis_engine.diseases_df.empty:
        diagnosis = diagnosis_engine.get_diagnosis_recommendations(symptoms, max_results=3)

    return {
        "response": chat_response,
        "image_analysis": image_analysis,
        "user_id": user_id,
        "conversation_id": conversation_id,
        "symptoms_detected": symptoms,
        "diagnosis": diagnosis
    }


@app.post("/diagnose", response_model=dict)
async def diagnose(request: MessageRequest):
    if diagnosis_engine.diseases_df.empty:
        raise HTTPException(status_code=500, detail="Dataset no disponible.")
    symptoms = diagnosis_engine.extract_symptoms_from_conversation(request.message)
    diagnosis = diagnosis_engine.get_diagnosis_recommendations(symptoms)
    return diagnosis


@app.get("/diseases")
async def get_diseases():
    if diagnosis_engine.diseases_df.empty:
        return {"diseases": []}
    return {"diseases": diagnosis_engine.diseases_df["disease"].unique().tolist()}


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model": "gemini-1.5-flash-medical",
        "capabilities": ["symptom_analysis", "diagnosis_suggestion", "treatment_guidance"],
        "disease_count": len(diagnosis_engine.diseases_df),
        "supabase": "connected" if conversation_manager.client else "disconnected"
    }


if __name__ == "__main__":
    if not os.path.exists("medical_dataset.json"):
        print("⚠️  No se encontró medical_dataset.json. El sistema funcionará sin diagnósticos.")
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)