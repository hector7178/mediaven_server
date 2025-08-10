import os
from supabase import create_client, Client
from datetime import datetime
import json

class ConversationManager:
    def __init__(self):
        self.url = os.getenv("SUPABASE_URL")
        self.key = os.getenv("SUPABASE_KEY")
        
        if not self.url or not self.key:
            raise RuntimeError(
                "Variables de entorno SUPABASE_URL y SUPABASE_KEY no configuradas"
            )
        
        self.client: Client = create_client(self.url, self.key)
    
    def get_or_create_conversation(self, user_id: str, session_id: str = None):
        """Obtiene una conversación existente o crea una nueva"""
        try:
            # Si no se proporciona session_id, crear uno nuevo
            if not session_id:
                session_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{user_id[:4]}"
            
            # Intentar obtener una conversación activa
            response = self.client.table('conversations') \
                .select("*") \
                .eq('user_id', user_id) \
                .eq('session_id', session_id) \
                .maybe_single() \
                .execute()
            
            if response.data:
                return response.data
            
            # Si no existe, crear una nueva
            new_conversation = {
                "user_id": user_id,
                "session_id": session_id,
                "messages": [],
                "current_categories": []
            }
            
            response = self.client.table('conversations') \
                .insert(new_conversation) \
                .execute()
            
            return response.data[0]
            
        except Exception as e:
            print(f"Error en get_or_create_conversation: {str(e)}")
            # En caso de error, crear una conversación en memoria
            return {
                "id": "temp_id",
                "user_id": user_id,
                "session_id": session_id or f"temp_session_{user_id}",
                "messages": [],
                "current_categories": [],
                "is_temp": True
            }
    
    def add_message(self, conversation_id: str, role: str, content: str, categories: list = None):
        """Agrega un mensaje a la conversación y actualiza las categorías"""
        try:
            # Obtener conversación actual
            response = self.client.table('conversations') \
                .select("messages, current_categories") \
                .eq('id', conversation_id) \
                .single() \
                .execute()
            
            if not response.data:
                return False
                
            current_data = response.data
            
            # Actualizar mensajes
            updated_messages = current_data["messages"] + [{
                "role": role,
                "content": content,
                "timestamp": datetime.now().isoformat()
            }]
            
            # Actualizar categorías si se proporcionan
            updated_categories = current_data["current_categories"]
            if categories:
                # Mantener solo las 5 categorías más relevantes
                updated_categories = list(set(updated_categories + categories))[:5]
            
            # Actualizar en la base de datos
            self.client.table('conversations') \
                .update({
                    "messages": updated_messages,
                    "current_categories": updated_categories,
                    "updated_at": datetime.now().isoformat()
                }) \
                .eq('id', conversation_id) \
                .execute()
            
            return True
            
        except Exception as e:
            print(f"Error en add_message: {str(e)}")
            return False
    
    def get_conversation_context(self, conversation_id: str, max_messages: int = 10):
        """Obtiene el contexto de la conversación para usar en prompts"""
        try:
            response = self.client.table('conversations') \
                .select("messages") \
                .eq('id', conversation_id) \
                .single() \
                .execute()
            
            if not response.data or not response.data["messages"]:
                return ""
                
            # Obtener los últimos mensajes (contexto reciente)
            messages = response.data["messages"][-max_messages:]
            
            # Formatear para el prompt
            context = "Historial de conversación reciente:\n"
            for msg in messages:
                role = "Usuario" if msg["role"] == "user" else "Asistente"
                context += f"{role}: {msg['content']}\n"
                
            return context
            
        except Exception as e:
            print(f"Error en get_conversation_context: {str(e)}")
            return ""

    def get_user_categories(self, user_id: str):
        """Obtiene las categorías más relevantes del historial del usuario"""
        try:
            response = self.client.table('conversations') \
                .select("current_categories") \
                .eq('user_id', user_id) \
                .order('updated_at', desc=True) \
                .limit(5) \
                .execute()
            
            if not response.data:
                return []
                
            # Combinar y contar frecuencia de categorías
            all_categories = []
            for conv in response.data:
                all_categories.extend(conv["current_categories"])
            
            # Contar frecuencias y obtener las más comunes
            category_freq = {}
            for cat in all_categories:
                category_freq[cat] = category_freq.get(cat, 0) + 1
            
            # Ordenar por frecuencia y devolver las 5 más comunes
            sorted_categories = sorted(category_freq.items(), key=lambda x: x[1], reverse=True)
            return [cat for cat, _ in sorted_categories[:5]]
            
        except Exception as e:
            print(f"Error en get_user_categories: {str(e)}")
            return []