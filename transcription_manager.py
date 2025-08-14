import json
from datetime import datetime

class DateTimeEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

class TranscriptionManager:
    def __init__(self):
        self.conversations = {}
    
    def create_conversation(self, stream_sid):
        self.conversations[stream_sid] = {
            'messages': [],
            'start_time': datetime.now(),
            'current_user_transcript': '',
            'current_assistant_transcript': ''
        }
    
    def add_user_transcript_chunk(self, stream_sid, text):
        if stream_sid in self.conversations:
            self.conversations[stream_sid]['current_user_transcript'] += text
    
    def add_assistant_transcript_chunk(self, stream_sid, text):
        if stream_sid in self.conversations:
            self.conversations[stream_sid]['current_assistant_transcript'] += text
    
    def finalize_user_message(self, stream_sid):
        if stream_sid in self.conversations and self.conversations[stream_sid]['current_user_transcript'].strip():
            message = {
                'speaker': 'user',
                'text': self.conversations[stream_sid]['current_user_transcript'].strip(),
                'timestamp': datetime.now().isoformat()
            }
            self.conversations[stream_sid]['messages'].append(message)
            self.conversations[stream_sid]['current_user_transcript'] = ''
            print(f"USUÁRIO: {message['text']}")
    
    def finalize_assistant_message(self, stream_sid):
        if stream_sid in self.conversations and self.conversations[stream_sid]['current_assistant_transcript'].strip():
            message = {
                'speaker': 'assistant',
                'text': self.conversations[stream_sid]['current_assistant_transcript'].strip(),
                'timestamp': datetime.now().isoformat()
            }
            self.conversations[stream_sid]['messages'].append(message)
            self.conversations[stream_sid]['current_assistant_transcript'] = ''
            print(f"AGENTE: {message['text']}")
    
    def get_conversation(self, stream_sid):
        return self.conversations.get(stream_sid, {})
    
    def save_conversation_to_file(self, stream_sid):
        if stream_sid in self.conversations:
            conversation = self.conversations[stream_sid]
            filename = f"conversation_{stream_sid}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(conversation, f, ensure_ascii=False, indent=2, cls=DateTimeEncoder)
            print(f"Conversa salva em: {filename}")
            return filename
        return None