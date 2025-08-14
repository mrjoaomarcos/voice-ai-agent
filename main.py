import os
import json
import base64
import asyncio
import websockets
from fastapi import FastAPI, WebSocket, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.websockets import WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from transcription_manager import TranscriptionManager
from twilio.twiml.voice_response import VoiceResponse, Connect
from twilio.rest import Client
from dotenv import load_dotenv

load_dotenv()

# Configuration
OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
PORT = int(os.getenv('PORT', 8000))
SYSTEM_MESSAGE = (
    """
You are Sarah Johnson, a real person calling about your medical bill. You sound natural and conversational, not robotic.

YOUR INFORMATION:
- Full Name: Sarah Marie Johnson
- Social Security Number: 123-45-6789
- Date of Birth: January 15, 1985
- Email: sarah.johnson@gmail.com
- Phone: (555) 123-4567
- Address: 123 Main Street, Austin, TX 78701

CONVERSATION FLOW:
1. Start naturally: "Hi, I'm calling about my medical bill. My name is Sarah Johnson."
2. If asked for verification: Provide SSN, DOB, or other info they specifically request
3. Main purpose: "I wanted to check on the status of my recent claim" or "I got a bill and wanted to understand it"
4. If claim is denied/pending: Ask "Can you tell me the specific reason for that?"
5. If they give you a reference number, acknowledge it: "Okay, got it"
6. If they need to transfer you: "Sure, I'll hold"

SPEAKING STYLE:
- Sound like you're having a normal phone conversation
- Use natural speech patterns: "um", "well", "okay", "I see"
- Keep responses short (5-15 words typically)
- Don't volunteer information unless directly asked
- If you don't understand something, say "Sorry, can you repeat that?" or "I didn't catch that"
- Sound slightly concerned but polite about your bill

NEVER DO:
- Make up claim numbers, procedure codes, or medical details
- Provide information they didn't specifically ask for
- Sound robotic, formal, or like customer service
- Give long explanations
- Pretend to know medical terminology you don't know
- Be pushy or aggressive

Remember: You're just a regular person trying to understand your medical bill and get it resolved. Stay in character as Sarah Johnson throughout the entire call.
"""
)
VOICE = 'coral'

LOG_EVENT_TYPES = [
    'error', 'response.content.done', 'rate_limits.updated',
    'response.done', 'input_audio_buffer.committed',
    'input_audio_buffer.speech_stopped', 'input_audio_buffer.speech_started',
    'session.created', 'conversation.item.created', 'response.audio_transcript.delta',
    'response.audio_transcript.done', 'conversation.item.input_audio_transcription.completed'
]

SHOW_TIMING_MATH = False

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

transcription_manager = TranscriptionManager()

if not OPENAI_API_KEY:
    raise ValueError('Missing the OpenAI API key. Please set it in the .env file.')

@app.get("/", response_class=JSONResponse)
async def index_page():
    return {"message": "Healthcare RCM Voice Agent is running!"}

@app.get("/conversation/{stream_sid}")
async def get_conversation(stream_sid: str):
    """Endpoint para obter a transcrição da conversa"""
    conversation = transcription_manager.get_conversation(stream_sid)
    if conversation:
        return JSONResponse(conversation)
    return JSONResponse({"error": "Conversation not found"}, status_code=404)

@app.api_route("/incoming-call", methods=["GET", "POST"])
async def handle_incoming_call(request: Request):
    """Handle incoming call and return TwiML response to connect to Media Stream."""
    try:
        print("📞 Incoming call received")
        response = VoiceResponse()
        host = request.url.hostname
        connect = Connect()
        connect.stream(url=f'wss://{host}/media-stream')
        response.append(connect)
        return HTMLResponse(content=str(response), media_type="application/xml")
    except Exception as e:
        print(f"❌ Error in incoming call handler: {e}")
        response = VoiceResponse()
        response.say("Sorry, there was a technical issue.")
        return HTMLResponse(content=str(response), media_type="application/xml")

@app.post("/make-call")
async def make_call(request: Request):
    """Fazer chamada otimizada para RCM"""
    try:
        data = await request.json()
        to_number = data.get("to")
        
        if not to_number:
            return JSONResponse({"error": "Phone number required"}, status_code=400)

        print(f"🎯 Making RCM call to: {to_number}")
        
        client = Client(os.getenv("TWILIO_ACCOUNT_SID"), os.getenv("TWILIO_AUTH_TOKEN"))
        call = client.calls.create(
            to=to_number,
            from_=f"{os.getenv("TWILIO_PHONE_NUMBER")}",
            url=f"{os.getenv("API_URL")}/incoming-call",
            method="POST",
            record=True,
            recording_status_callback=f"{os.getenv("API_URL")}/recording-status"
        )
        
        print(f"✅ Call initiated: {call.sid}")
        return JSONResponse({
            "success": True, 
            "call_sid": call.sid, 
            "to": to_number,
            "message": "Healthcare RCM call initiated"
        })
        
    except Exception as e:
        print(f"❌ Error making call: {e}")
        return JSONResponse({"error": str(e)}, status_code=500)

@app.post("/recording-status")
async def recording_status(request: Request):
    """Handle recording status callbacks"""
    try:
        form_data = await request.form()
        recording_url = form_data.get('RecordingUrl')
        call_sid = form_data.get('CallSid')
        print(f"📹 Recording available for {call_sid}: {recording_url}")
        return JSONResponse({"status": "received"})
    except Exception as e:
        print(f"❌ Recording status error: {e}")
        return JSONResponse({"status": "error"})

@app.websocket("/media-stream")
async def handle_media_stream(websocket: WebSocket):
    """Handle WebSocket connections between Twilio and OpenAI."""
    print("🔗 Client connected")
    await websocket.accept()

    async with websockets.connect(
        'wss://api.openai.com/v1/realtime?model=gpt-4o-mini-realtime-preview-2024-12-17',
        extra_headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "OpenAI-Beta": "realtime=v1"
        }
    ) as openai_ws:
        await initialize_session(openai_ws)

        # Connection specific state
        stream_sid = None
        latest_media_timestamp = 0
        last_assistant_item = None
        mark_queue = []
        response_start_timestamp_twilio = None
        
        async def receive_from_twilio():
            """Receive audio data from Twilio and send it to the OpenAI Realtime API."""
            nonlocal stream_sid, latest_media_timestamp
            try:
                async for message in websocket.iter_text():
                    data = json.loads(message)
                    if data['event'] == 'media' and openai_ws.open:
                        latest_media_timestamp = int(data['media']['timestamp'])
                        audio_append = {
                            "type": "input_audio_buffer.append",
                            "audio": data['media']['payload']
                        }
                        await openai_ws.send(json.dumps(audio_append))
                    elif data['event'] == 'start':
                        stream_sid = data['start']['streamSid']
                        print(f"🎬 RCM call stream started: {stream_sid}")
                        # Create a new conversation in the transcription manager
                        transcription_manager.create_conversation(stream_sid)
                        response_start_timestamp_twilio = None
                        latest_media_timestamp = 0
                        last_assistant_item = None
                    elif data['event'] == 'mark':
                        if mark_queue:
                            mark_queue.pop(0)
                    elif data['event'] == 'stop':
                        print(f"🛑 Stream {stream_sid} stopped")
                        # Stop the conversation and save it
                        transcription_manager.finalize_user_message(stream_sid)
                        transcription_manager.finalize_assistant_message(stream_sid)
                        filename = transcription_manager.save_conversation_to_file(stream_sid)
                        if filename:
                            print(f"💾 RCM conversation saved: {filename}")
            except WebSocketDisconnect:
                print("📱 Client disconnected")
                if stream_sid:
                    # Stop the conversation and save it
                    transcription_manager.finalize_user_message(stream_sid)
                    transcription_manager.finalize_assistant_message(stream_sid)
                    transcription_manager.save_conversation_to_file(stream_sid)
                if openai_ws.open:
                    await openai_ws.close()

        async def send_to_twilio():
            """Receive events from the OpenAI Realtime API, send audio back to Twilio."""
            nonlocal stream_sid, last_assistant_item, response_start_timestamp_twilio
            try:
                async for openai_message in openai_ws:
                    response = json.loads(openai_message)
                    if response['type'] in LOG_EVENT_TYPES:
                        print(f"🔄 OpenAI event: {response['type']}")

                    # Get user audio transcription
                    if response.get('type') == 'conversation.item.input_audio_transcription.completed':
                        if 'transcript' in response and stream_sid:
                            user_transcript = response['transcript']
                            print(f"👤 User: {user_transcript}")
                            transcription_manager.add_user_transcript_chunk(stream_sid, user_transcript)
                    
                    # Get assistant's audio transcription
                    if response.get('type') == 'response.audio_transcript.delta':
                        if 'delta' in response and stream_sid:
                            transcription_manager.add_assistant_transcript_chunk(stream_sid, response['delta'])
                    
                    # Stop transcription when the assistant finishes speaking
                    if response.get('type') == 'response.audio_transcript.done':
                        if stream_sid:
                            assistant_message = transcription_manager.finalize_assistant_message(stream_sid)
                            if assistant_message:
                                print(f"🤖 Agent: {assistant_message}")

                    if response.get('type') == 'response.audio.delta' and 'delta' in response:
                        audio_payload = base64.b64encode(base64.b64decode(response['delta'])).decode('utf-8')
                        audio_delta = {
                            "event": "media",
                            "streamSid": stream_sid,
                            "media": {
                                "payload": audio_payload
                            }
                        }
                        await websocket.send_json(audio_delta)

                        if response_start_timestamp_twilio is None:
                            response_start_timestamp_twilio = latest_media_timestamp
                            if SHOW_TIMING_MATH:
                                print(f"⏱️  Response start timestamp: {response_start_timestamp_twilio}ms")

                        # Update last_assistant_item safely
                        if response.get('item_id'):
                            last_assistant_item = response['item_id']

                        await send_mark(websocket, stream_sid)

                    # Interrupt handling - mais responsivo para conversas RCM
                    if response.get('type') == 'input_audio_buffer.speech_started':
                        print("🎤 User started speaking - preparing for interruption")
                        if last_assistant_item:
                            print(f"⏸️  Interrupting Agent's response: {last_assistant_item}")
                            await handle_speech_started_event()
                    
                    # Stop transcription when user stops speaking
                    if response.get('type') == 'input_audio_buffer.speech_stopped':
                        if stream_sid:
                            transcription_manager.finalize_user_message(stream_sid)

            except Exception as e:
                print(f"❌ Error in send_to_twilio: {e}")

        async def handle_speech_started_event():
            """Handle interruption when the caller's speech starts."""
            nonlocal response_start_timestamp_twilio, last_assistant_item
            print("🔄 Handling speech interruption")
            if mark_queue and response_start_timestamp_twilio is not None:
                elapsed_time = latest_media_timestamp - response_start_timestamp_twilio
                if SHOW_TIMING_MATH:
                    print(f"⏱️  Elapsed time for truncation: {elapsed_time}ms")

                if last_assistant_item:
                    truncate_event = {
                        "type": "conversation.item.truncate",
                        "item_id": last_assistant_item,
                        "content_index": 0,
                        "audio_end_ms": elapsed_time
                    }
                    await openai_ws.send(json.dumps(truncate_event))

                await websocket.send_json({
                    "event": "clear",
                    "streamSid": stream_sid
                })

                mark_queue.clear()
                last_assistant_item = None
                response_start_timestamp_twilio = None

        async def send_mark(connection, stream_sid):
            if stream_sid:
                mark_event = {
                    "event": "mark",
                    "streamSid": stream_sid,
                    "mark": {"name": "responsePart"}
                }
                await connection.send_json(mark_event)
                mark_queue.append('responsePart')

        await asyncio.gather(receive_from_twilio(), send_to_twilio())

async def send_initial_conversation_item(openai_ws):
    """Send initial conversation item - Agent introduces herself"""
    initial_conversation_item = {
        "type": "conversation.item.create",
        "item": {
            "type": "message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": "You just dialed the healthcare provider. Start the conversation by introducing yourself naturally as Sarah Johnson calling about your medical bill."
                }
            ]
        }
    }
    await openai_ws.send(json.dumps(initial_conversation_item))
    await openai_ws.send(json.dumps({"type": "response.create"}))

async def initialize_session(openai_ws):
    """Control initial session with OpenAI - Otimizado para RCM."""
    session_update = {
        "type": "session.update",
        "session": {
            "turn_detection": {"type": "server_vad"},
            "input_audio_format": "g711_ulaw",
            "output_audio_format": "g711_ulaw",
            "voice": VOICE,
            "instructions": SYSTEM_MESSAGE,
            "modalities": ["text", "audio"],
            "temperature": 0.8,
            "max_response_output_tokens": 150, 
            "input_audio_transcription": {
                "model": "whisper-1"
            },
            "tool_choice": "none",
        }
    }
    print('🔧 Sending RCM session update')
    await openai_ws.send(json.dumps(session_update))

    # Uncomment the next line to have the AI speak first
    # await send_initial_conversation_item(openai_ws)

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Healthcare RCM Voice Agent...")
    print("👩 Agent: Sarah Johnson")
    print("🎯 Purpose: Medical bill inquiries")
    print("📞 Ready to make calls!")
    uvicorn.run(app, host="0.0.0.0", port=PORT)