import asyncio
import json
import websockets
import os
import psycopg2
import uuid

# Force bypass onboarding
PG_URI = os.getenv('PG_URI', 'postgresql://postgres:0xSploit%401234@34.57.252.40:5432/medical_agent')
try:
    conn = psycopg2.connect(PG_URI)
    cursor = conn.cursor()
    
    user_id = str(uuid.uuid4())
    cursor.execute("""
        INSERT INTO users (user_id, whatsapp_number, onboarding_step, persona_type, first_name) 
        VALUES (%s, 'ws_test_ocr', 6, 'Companion', 'Tester')
        ON CONFLICT (whatsapp_number) DO UPDATE SET onboarding_step = 6;
    """, (user_id,))
    conn.commit()
    conn.close()
except Exception as e:
    print('DB Error:', e)

async def test_ws():
    uri = 'ws://localhost:8000/api/chat/stream'
    async with websockets.connect(uri) as ws:
        await ws.send(json.dumps({
            'phone': 'ws_test_ocr',
            'message': 'Verified'
        }))
        while True:
            try:
                response = await ws.recv()
                data = json.loads(response)
                print('WS EVENT:', data['type'])
                if data['type'] == 'chunk':
                    print('  CONTENT:', data['content'][:50])
                elif data['type'] == 'error' or data['type'] == 'done':
                    break
            except Exception as e:
                print('Error:', e)
                break

asyncio.run(test_ws())
