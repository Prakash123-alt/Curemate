import asyncio
import json
import websockets
import os
import psycopg2
import uuid

# Setup
PG_URI = os.getenv('PG_URI', 'postgresql://postgres:0xSploit%401234@34.57.252.40:5432/medical_agent')
try:
    conn = psycopg2.connect(PG_URI)
    cursor = conn.cursor()
    
    # 1. Ensure user
    cursor.execute("SELECT user_id FROM users WHERE whatsapp_number = 'ws_test_ocr'")
    row = cursor.fetchone()
    if not row:
        user_id = str(uuid.uuid4())
        cursor.execute("""
            INSERT INTO users (user_id, whatsapp_number, onboarding_step, persona_type, first_name) 
            VALUES (%s, 'ws_test_ocr', 6, 'Companion', 'Tester')
        """, (user_id,))
    else:
        user_id = row[0]
        
    # 2. Inject a fake prescription (unverified) with a fake medicine "GigaFakeMedXYZ"
    fake_json = {
        "medicines": [
            {
                "name": "SuperFakeMedicineThatDoesNotExist1234",
                "dosage": "500mg",
                "frequency": "1-0-1"
            },
            {
                "name": "Paracetamol",
                "dosage": "650mg",
                "frequency": "1-1-1"
            }
        ]
    }
    cursor.execute("DELETE FROM prescriptions WHERE user_id = %s", (user_id,))
    cursor.execute(
        "INSERT INTO prescriptions (user_id, extracted_json, is_verified) VALUES (%s, %s, FALSE)",
        (user_id, json.dumps(fake_json))
    )
    conn.commit()
    conn.close()
    print("Injected fake prescription for ws_test_ocr")
except Exception as e:
    print('DB Error:', e)


async def test_ws():
    uri = 'ws://localhost:8000/api/chat/stream'
    print("Connecting to ws...")
    async with websockets.connect(uri) as ws:
        print("Sending Verified command...")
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
                    print('  CONTENT:', data['content'])
                elif data['type'] == 'error' or data['type'] == 'done':
                    break
            except Exception as e:
                print('Error:', e)
                break

asyncio.run(test_ws())
