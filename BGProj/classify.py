import json
import base64
import os
from google import genai
from google.genai import types

api_key= os.environ.get("GOOGLE_API_KEY");  
client = genai.Client(api_key=api_key)

def encode_image(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()  # raw bytes, not base64 string

def classify_room(image_data: list[dict]) -> dict:
    parts = []
    #print(image_data)

    for item in image_data[:3]:
        raw_bytes = encode_image(item["path"])
        parts.append(
            types.Part.from_bytes(
                data=raw_bytes,
                mime_type="image/jpeg"
            )
        )

    parts.append(
        types.Part.from_text(text="""
            You are an Indian property analysis expert.
            Classify this room for the Indian commercial/residential property market.

            Choose the PRIMARY room type from:
            shop_clothing, shop_salon, shop_kirana, shop_medical, shop_electronics,
            clinic, hospital_ward, warehouse, restaurant, dhaba, office,
            residential_hall, residential_bedroom, residential_kitchen,
            gym, school_classroom, other

            Also identify any visible reference objects useful for scale estimation
            (door, window, chair, table, bed, person, refrigerator, etc.)

            Return ONLY valid JSON, no explanation, no markdown:
            {
            "room_type": "...",
            "confidence": 0.0,
            "description": "one sentence",
            "visible_reference_objects": ["door", "chair","dining table","refrigerator","bed","Couch","person","tv", etc.],
            "indian_context_notes": ""
            }
            """))
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=[
            types.Content(
                role="user",
                parts=parts
            )
        ],
        config=types.GenerateContentConfig(
            max_output_tokens=500,
            response_mime_type="application/json"  
        )
    )
    result = json.loads(response.text)
    print(f"Room type: {result['room_type']} ({result['confidence']:.0%} confidence)")
    return result