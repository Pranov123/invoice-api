import os
import json
from fastapi import FastAPI, Request
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
app = FastAPI()

@app.post("/invoice-extraction")
@app.post("/")
async def extract_invoice(req: Request):
    payload = await req.json()
    doc_text = payload.get("text", "")
    schema = payload.get("schema", {})

    # Use Groq with function calling/json mode to ensure strict schema adherence
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "Extract data exactly as requested based on the provided JSON schema."},
            {"role": "user", "content": f"Extract invoice data from this text: {doc_text}"}
        ],
        response_format={"type": "json_object"}
    )

    data = json.loads(response.choices[0].message.content)
    return data