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
    # We force the model to use these specific keys
    schema = payload.get("schema", {})

    prompt = f"""
    Extract the following invoice data from the text. 
    You must return a JSON object with EXACTLY these keys:
    vendor, currency, total_amount, invoice_date, due_in_days, is_paid, priority, contact_email, line_items, item_count.
    
    Rules:
    - total_amount: Integer, no symbols.
    - invoice_date: YYYY-MM-DD.
    - due_in_days: Integer.
    - is_paid: Boolean.
    - priority: one of low, normal, high, urgent.
    - contact_email: Lowercase.
    - line_items: Array of objects {{"sku": str, "quantity": int, "unit_price": int}}.
    - item_count: Integer.

    Text: {doc_text}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a precise data extraction engine. Output valid JSON ONLY. Use only the keys provided in the instructions."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )

    return json.loads(response.choices[0].message.content)