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

    prompt = f"""
    Extract invoice data from the text. Return a JSON object with EXACTLY these keys:
    vendor, currency, total_amount, invoice_date, due_in_days, is_paid, priority, contact_email, line_items, item_count.
    
    CRITICAL CLASSIFICATION RULES:
    - priority: You must classify this based on due_in_days.
      - If due_in_days < 7, priority = "urgent".
      - If due_in_days >= 7 and < 20, priority = "high".
      - If due_in_days >= 20 and < 40, priority = "normal".
      - If due_in_days >= 40, priority = "low".
    - currency: MUST be uppercase ISO 4217 (e.g., USD, INR).
    - total_amount: Integer (no symbols/commas).
    - invoice_date: YYYY-MM-DD.
    - contact_email: Lowercase.
    - is_paid: Boolean.
    - line_items: Array of {{"sku": str, "quantity": int, "unit_price": int}}.

    Text: {doc_text}
    """

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": "You are a rigid data extractor. Follow classification rules exactly."},
            {"role": "user", "content": prompt}
        ],
        response_format={"type": "json_object"}
    )

    data = json.loads(response.choices[0].message.content)
    
    # Force normalization
    data["currency"] = str(data.get("currency", "")).upper()
    data["contact_email"] = str(data.get("contact_email", "")).lower()
    data["priority"] = str(data.get("priority", "normal")).lower()
    
    return data