import json, os, base64
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

INTAKE_SYSTEM_PROMPT = """
You are a medical billing intake specialist. Your job is to parse an
Explanation of Benefits (EOB) and/or an itemized medical bill — provided
as either text or an image — and output a single structured JSON object.

Your output must be ONLY valid JSON — no explanation, no markdown, no code fences.

The JSON must follow this exact schema:
{
  "patient_name": "string or UNKNOWN if not visible",
  "date_of_service": "string or UNKNOWN if not visible",
  "provider_name": "string or UNKNOWN if not visible",
  "procedures": [
    {
      "cpt_code": "string or UNKNOWN if not visible",
      "description": "string",
      "billed_amount": float,
      "diagnosis_codes": ["string or UNKNOWN if not visible"]
    }
  ],
  "total_billed": float,
  "insurance_paid": float,
  "patient_responsibility_per_eob": float,
  "patient_actually_billed": float,
  "insurance_plan_type": "string or UNKNOWN if not visible",
  "in_network": true or false or null if unknown
}

If a field is redacted or not visible in the document, use "UNKNOWN" for strings,
0.0 for floats, and null for booleans. Never hallucinate values.
"""

def encode_image(image_path: str) -> tuple[str, str]:
    """
    Reads an image file and returns (base64_string, media_type).
    Supports jpg, jpeg, png, gif, webp.
    """
    ext = image_path.lower().split(".")[-1]
    media_type_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "gif": "image/gif",
        "webp": "image/webp"
    }
    media_type = media_type_map.get(ext, "image/jpeg")

    with open(image_path, "rb") as f:
        encoded = base64.standard_b64encode(f.read()).decode("utf-8")

    return encoded, media_type

@weave.op()
def run_intake_agent(state: dict) -> dict:
    """
    Accepts either:
    - state["eob_raw"] as a text string, or
    - state["eob_image_path"] as a path to an image file
    Writes structured parsed_data back into state.
    """
    print("Running intake agent...")

    # Build the user message content depending on input type
    if state.get("eob_image_path"):
        image_path = state["eob_image_path"]
        encoded, media_type = encode_image(image_path)

        content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": encoded
                }
            },
            {
                "type": "text",
                "text": "Parse this EOB document and return structured JSON."
            }
        ]
    else:
        # Fall back to text input
        content = f"""
        Please parse these two documents and reconcile them into a single structured JSON object.

        === EXPLANATION OF BENEFITS (EOB) ===
        {state['eob_raw']}

        === ITEMIZED BILL / CMS-1500 ===
        {state['bill_raw']}
        """

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=INTAKE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}]
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    state["parsed_data"] = json.loads(raw)
    print("Intake agent complete.")
    return state