import json, os
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a health insurance plan compliance specialist. You verify whether the insurer
correctly calculated the patient's financial responsibility based on EOB data.

Output ONLY valid JSON with this schema:
{
  "errors_found": boolean,
  "findings": [
    {
      "issue": "string",
      "eob_amount": float,
      "correct_amount": float,
      "estimated_overcharge": float
    }
  ],
  "summary": "string"
}
"""

@weave.op()
def run_plan_compliance(state: dict) -> dict:
    print("Running plan compliance agent...")
    parsed = state["parsed_data"]

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Verify patient financial responsibility:\n{json.dumps(parsed, indent=2)}"}]
    )

    #defensively parse the JSON in case the model adds markdown or code fences
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]  # remove first line (```json)
        raw = raw.rsplit("```", 1)[0]  # remove trailing ```
    state["compliance_findings"] = json.loads(raw)
    print("Plan compliance complete.")
    return state