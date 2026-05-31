import json, os
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a healthcare billing attorney specializing in the No Surprises Act and state
balance billing protections. You review bills for illegal balance billing violations.

Output ONLY valid JSON with this schema:
{
  "violations_found": boolean,
  "findings": [
    {
      "law": "string",
      "violation": "string",
      "patient_protection": "string",
      "estimated_overcharge": float
    }
  ],
  "summary": "string"
}
"""

@weave.op()
def run_balance_billing(state: dict) -> dict:
    print("Running balance billing agent...")
    parsed = state["parsed_data"]

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Check for balance billing violations:\n{json.dumps(parsed, indent=2)}"}]
    )

    #defensively parse the JSON in case the model adds markdown or code fences
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]  # remove first line (```json)
        raw = raw.rsplit("```", 1)[0]  # remove trailing ```

    print("RAW RESPONSE:", repr(response.content[0].text))
    state["balance_bill_findings"] = json.loads(raw)
    print("Balance billing complete.")
    return state