import json, os
from urllib import response
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a medical billing coding specialist. You review CPT codes and diagnosis codes
for upcoding, unbundling, and mismatches.

Output ONLY valid JSON with this schema:
{
  "errors_found": boolean,
  "findings": [
    {
      "cpt_code": "string",
      "issue": "string",
      "correct_code": "string or null",
      "estimated_overcharge": float
    }
  ],
  "summary": "string"
}
"""

@weave.op()
def run_code_verifier(state: dict) -> dict:
    print("Running code verifier agent...")
    parsed = state["parsed_data"]

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Review these procedures for coding errors:\n{json.dumps(parsed, indent=2)}"}]
    )

    #defensively parse the JSON in case the model adds markdown or code fences
    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]  # remove first line (```json)
        raw = raw.rsplit("```", 1)[0]  # remove trailing ```

    state["code_findings"] = json.loads(raw)
    print("Code verifier complete.")
    return state