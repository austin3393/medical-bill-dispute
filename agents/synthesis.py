import json, os
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a medical billing dispute strategist. You receive findings from three specialist
agents — a coding expert, a plan compliance expert, and a balance billing legal expert —
and your job is to:

1. Deduplicate overlapping findings across agents
2. Reconcile any contradictions (e.g. negative overcharge estimates)
3. Produce a single prioritized list of dispute points ranked by estimated dollar recovery
4. Calculate the total estimated patient recovery

Output ONLY valid JSON with this schema:
{
  "dispute_points": [
    {
      "priority": integer,
      "category": "string (e.g. Balance Billing, CPT Coding Error, Plan Compliance)",
      "description": "string",
      "legal_basis": "string or null",
      "estimated_recovery": float
    }
  ],
  "total_estimated_recovery": float,
  "recommended_payment": float,
  "synthesis_notes": "string"
}
"""

@weave.op()
def run_synthesis(state: dict) -> dict:
    print("Running synthesis agent...")

    all_findings = {
        "code_findings": state["code_findings"],
        "compliance_findings": state["compliance_findings"],
        "balance_bill_findings": state["balance_bill_findings"]
    }

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Synthesize these findings into a prioritized dispute strategy:\n{json.dumps(all_findings, indent=2)}"}]
    )

    raw = response.content[0].text.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    state["synthesis"] = json.loads(raw)
    print("Synthesis complete.")
    return state
