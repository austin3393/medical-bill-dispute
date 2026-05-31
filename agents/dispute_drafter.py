import json, os
import anthropic
import weave
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """
You are a healthcare billing attorney drafting a formal dispute letter on behalf of a patient.

Using the parsed bill data and prioritized dispute points provided, write a formal,
professional dispute letter that:

1. Opens with patient and claim identification
2. States the total disputed amount upfront
3. Addresses each dispute point in priority order with specific dollar amounts
4. Cites relevant laws and contract provisions where applicable
5. States exactly what action the provider must take and by when (30 days)
6. Closes with consequences if unresolved (regulatory complaints, legal action)

Write the full letter as plain text. Do not use JSON. Do not use markdown.
Use formal business letter format with today's date (March 15, 2026).
"""

@weave.op()
def run_dispute_drafter(state: dict) -> dict:
    print("Running dispute drafter agent...")

    context = {
        "patient_info": state["parsed_data"],
        "dispute_points": state["synthesis"]
    }

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=4096,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": f"Draft the dispute letter using this information:\n{json.dumps(context, indent=2)}"}]
    )

    state["dispute_letter"] = response.content[0].text.strip()
    print("Dispute drafter complete.")
    return state
