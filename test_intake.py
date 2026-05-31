import weave
import json
from state import create_initial_state
from agents.intake import run_intake_agent

weave.init("medical-bill-dispute")

with open("sample_docs/sample_eob_real.txt", "r") as f:
    eob_text = f.read()

with open("sample_docs/sample_cms1500_real.txt", "r") as f:
    bill_text = f.read()

state = create_initial_state(eob_text=eob_text, bill_text=bill_text)
result = run_intake_agent(state)

print("\n=== PARSED OUTPUT ===")
print(json.dumps(result["parsed_data"], indent=2))