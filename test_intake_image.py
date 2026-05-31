import weave
import json
from state import create_initial_state
from agents.intake import run_intake_agent

weave.init("medical-bill-dispute")

# Point at the image instead of a text file
state = create_initial_state(eob_image_path="sample_docs/sample_eob.png")

result = run_intake_agent(state)

print("\n=== PARSED OUTPUT ===")
print(json.dumps(result["parsed_data"], indent=2))