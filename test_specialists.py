import weave
import json
from concurrent.futures import ThreadPoolExecutor
from state import create_initial_state
from agents.intake import run_intake_agent
from agents.code_verifier import run_code_verifier
from agents.plan_compliance import run_plan_compliance
from agents.balance_billing import run_balance_billing

weave.init("medical-bill-dispute")

with open("sample_docs/sample_eob.txt", "r") as f:
    eob_text = f.read()

state = create_initial_state(eob_text=eob_text, bill_text=eob_text)
state = run_intake_agent(state)

# Run three specialist agents in parallel
with ThreadPoolExecutor(max_workers=3) as executor:
    futures = [
        executor.submit(run_code_verifier, state),
        executor.submit(run_plan_compliance, state),
        executor.submit(run_balance_billing, state),
    ]
    results = [f.result() for f in futures]

# Merge all findings back into state
for result in results:
    state.update({k: v for k, v in result.items() if v is not None})

print("\n=== CODE FINDINGS ===")
print(json.dumps(state["code_findings"], indent=2))
print("\n=== COMPLIANCE FINDINGS ===")
print(json.dumps(state["compliance_findings"], indent=2))
print("\n=== BALANCE BILLING FINDINGS ===")
print(json.dumps(state["balance_bill_findings"], indent=2))