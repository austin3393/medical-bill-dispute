import weave
import json
from concurrent.futures import ThreadPoolExecutor
from state import create_initial_state
from agents.intake import run_intake_agent
from agents.code_verifier import run_code_verifier
from agents.plan_compliance import run_plan_compliance
from agents.balance_billing import run_balance_billing
from agents.synthesis import run_synthesis
from agents.dispute_drafter import run_dispute_drafter

weave.init("medical-bill-dispute")

def run_pipeline(eob_text: str, bill_text: str) -> dict:
    # Initialize shared state
    state = create_initial_state(eob_text=eob_text, bill_text=bill_text)

    # Stage 1: Intake
    state = run_intake_agent(state)

    # Stage 2: Parallel specialist agents
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(run_code_verifier, state),
            executor.submit(run_plan_compliance, state),
            executor.submit(run_balance_billing, state),
        ]
        results = [f.result() for f in futures]

    for result in results:
        state.update({k: v for k, v in result.items() if v is not None})

    # Stage 3: Synthesis
    state = run_synthesis(state)

    # Stage 4: Dispute letter
    state = run_dispute_drafter(state)

    return state

if __name__ == "__main__":
    with open("sample_docs/sample_eob.txt", "r") as f:
        eob_text = f.read()

    final_state = run_pipeline(eob_text=eob_text, bill_text=eob_text)

    print("\n" + "="*60)
    print("DISPUTE POINTS (PRIORITIZED)")
    print("="*60)
    for point in final_state["synthesis"]["dispute_points"]:
        print(f"\n#{point['priority']} — {point['category']}")
        print(f"  Recovery: ${point['estimated_recovery']:,.2f}")
        print(f"  {point['description'][:120]}...")

    print(f"\nTOTAL ESTIMATED RECOVERY: ${final_state['synthesis']['total_estimated_recovery']:,.2f}")
    print(f"PATIENT SHOULD PAY: ${final_state['synthesis']['recommended_payment']:,.2f}")

    print("\n" + "="*60)
    print("DISPUTE LETTER")
    print("="*60)
    print(final_state["dispute_letter"])