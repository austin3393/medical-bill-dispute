import weave
import json
from weave import Evaluation
from state import create_initial_state
from agents.intake import run_intake_agent
from agents.code_verifier import run_code_verifier
from agents.plan_compliance import run_plan_compliance
from agents.balance_billing import run_balance_billing
from agents.synthesis import run_synthesis
from concurrent.futures import ThreadPoolExecutor

weave.init("medical-bill-dispute")

# ── Gold standard dataset ─────────────────────────────────────────────
dataset = [
    {
        "id": "case_001_knee_john",
        "eob_path": "sample_docs/sample_eob.txt",
        "bill_path": "sample_docs/sample_eob.txt",
        "gold": {
            "cpt_error_detected": True,
            "correct_cpt": "27446",
            "balance_billing_violation": True,
            "overcharge_amount": 2060.0,
            "patient_correct_responsibility": 340.0,
            "nsa_violation": True,
        }
    },
    {
        "id": "case_002_knee_mary",
        "eob_path": "sample_docs/sample_eob_real.txt",
        "bill_path": "sample_docs/sample_cms1500_real.txt",
        "gold": {
            "cpt_error_detected": True,
            "correct_cpt": "27446",
            "balance_billing_violation": True,
            "overcharge_amount": 2549.0,
            "patient_correct_responsibility": 651.0,
            "nsa_violation": True,
        }
    }
]

# ── Model: runs the full pipeline on one case ─────────────────────────
@weave.op()
def run_pipeline_for_eval(eob_path: str, bill_path: str) -> dict:
    with open(eob_path, "r") as f:
        eob_text = f.read()
    with open(bill_path, "r") as f:
        bill_text = f.read()

    state = create_initial_state(eob_text=eob_text, bill_text=bill_text)
    state = run_intake_agent(state)

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = [
            executor.submit(run_code_verifier, state),
            executor.submit(run_plan_compliance, state),
            executor.submit(run_balance_billing, state),
        ]
        results = [f.result() for f in futures]

    for result in results:
        state.update({k: v for k, v in result.items() if v is not None})

    state = run_synthesis(state)

    return {
        "code_findings": state["code_findings"],
        "balance_bill_findings": state["balance_bill_findings"],
        "synthesis": state["synthesis"]
    }

# ── Scoring functions ─────────────────────────────────────────────────
@weave.op()
def score_cpt_error_detected(output: dict, gold: dict) -> dict:
    """Did the code verifier catch a CPT error?"""
    errors_found = output["code_findings"].get("errors_found", False)
    expected = gold["cpt_error_detected"]
    return {
        "cpt_error_detected": errors_found == expected
    }

@weave.op()
def score_balance_billing(output: dict, gold: dict) -> dict:
    """Did the balance billing agent catch the violation?"""
    violations_found = output["balance_bill_findings"].get("violations_found", False)
    expected = gold["balance_billing_violation"]
    return {
        "balance_billing_detected": violations_found == expected
    }

@weave.op()
def score_overcharge_accuracy(output: dict, gold: dict) -> dict:
    """Is the estimated recovery within 10% of the gold standard?"""
    actual = output["synthesis"].get("total_estimated_recovery", 0.0)
    expected = gold["overcharge_amount"]
    tolerance = expected * 0.10
    accurate = abs(actual - expected) <= tolerance
    return {
        "overcharge_accurate": accurate,
        "estimated": actual,
        "expected": expected,
        "delta": round(abs(actual - expected), 2)
    }

@weave.op()
def score_correct_responsibility(output: dict, gold: dict) -> dict:
    """Did the synthesis agent recommend the correct patient payment amount?"""
    recommended = output["synthesis"].get("recommended_payment", 0.0)
    expected = gold["patient_correct_responsibility"]
    tolerance = expected * 0.10
    accurate = abs(recommended - expected) <= tolerance
    return {
        "responsibility_accurate": accurate,
        "recommended": recommended,
        "expected": expected
    }

@weave.op()
def score_balance_billing_recovery(output: dict, gold: dict) -> dict:
    """
    Scores specifically on the balance billing overcharge amount,
    separate from total recovery across all coding errors.
    """
    # Find the balance billing dispute point in synthesis output
    dispute_points = output["synthesis"].get("dispute_points", [])
    
    balance_billing_point = next(
        (p for p in dispute_points if p.get("category") == "Balance Billing"),
        None
    )
    
    if not balance_billing_point:
        return {
            "balance_billing_recovery_accurate": False,
            "estimated": 0.0,
            "expected": gold["overcharge_amount"],
            "delta": gold["overcharge_amount"]
        }
    
    estimated = balance_billing_point.get("estimated_recovery", 0.0)
    expected = gold["overcharge_amount"]
    tolerance = expected * 0.10
    accurate = abs(estimated - expected) <= tolerance

    return {
        "balance_billing_recovery_accurate": accurate,
        "estimated": estimated,
        "expected": expected,
        "delta": round(abs(estimated - expected), 2)
    }

def preprocess_input(example: dict) -> dict:
    """Unpacks the nested inputs dict so Weave can pass them to the pipeline."""
    return example["inputs"]

# ── Run the evaluation ────────────────────────────────────────────────
if __name__ == "__main__":
    # Column names match run_pipeline_for_eval arguments exactly
    examples = [
        {
            "eob_path": case["eob_path"],
            "bill_path": case["bill_path"],
            "gold": case["gold"]
        }
        for case in dataset
    ]

    evaluation = Evaluation(
        name="medical-bill-dispute-eval",
        dataset=examples,
        scorers=[
            score_cpt_error_detected,
            score_balance_billing,
            score_balance_billing_recovery,      # new
            score_overcharge_accuracy,
            score_correct_responsibility,
        ]
    )

    import asyncio
    asyncio.run(evaluation.evaluate(run_pipeline_for_eval))