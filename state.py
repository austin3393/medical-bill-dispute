# state.py
# This dictionary grows as the pipeline runs.
# Each agent reads from it and writes its output back into it.

def create_initial_state(eob_text: str = None, bill_text: str = None, eob_image_path: str = None) -> dict:
    return {
        "eob_raw": eob_text,
        "bill_raw": bill_text,
        "eob_image_path": eob_image_path,   # new
        "parsed_data": None,
        "code_findings": None,
        "compliance_findings": None,
        "balance_bill_findings": None,
        "synthesis": None,
        "dispute_letter": None,
    }