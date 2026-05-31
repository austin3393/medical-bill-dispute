# graph.py
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from concurrent.futures import ThreadPoolExecutor

from agents.intake import run_intake_agent
from agents.code_verifier import run_code_verifier
from agents.plan_compliance import run_plan_compliance
from agents.balance_billing import run_balance_billing
from agents.synthesis import run_synthesis
from agents.dispute_drafter import run_dispute_drafter

# Define the state schema as a TypedDict
# LangGraph needs this to understand what flows between nodes
class BillDisputeState(TypedDict):
    eob_raw: str
    bill_raw: str
    parsed_data: Optional[dict]
    code_findings: Optional[dict]
    compliance_findings: Optional[dict]
    balance_bill_findings: Optional[dict]
    synthesis: Optional[dict]
    dispute_letter: Optional[str]

# Wrap each agent to match LangGraph's expected signature
def intake_node(state: BillDisputeState) -> BillDisputeState:
    return run_intake_agent(dict(state))

def code_verifier_node(state: BillDisputeState) -> BillDisputeState:
    return run_code_verifier(dict(state))

def plan_compliance_node(state: BillDisputeState) -> BillDisputeState:
    return run_plan_compliance(dict(state))

def balance_billing_node(state: BillDisputeState) -> BillDisputeState:
    return run_balance_billing(dict(state))

def synthesis_node(state: BillDisputeState) -> BillDisputeState:
    return run_synthesis(dict(state))

def dispute_drafter_node(state: BillDisputeState) -> BillDisputeState:
    return run_dispute_drafter(dict(state))

# Build the graph
builder = StateGraph(BillDisputeState)

# Add all nodes
builder.add_node("intake", intake_node)
builder.add_node("code_verifier", code_verifier_node)
builder.add_node("plan_compliance", plan_compliance_node)
builder.add_node("balance_billing", balance_billing_node)
builder.add_node("synthesis", synthesis_node)
builder.add_node("dispute_drafter", dispute_drafter_node)

# Define edges (the flow)
builder.set_entry_point("intake")

# Intake fans out to three parallel specialists
builder.add_edge("intake", "code_verifier")
builder.add_edge("intake", "plan_compliance")
builder.add_edge("intake", "balance_billing")

# All three specialists flow into synthesis
builder.add_edge("code_verifier", "synthesis")
builder.add_edge("plan_compliance", "synthesis")
builder.add_edge("balance_billing", "synthesis")

# Synthesis into dispute drafter, then done
builder.add_edge("synthesis", "dispute_drafter")
builder.add_edge("dispute_drafter", END)

graph = builder.compile()