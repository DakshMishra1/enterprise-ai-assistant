import json
import re
import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, model_validator

from enterprise_ai.models import Answer, Hit, SQLResult
from enterprise_ai.rag import RAG, ProviderError, abstention, sensitive_question
from enterprise_ai.retrieval import Retriever
from enterprise_ai.sql_tool import SQLTool, SQLToolError

# A small named tool catalog bounds the query space. No LLM-generated SQL or shell execution.
QUERIES = {
    "open_tickets": "SELECT d.name AS department, COUNT(*) AS open_tickets FROM tickets t "
    "JOIN departments d ON d.id=t.department_id WHERE t.status='open' "
    "GROUP BY d.name ORDER BY d.name",
    "ticket_priority": "SELECT priority, COUNT(*) AS tickets FROM tickets "
    "GROUP BY priority ORDER BY priority",
    "response_times": "SELECT d.name AS department, ROUND(AVG(t.first_response_minutes),2) "
    "AS average_response_minutes FROM tickets t JOIN departments d "
    "ON d.id=t.department_id GROUP BY d.name ORDER BY d.name",
    "inventory": "SELECT sku, name, available, reserved, reorder_threshold "
    "FROM inventory ORDER BY sku",
    "low_stock": "SELECT sku, name, available, reorder_threshold FROM inventory "
    "WHERE available < reorder_threshold ORDER BY sku",
    "incidents": "SELECT service, severity, status, duration_minutes FROM incidents ORDER BY id",
}


class ToolPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    route: Literal["documents", "sql", "both", "abstain"]
    query_name: (
        Literal[
            "open_tickets",
            "ticket_priority",
            "response_times",
            "inventory",
            "low_stock",
            "incidents",
        ]
        | None
    ) = None
    document_question: str = Field(min_length=1, max_length=4000)

    @model_validator(mode="after")
    def consistent_tools(self):
        if (self.route in {"sql", "both"}) != (self.query_name is not None):
            raise ValueError(
                "SQL routes require exactly one approved report; other routes forbid it."
            )
        return self


class State(TypedDict, total=False):
    question: str
    method: str
    top_k: int
    plan: ToolPlan
    hits: list[Hit]
    sql: SQLResult | None
    errors: list[str]
    answer: Answer
    calls: int
    deadline: float
    routing_source: str


REPORTS = {
    "open_tickets": "Count unresolved tickets grouped by department, entire snapshot.",
    "ticket_priority": "Count ALL tickets grouped by priority, all statuses, entire snapshot.",
    "response_times": "Average actual first human response minutes grouped by department.",
    "inventory": "All product stock levels, including available and reserved units.",
    "low_stock": "Stock items whose available quantity is below their recorded reorder threshold.",
    "incidents": "List recorded service incidents with severity, status, and duration.",
}


def route_question(question: str) -> ToolPlan:
    q = question.lower()
    if sensitive_question(q):
        return ToolPlan(route="abstain", document_question=question)
    # Catalog analytics operate on the entire fictional snapshot, with no arbitrary filters.
    # Reject time/person filters rather than silently returning an unrelated aggregate.
    if re.search(r"\b(20\d{2}|yesterday|today|last month|last week|assigned to)\b", q):
        return ToolPlan(route="documents", document_question=question)
    name = None
    if re.search(r"\b(open|unresolved)\b.*\btickets?\b", q):
        name = "open_tickets"
    elif "ticket" in q and "priority" in q and not any(w in q for w in ["closed", "resolved"]):
        name = "ticket_priority"
    elif "response" in q and any(w in q for w in ["average", "mean", "actual"]):
        name = "response_times"
    elif any(w in q for w in ["stock", "inventory", "on hand"]):
        name = "low_stock" if any(w in q for w in ["low", "below", "reorder"]) else "inventory"
    elif "incident" in q and any(w in q for w in ["list", "recorded", "current", "duration"]):
        name = "incidents"
    policy = any(w in q for w in ["policy", "procedure", "handbook", "according to", "threshold"])
    route = "both" if name and policy else "sql" if name else "documents"
    document_question = question
    if route == "both":
        parts = re.split(
            r"\band\s+(?=(?:what|which|how)\b)", question, maxsplit=1, flags=re.IGNORECASE
        )
        if len(parts) == 2:
            document_question = parts[1].strip()
    return ToolPlan(route=route, query_name=name, document_question=document_question)


class OperationsAgent:
    """Finite LangGraph workflow: plan -> tools (<=2) -> evidence synthesis -> end."""

    def __init__(self, retriever: Retriever, rag: RAG, sql_tool: SQLTool, router=None):
        self.retriever, self.rag, self.sql_tool = retriever, rag, sql_tool
        self.router = router
        graph = StateGraph(State)
        graph.add_node("route", self._route)
        graph.add_node("tools", self._tools)
        graph.add_node("synthesize", self._synthesize)
        graph.add_edge(START, "route")
        graph.add_edge("route", "tools")
        graph.add_edge("tools", "synthesize")
        graph.add_edge("synthesize", END)
        self.graph = graph.compile()

    def _route(self, state: State):
        question = state["question"]
        plan = route_question(question)
        source, errors = "deterministic", []
        # Disclosure requests never go to the model. Unsupported report filters cannot be added.
        restricted = re.search(
            r"\b(20\d{2}|yesterday|today|last month|last week|assigned to)\b", question.lower()
        )
        if self.router and plan.route != "abstain" and not restricted:
            try:
                plan = self.router.plan(question)
                source = "llm"
            except (ProviderError, ValueError):
                source = "fallback"
                errors.append("LLM routing unavailable or invalid; used deterministic routing.")
        return {"plan": plan, "routing_source": source, "calls": 0, "errors": errors}

    def _tools(self, state: State):
        plan = state["plan"]
        hits, result, errors, calls = [], None, list(state.get("errors", [])), 0
        if time.monotonic() > state["deadline"]:
            return {"errors": ["Workflow execution limit exceeded."]}
        if plan.route in {"sql", "both"} and plan.query_name:
            calls += 1
            try:
                result = self.sql_tool.execute(QUERIES[plan.query_name])
            except SQLToolError as exc:
                errors.append(str(exc))
        if plan.route in {"documents", "both"} and time.monotonic() <= state["deadline"]:
            calls += 1
            try:
                query = plan.document_question
                if plan.route == "both" and state["method"] == "bm25":
                    # Generic policy/question words otherwise rank synthetic cover pages.
                    focused = re.sub(
                        r"\b(?:what|which|how|is|are|the|a|an|policy|procedure|handbook)\b",
                        " ",
                        query,
                        flags=re.IGNORECASE,
                    )
                    query = " ".join(focused.split()) or query
                hits = self.retriever.search(query, state["method"], state["top_k"])
            except Exception:
                errors.append("Document retrieval unavailable.")
        if calls > 2:
            raise RuntimeError("Tool budget exceeded.")
        return {"hits": hits, "sql": result, "errors": errors, "calls": calls}

    def _synthesize(self, state: State):
        plan = state["plan"]
        if time.monotonic() > state["deadline"]:
            answer = abstention("Workflow execution limit exceeded.")
        elif plan.route == "abstain":
            answer = abstention("The request cannot be answered with the approved tools.")
        elif plan.route in {"documents", "both"}:
            answer = self.rag.answer(plan.document_question, state.get("hits", []))
        else:
            answer = abstention("No structured evidence was available.")
        result = state.get("sql")
        if result and result.rows and time.monotonic() <= state["deadline"]:
            # Render exact bounded SQL results rather than asking an LLM to rewrite numbers.
            table = [dict(zip(result.columns, row, strict=True)) for row in result.rows]
            sql_text = "Synthetic operations results:\n" + json.dumps(table, indent=2)
            if plan.route == "both" and answer.abstained:
                answer.warnings.append(
                    "Only structured data is available; the policy part is unanswered."
                )
            answer.answer = (answer.answer + "\n\n" if plan.route == "both" else "") + sql_text
            answer.abstained = False
            answer.sql = result
        answer.route = plan.route
        answer.routing_source = state["routing_source"]
        answer.tool_calls = state.get("calls", 0)
        if result and not result.rows:
            answer.sql = result
            answer.warnings.append("The query returned no rows; no conclusion was inferred.")
        answer.warnings.extend(state.get("errors", []))
        return {"answer": answer}

    def ask(self, question: str, method: str = "dense", top_k: int = 5) -> Answer:
        return self.graph.invoke(
            {
                "question": question,
                "method": method,
                "top_k": top_k,
                "deadline": time.monotonic() + 120,
            },
            config={"recursion_limit": 5},
        )["answer"]
