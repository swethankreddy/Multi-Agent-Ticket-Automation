from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

from agents import (
    AuditorAgent,
    IngestorAgent,
    ResponderAgent,
    RoutingAdvisorAgent,
    TriageAgent,
)
from vectors import VectorStore, load_chunks


def ensure_dirs(*paths: Path) -> None:
    """Create directories if they do not exist."""
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def _load_metadata(data_dir: Path) -> List[dict]:
    meta_path = data_dir / "metadata.json"
    if not meta_path.exists():
        return []
    with meta_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _docs_changed(docs_dir: Path, data_dir: Path) -> bool:
    """Return True when SOP files changed or metadata is missing."""
    metadata = _load_metadata(data_dir)
    if not metadata:
        return True

    recorded = {
        Path(item["source_path"]).resolve(): item.get("source_mtime", 0)
        for item in metadata
        if item.get("source_path")
    }
    doc_paths = sorted(docs_dir.glob("*.txt"))
    if len(doc_paths) != len(recorded):
        return True

    for doc in doc_paths:
        resolved = doc.resolve()
        recorded_mtime = recorded.get(resolved)
        if recorded_mtime is None:
            return True
        # tolerate tiny FS drift
        if abs(recorded_mtime - doc.stat().st_mtime) > 1e-6:
            return True
    return False


def load_tickets(path: Path) -> list:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def generate_ticket_id(ticket: dict, triage: dict, sequence: int) -> str:
    """
    Generate a special, unique ticket ID based on category, priority, and sequence.
    
    Format: {CATEGORY_PREFIX}-{PRIORITY_CODE}-{SEQUENCE}-{TIMESTAMP_SUFFIX}
    Example: BILL-M-001-20251120, TECH-H-002-20251120
    """
    category_map = {
        "billing": "BILL",
        "technical": "TECH",
        "moderation": "MOD",
        "account": "ACC",
        "other": "OTH",
    }
    priority_map = {"high": "H", "medium": "M", "low": "L"}
    
    category_code = category_map.get(triage.get("category", "other"), "OTH")
    priority_code = priority_map.get(triage.get("priority", "low"), "L")
    sequence_str = f"{sequence:03d}"
    date_suffix = datetime.now().strftime("%Y%m%d")
    
    return f"{category_code}-{priority_code}-{sequence_str}-{date_suffix}"


def run_pipeline(
    root: Path | None = None,
    tickets_path: Path | None = None,
    docs_dir: Path | None = None,
    data_dir: Path | None = None,
    results_dir: Path | None = None,
) -> Tuple[list, Path]:
    """
    Execute the multi-agent workflow end-to-end.

    Returns the run outputs and the path where they were persisted.
    """
    root = root or Path(__file__).parent
    docs_dir = docs_dir or root / "sample_docs"
    data_dir = data_dir or root / "data"
    results_dir = results_dir or root / "results"
    tickets_path = tickets_path or root / "sample_tickets.json"

    ensure_dirs(docs_dir, data_dir, results_dir)

    ingestor = IngestorAgent(docs_dir=docs_dir, data_dir=data_dir)
    refresh_docs = _docs_changed(docs_dir, data_dir)
    if refresh_docs:
        ingest_result = ingestor.run()
        chunks = ingest_result.data["chunks"]
    else:
        chunks = load_chunks(data_dir)

    vector_store = VectorStore(
        chunks,
        data_dir=data_dir,
        reuse_index=not refresh_docs,
    )
    triage_agent = TriageAgent()
    responder = ResponderAgent(vector_store)
    auditor = AuditorAgent()
    router = RoutingAdvisorAgent()

    tickets = load_tickets(tickets_path)
    run_outputs: List[dict] = []

    for idx, ticket in enumerate(tickets, start=1):
        cleaned_body = ingestor.clean_ticket_text(ticket["body"])
        triage = triage_agent.assess(ticket)
        
        # Generate special ticket ID based on category, priority, and sequence
        special_id = generate_ticket_id(ticket, triage, idx)
        
        # Update triage result to use special_id
        triage["ticket_id"] = special_id
        
        # Preserve original ID but add special_id
        ticket_with_id = ticket.copy()
        ticket_with_id["special_id"] = special_id
        if "id" not in ticket_with_id:
            ticket_with_id["id"] = special_id
        
        ticket_result = {
            "ticket": ticket_with_id,
            "cleaned_body": cleaned_body,
            "triage": triage,
            "resolution": None,
        }

        if triage["route"] == "auto":
            responder_output = responder.respond(ticket_with_id, cleaned_body)
            audit = auditor.review(responder_output)
            handoff = None
            ticket_result["resolution"] = {
                "responder": responder_output,
                "auditor": audit,
                "status": "auto_send" if audit["pass"] else "needs_human",
                "handoff": handoff,
            }
            if not audit["pass"]:
                # When automation is blocked, compute a structured human handoff.
                ticket_result["resolution"]["handoff"] = router.assign(triage, audit)
        else:
            handoff = router.assign(triage, None)
            ticket_result["resolution"] = {
                "status": "needs_human",
                "reason": "manual route",
                "handoff": handoff,
            }

        run_outputs.append(ticket_result)

    results_path = results_dir / "run_results.json"
    with results_path.open("w", encoding="utf-8") as f:
        json.dump(run_outputs, f, indent=2)

    return run_outputs, results_path


