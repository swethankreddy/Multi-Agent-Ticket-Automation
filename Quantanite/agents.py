from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from utils_llm import call_local_model


@dataclass
class AgentResult:
    status: str
    data: Dict


class IngestorAgent:
    """Reads SOP docs, cleans content, and prepares structured chunks for RAG."""

    EMAIL_PATTERN = re.compile(r"[\\w\\.-]+@[\\w\\.-]+", re.IGNORECASE)
    NUMBER_PATTERN = re.compile(r"\\b\\d{10,}\\b")

    def __init__(
        self,
        docs_dir: str | Path = "sample_docs",
        data_dir: str | Path = "data",
        chunk_char_limit: int = 420,
    ) -> None:
        self.docs_dir = Path(docs_dir)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_char_limit = chunk_char_limit

    def run(self) -> AgentResult:
        chunks: List[Dict] = []
        metadata: List[Dict] = []
        for doc_path in sorted(self.docs_dir.glob("*.txt")):
            doc_title = doc_path.stem
            text = doc_path.read_text(encoding="utf-8")
            clean_text = self._remove_pii(text)
            doc_chunks = self._chunk_text(clean_text, doc_title)
            stat = doc_path.stat()
            chunks.extend(doc_chunks)
            metadata.append(
                {
                    "title": doc_title,
                    "source_path": str(doc_path.resolve()),
                    "source_mtime": stat.st_mtime,
                    "chunk_count": len(doc_chunks),
                    "refreshed_at": datetime.utcnow().isoformat(),
                }
            )

        self._write_json(self.data_dir / "chunks.json", chunks)
        self._write_json(self.data_dir / "metadata.json", metadata)

        return AgentResult(status="success", data={"chunks": chunks, "metadata": metadata})

    def clean_ticket_text(self, text: str) -> str:
        return self._remove_pii(text)

    def _remove_pii(self, text: str) -> str:
        without_email = self.EMAIL_PATTERN.sub("[REDACTED]", text)
        without_numbers = self.NUMBER_PATTERN.sub("[REDACTED]", without_email)
        return without_numbers.strip()

    def _chunk_text(self, text: str, title: str) -> List[Dict]:
        paragraphs = [p.strip() for p in re.split(r"\\n\\s*\\n", text) if p.strip()]
        chunks: List[Dict] = []
        chunk_idx = 1
        for para in paragraphs:
            while len(para) > self.chunk_char_limit:
                chunk_text = para[: self.chunk_char_limit].rsplit(" ", 1)[0]
                chunks.append(
                    {
                        "chunk_id": f"{title}_{chunk_idx}",
                        "doc_title": title,
                        "page": chunk_idx,
                        "text": chunk_text.strip(),
                    }
                )
                para = para[len(chunk_text) :].strip()
                chunk_idx += 1
            if para:
                chunks.append(
                    {
                        "chunk_id": f"{title}_{chunk_idx}",
                        "doc_title": title,
                        "page": chunk_idx,
                        "text": para.strip(),
                    }
                )
                chunk_idx += 1
        return chunks

    def _write_json(self, path: Path, payload: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


class TriageAgent:
    """Keyword based classifier for routing tickets."""

    CATEGORY_KEYWORDS = {
        "billing": ["refund", "invoice", "charged", "billing", "payment"],
        "technical": ["outage", "error", "fail", "bug", "timeout", "api"],
        "moderation": ["abuse", "spam", "tos", "policy", "harassment"],
        "account": ["login", "account", "password", "contact change"],
    }
    HIGH_PRIORITY = {"urgent", "critical", "outage", "cannot", "immediately", "downtime"}

    def assess(self, ticket: Dict) -> Dict:
        body = f"{ticket.get('subject', '')}\\n{ticket.get('body', '')}".lower()
        category = self._classify(body)
        priority = self._priority(body)
        route = self._route(category, priority)
        ticket_id = ticket.get("special_id") or ticket.get("id", "UNKNOWN")
        return {
            "ticket_id": ticket_id,
            "category": category,
            "priority": priority,
            "route": route,
        }

    def _classify(self, text: str) -> str:
        for category, keywords in self.CATEGORY_KEYWORDS.items():
            if any(keyword in text for keyword in keywords):
                return category
        return "other"

    def _priority(self, text: str) -> str:
        if any(word in text for word in self.HIGH_PRIORITY):
            return "high"
        if "please" in text or "this week" in text:
            return "medium"
        return "low"

    def _route(self, category: str, priority: str) -> str:
        """
        Decide whether a ticket is safe for automation.

        More aggressive automation policy:
        - Billing: auto for all priorities (auditor still gates unsafe drafts).
        - Account: auto for low and medium priority.
        - Technical: auto for low priority (non-urgent incidents).
        - Moderation / other: always human.
        """
        if category == "billing":
            return "auto"
        if category == "account" and priority in {"low", "medium"}:
            return "auto"
        if category == "technical" and priority == "low":
            return "auto"
        return "human"


class ResponderAgent:
    """RAG + local LLM responder."""

    SYSTEM_PROMPT = (
        "You are Quantanite Assistant — use ONLY provided context. No hallucination. "
        "Cite sources. If missing, reply 'Escalate to human'. Keep reply 2–6 sentences. "
        "End with one next action."
    )

    def __init__(self, vector_store, top_k: int = 3) -> None:
        self.vector_store = vector_store
        self.top_k = top_k

    def respond(self, ticket: Dict, cleaned_body: str) -> Dict:
        retrieved = self.vector_store.search(cleaned_body, top_k=self.top_k)
        context_blocks = [
            f"[CTX: {item['doc_title']} — page {item['page']}]\\n{item['text']}"
            for item in retrieved
        ]
        context_text = "\\n\\n".join(context_blocks) or "No context."
        prompt = (
            f"{self.SYSTEM_PROMPT}\\n\\n"
            f"Ticket:\\nSubject: {ticket.get('subject')}\\n"
            f"Body: {cleaned_body}\\n\\n"
            f"Context:\\n{context_text}\\n\\nDraft the reply now:"
        )
        fallback_text = " ".join(item["text"] for item in retrieved) or "Escalate to human."
        llm_output = call_local_model(prompt, fallback_text=fallback_text)
        trimmed_text = self._enforce_sentence_limit(llm_output["text"])
        citations = [
            f"{item['doc_title']} p.{item['page']}" for item in retrieved
        ] or ["Escalate to human"]
        confidence = 0.82 if llm_output["source"] == "local_llm" else 0.55
        ticket_id = ticket.get("special_id") or ticket.get("id", "UNKNOWN")
        return {
            "ticket_id": ticket_id,
            "draft": trimmed_text,
            "citations": citations,
            "confidence": confidence,
            "llm_source": llm_output["source"],
        }

    def _enforce_sentence_limit(self, text: str, max_sentences: int = 6) -> str:
        """
        Clip overly long drafts so the auditor does not auto-fail them.
        Keeps at most `max_sentences`, ensuring one contains the next action.
        """
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if len(sentences) <= max_sentences:
            return text.strip()

        trimmed = sentences[: max_sentences - 1]
        remainder = sentences[max_sentences - 1 :]
        next_action_sentence = next(
            (s for s in remainder if "next action" in s.lower()), remainder[0]
        )
        trimmed.append(next_action_sentence)
        final_text = " ".join(trimmed).strip()
        if final_text and final_text[-1] not in ".!?":
            final_text += "."
        return final_text


class AuditorAgent:
    """Simple safety checker for PII, unsafe terms, and tone length."""

    PII_PATTERN = re.compile(r"[\\w\\.-]+@[\\w\\.-]+|\\b\\d{10,}\\b")
    UNSAFE_WORDS = {"kill", "hate", "lawsuit", "breach"}

    def review(self, draft: Dict) -> Dict:
        text = draft["draft"]
        issues: List[str] = []
        if self.PII_PATTERN.search(text):
            issues.append("Possible PII detected.")
        if any(word in text.lower() for word in self.UNSAFE_WORDS):
            issues.append("Unsafe wording present.")
        sentences = re.split(r"[.!?]+", text)
        if len([s for s in sentences if s.strip()]) > 6:
            issues.append("Tone too long (>6 sentences).")
        passed = len(issues) == 0
        return {"pass": passed, "issues": issues or ["Clean"]}


class RoutingAdvisorAgent:
    """
    Suggests which human queue or role should handle tickets that are not auto-sent.

    This makes escalations more structured instead of a single generic "needs_human" bucket.
    """

    QUEUE_BY_CATEGORY = {
        "billing": "billing-specialist-queue",
        "technical": "oncall-engineering-queue",
        "moderation": "trust-and-safety-queue",
        "account": "account-management-queue",
        "other": "general-support-queue",
    }

    def assign(self, triage: Dict, audit: Dict | None) -> Dict:
        """
        Map ticket to a dedicated human owner / queue.

        - Groups by triage category (billing, technical, etc.).
        - Preserves priority so humans can sort work.
        - Distinguishes why it reached humans (manual route vs. auditor block).
        """
        category = triage.get("category", "other")
        priority = triage.get("priority", "low")
        base_queue = self.QUEUE_BY_CATEGORY.get(category, "general-support-queue")

        if audit is None:
            reason = "manual_route"
        elif audit.get("pass", False):
            reason = "policy_decision"
        else:
            reason = "auditor_block"

        return {
            "queue": base_queue,
            "priority": priority,
            "reason": reason,
        }

