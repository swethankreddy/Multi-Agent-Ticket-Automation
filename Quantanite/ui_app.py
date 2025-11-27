from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import List

import streamlit as st

from pipeline import run_pipeline


st.set_page_config(
    page_title="Quantanite Ticket Automation",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🎫"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
    }
    .queue-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .stExpander {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        margin-bottom: 0.5rem;
    }
    .ticket-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin-bottom: 1rem;
    }
    .queue-tag {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 15px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    .priority-high { background-color: #fee; color: #c33; }
    .priority-medium { background-color: #ffeaa7; color: #d63031; }
    .priority-low { background-color: #d5f4e6; color: #00b894; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-header">🎫 Quantanite Multi-Agent Ticket Automation</p>', unsafe_allow_html=True)
st.caption("Automated ticket routing, response generation, and intelligent queue assignment")

MODEL_PATH = os.getenv("LOCAL_LLM_MODEL_PATH", "")
st.sidebar.header("⚙️ Configuration")
st.sidebar.markdown("---")

model_input = st.sidebar.text_input(
    "🤖 Local LLM Model Path",
    value=MODEL_PATH,
    placeholder="/path/to/model.gguf",
    help="Leave blank to use deterministic fallback mode (no LLM required).",
)
if model_input and model_input != os.getenv("LOCAL_LLM_MODEL_PATH"):
    os.environ["LOCAL_LLM_MODEL_PATH"] = model_input
    st.sidebar.success("✅ Model path updated for this session.")
elif not model_input:
    st.sidebar.info("ℹ️ **Fallback Mode**: Using simulated responses (no LLM)")

st.sidebar.markdown("---")
st.sidebar.markdown("### 📚 About")
st.sidebar.markdown("""
This system processes support tickets through:
- **Ingestion** of SOP documents
- **Triage** classification
- **RAG + LLM** response generation
- **Safety auditing**
- **Queue routing** for escalations
""")

root_dir = Path(__file__).parent
results_store = root_dir / "results" / "run_results.json"

st.markdown("### 🤖 Agent Pipeline Overview")
st.markdown("Each ticket flows through these agents in sequence:")
col_ing, col_tri, col_rsp, col_aud, col_route = st.columns(5)
col_ing.success("**📥 Ingestor**\n\nCleans & chunks SOP documents for RAG retrieval")
col_tri.info("**🔍 Triage**\n\nClassifies category, priority, and routing decision")
col_rsp.warning("**✍️ Responder**\n\nRAG retrieval + LLM generation (or fallback)")
col_aud.error("**🛡️ Auditor**\n\nSafety checks: PII, tone, unsafe content")
col_route.success("**📋 Router**\n\nAssigns blocked tickets to team queues")

def _load_latest_results() -> List[dict]:
    if "latest_results" in st.session_state:
        return st.session_state["latest_results"]
    if results_store.exists():
        with results_store.open("r", encoding="utf-8") as f:
            st.session_state["latest_results"] = json.load(f)
            return st.session_state["latest_results"]
    return []


def _render_ticket(result: dict) -> None:
    ticket = result.get("ticket", {})
    triage = result.get("triage", {})
    resolution = result.get("resolution")
    
    if not resolution:
        st.warning("⚠️ No resolution data available for this ticket.")
        return
    
    status = resolution.get("status", "unknown")
    if status == "auto_send":
        status_badge = "🟢 **AUTO-SENT**"
        status_color = "success"
    else:
        status_badge = "🟠 **NEEDS HUMAN**"
        status_color = "warning"
    
    handoff = resolution.get("handoff")
    queue_info = ""
    if handoff:
        queue_info = f" → **{handoff['queue']}** ({handoff['priority']})"
    
    # Display special_id if available, otherwise use regular id
    display_id = ticket.get("special_id") or ticket.get("id", "UNKNOWN")
    id_badge = f"**{display_id}**" if ticket.get("special_id") else f"**{ticket.get('id', 'UNKNOWN')}**"

    with st.expander(
        f"{id_badge} · {ticket['subject']} · {status_badge}{queue_info}",
        expanded=False
    ):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**👤 Customer:** {ticket['customer']}")
            st.markdown(f"**📧 Channel:** {ticket['channel']}")
        with col2:
            priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(triage['priority'], "⚪")
            st.markdown(f"**{priority_emoji} Priority:** {triage['priority'].title()}")
            st.markdown(f"**🏷️ Category:** {triage['category'].title()}")

        st.divider()
        st.markdown("**📝 Original Ticket**")
        st.text_area("", ticket["body"], height=100, disabled=True, label_visibility="collapsed")

        _render_agent_timeline(triage, resolution)

        if resolution["status"] == "auto_send":
            responder = resolution["responder"]
            auditor = resolution["auditor"]
            st.divider()
            st.markdown("**✉️ Draft Reply**")
            st.info(responder["draft"])
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.caption(f"📚 **Citations:** {', '.join(responder['citations'])}")
            with col_b:
                llm_badge = "🤖 LLM" if responder['llm_source'] == "local_llm" else "⚙️ Fallback"
                st.caption(f"**Source:** {llm_badge}")
            with col_c:
                conf_color = "green" if responder['confidence'] > 0.7 else "orange"
                st.caption(f"**Confidence:** :{conf_color}[{responder['confidence']:.2f}]")
            
            st.divider()
            if auditor["pass"]:
                st.success("✅ **Auditor:** PASSED - Ready to send")
            else:
                st.error(f"❌ **Auditor:** FAILED - {', '.join(auditor['issues'])}")
        else:
            st.divider()
            reason = resolution.get("reason", "auditor block")
            if handoff:
                queue_icons = {
                    "billing-specialist-queue": "💳",
                    "oncall-engineering-queue": "⚙️",
                    "trust-and-safety-queue": "🛡️",
                    "account-management-queue": "👤",
                    "general-support-queue": "📞"
                }
                icon = queue_icons.get(handoff['queue'], "📋")
                queue_name = handoff['queue'].replace("-", " ").title()
                priority_emoji = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(handoff['priority'], "⚪")
                
                st.warning(
                    f"**🔄 Routed to Human Review**\n\n"
                    f"**{icon} Assigned Queue:** {queue_name}\n"
                    f"**{priority_emoji} Priority:** {handoff['priority'].title()}\n"
                    f"**📝 Reason:** {handoff['reason'].replace('_', ' ').title()}"
                )
            else:
                st.warning(f"**🔄 Routed to human** — {reason}")


def _render_agent_timeline(triage: dict, resolution: dict) -> None:
    """Visualize the hand-off across agents for the current ticket."""
    route = triage["route"]
    status = resolution["status"]
    
    st.markdown("**🔄 Agent Pipeline Flow**")
    cols = st.columns(5)
    
    stages = [
        ("📥 Ingestor", "done", "✅"),
        ("🔍 Triage", "done", "✅"),
        (
            "✍️ Responder",
            "done" if route == "auto" else "skipped",
            "✅" if route == "auto" else "⏭️",
        ),
        (
            "🛡️ Auditor",
            "done" if status == "auto_send" else ("blocked" if route == "auto" else "skipped"),
            "✅" if status == "auto_send" else ("⚠️" if route == "auto" else "⏭️"),
        ),
        (
            "📋 Router",
            status,
            "🚀" if status == "auto_send" else "🧑‍💼",
        ),
    ]

    for col, (label, stage_status, emoji) in zip(cols, stages):
        with col:
            st.markdown(f"**{label}**")
            status_text = stage_status.replace("_", " ").title()
            if stage_status == "done":
                st.success(emoji + " " + status_text)
            elif stage_status == "skipped":
                st.info(emoji + " " + status_text)
            elif stage_status == "blocked":
                st.error(emoji + " " + status_text)
            elif stage_status == "auto_send":
                st.success(emoji + " " + status_text)
            else:
                st.warning(emoji + " " + status_text)


st.divider()
st.markdown("### 🚀 Run Pipeline")
col_run, col_info = st.columns([1, 3])
with col_run:
    if st.button("▶️ Run Automation", type="primary", use_container_width=True):
        with st.spinner("🔄 Running multi-agent pipeline..."):
            outputs, results_path = run_pipeline(root=root_dir)
            st.session_state["latest_results"] = outputs
            st.success(f"✅ Pipeline completed! Processed {len(outputs)} tickets.")
            st.rerun()
with col_info:
    st.caption("💡 This will process all tickets in `sample_tickets.json` through the full agent pipeline.")

latest = _load_latest_results()
if latest:
    # Dashboard metrics
    total = len(latest)
    auto_count = sum(1 for r in latest if r.get("resolution") and r["resolution"].get("status") == "auto_send")
    human_count = total - auto_count
    auto_rate = (auto_count / total * 100) if total > 0 else 0
    
    # Category breakdown
    categories = Counter(r["triage"]["category"] for r in latest)
    priorities = Counter(r["triage"]["priority"] for r in latest)
    
    # Queue distribution
    queue_counts = Counter()
    for r in latest:
        resolution = r.get("resolution")
        if resolution:
            handoff = resolution.get("handoff")
            if handoff:
                queue_counts[handoff["queue"]] += 1
    
    st.divider()
    st.markdown("### 📊 Run Dashboard")
    
    # Key metrics
    metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
    with metric_col1:
        st.metric("Total Tickets", total)
    with metric_col2:
        st.metric("🟢 Auto-Sent", auto_count, f"{auto_rate:.1f}%")
    with metric_col3:
        st.metric("🟠 Needs Human", human_count, f"{100-auto_rate:.1f}%")
    with metric_col4:
        llm_count = sum(1 for r in latest 
                       if r.get("resolution") and r["resolution"].get("responder", {}).get("llm_source") == "local_llm")
        st.metric("🤖 LLM Generated", llm_count, f"{(llm_count/auto_count*100) if auto_count > 0 else 0:.1f}%")
    
    # Breakdown charts
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("**📈 Category Distribution**")
        if categories:
            cat_df = {"Category": list(categories.keys()), "Count": list(categories.values())}
            st.bar_chart(cat_df, x="Category", y="Count", use_container_width=True)
    
    with col_chart2:
        st.markdown("**⚡ Priority Distribution**")
        if priorities:
            pri_df = {"Priority": list(priorities.keys()), "Count": list(priorities.values())}
            st.bar_chart(pri_df, x="Priority", y="Count", use_container_width=True)
    
    # Queue assignment summary
    if queue_counts:
        st.markdown("**📋 Queue Assignments**")
        queue_cols = st.columns(min(len(queue_counts), 5))
        queue_icons = {
            "billing-specialist-queue": "💳",
            "oncall-engineering-queue": "⚙️",
            "trust-and-safety-queue": "🛡️",
            "account-management-queue": "👤",
            "general-support-queue": "📞"
        }
        for idx, (queue, count) in enumerate(queue_counts.most_common(5)):
            with queue_cols[idx % len(queue_cols)]:
                icon = queue_icons.get(queue, "📋")
                queue_name = queue.replace("-", " ").title()
                st.metric(f"{icon} {queue_name}", count)
    
    st.divider()
    
    # Filters
    st.markdown("### 🔍 Filter & Search")
    filter_col1, filter_col2, filter_col3, filter_col4 = st.columns(4)
    with filter_col1:
        status_filter = st.selectbox("📊 Status", ["All", "auto_send", "needs_human"], index=0)
    with filter_col2:
        category_filter = st.selectbox("🏷️ Category", ["All"] + sorted(set(r["triage"]["category"] for r in latest)), index=0)
    with filter_col3:
        all_queues = sorted(set(
            r["resolution"].get("handoff", {}).get("queue", "N/A") 
            for r in latest 
            if r.get("resolution") and r["resolution"].get("handoff")
        ))
        queue_filter = st.selectbox("📋 Queue", ["All"] + all_queues, index=0)
    with filter_col4:
        search_term = st.text_input("🔎 Search", placeholder="Search tickets...")
    
    # Filter results
    filtered = latest
    if status_filter != "All":
        filtered = [r for r in filtered if r.get("resolution") and r["resolution"].get("status") == status_filter]
    if category_filter != "All":
        filtered = [r for r in filtered if r.get("triage") and r["triage"].get("category") == category_filter]
    if queue_filter != "All":
        filtered = [r for r in filtered 
                    if r.get("resolution") and r["resolution"].get("handoff") and r["resolution"]["handoff"].get("queue") == queue_filter]
    if search_term:
        search_lower = search_term.lower().strip()
        if search_lower:
            filtered = [r for r in filtered 
                       if (r.get("ticket", {}).get("subject", "") or "").lower().find(search_lower) >= 0
                       or (r.get("ticket", {}).get("body", "") or "").lower().find(search_lower) >= 0
                       or (r.get("ticket", {}).get("customer", "") or "").lower().find(search_lower) >= 0
                       or (r.get("ticket", {}).get("id", "") or "").lower().find(search_lower) >= 0
                       or (r.get("ticket", {}).get("special_id", "") or "").lower().find(search_lower) >= 0
                       or (r.get("triage", {}).get("category", "") or "").lower().find(search_lower) >= 0]
    
    st.markdown(f"**Showing {len(filtered)} of {total} tickets**")
    st.divider()
    
    # Group by status
    st.markdown("### 🎫 Ticket Details")
    auto_tickets = [r for r in filtered if r.get("resolution") and r["resolution"].get("status") == "auto_send"]
    human_tickets = [r for r in filtered if r.get("resolution") and r["resolution"].get("status") == "needs_human"]
    
    if auto_tickets:
        st.markdown(f"#### 🟢 Auto-Sent Tickets ({len(auto_tickets)})")
        for ticket_result in auto_tickets:
            _render_ticket(ticket_result)
    
    if human_tickets:
        st.markdown(f"#### 🟠 Human Review Required ({len(human_tickets)})")
        for ticket_result in human_tickets:
            _render_ticket(ticket_result)
            
    if not filtered:
        st.info("No tickets match the current filters.")
else:
    st.divider()
    st.info("📭 No previous runs found. Click '▶️ Run Automation' to generate results.")

