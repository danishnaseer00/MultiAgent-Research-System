import json
import streamlit as st
import requests

st.set_page_config(page_title="Multi-Agent Research System", page_icon="", layout="wide")

API_BASE = "http://localhost:8000"

st.title("Multi-Agent Research System")
st.markdown("Enter a research topic — the system searches ArXiv/OpenAlex/Exa, writes a LaTeX paper, reviews it, and revises.")

with st.sidebar:
    st.header("Configuration")
    api_url = st.text_input("Backend URL", value=API_BASE)
    max_budget = st.number_input("Max Budget ($)", 0.01, 5.0, 0.50, 0.25)
    max_revisions = st.number_input("Max Revisions", 0, 10, 3)

    st.divider()
    if st.button("Check Backend Health"):
        try:
            r = requests.get(f"{api_url}/health", timeout=5)
            if r.ok:
                st.success(f"OK — model: {r.json().get('model', 'unknown')}")
            else:
                st.error(f"Status {r.status_code}")
        except requests.exceptions.ConnectionError:
            st.error(f"Cannot reach {api_url}")

    st.divider()
    st.markdown("**Pipeline:**")
    st.markdown("1. Planner — breaks topic into search queries")
    st.markdown("2. Searcher — gathers sources (ArXiv/OpenAlex/Exa)")
    st.markdown("3. Writer — produces LaTeX paper with citations")
    st.markdown("4. Reviewer — fact-checks & scores (0–100)")
    st.markdown("5. Loop — revisions if score < 80")

topic = st.text_input(
    "Research Topic",
    placeholder="e.g. LoRA fine-tuning for large language models",
    disabled=st.session_state.get("running", False),
)

run = st.button(
    "Run Research",
    type="primary",
    use_container_width=True,
    disabled=not topic or st.session_state.get("running", False),
)

if run and topic:
    for k in ["results", "error", "plan_queries", "found_sources"]:
        st.session_state.pop(k, None)
    st.session_state.running = True
    st.rerun()

if st.session_state.get("running"):
    status_box = st.status("Starting pipeline...", expanded=True)
    progress_text = status_box.empty()
    sources_container = st.container()
    review_container = st.container()

    try:
        resp = requests.post(
            f"{api_url}/research/run/stream",
            json={"topic": topic, "max_budget": max_budget, "max_revisions": max_revisions},
            stream=True,
            timeout=300,
        )

        for line in resp.iter_lines():
            if not line:
                continue
            decoded = line.decode("utf-8") if isinstance(line, bytes) else line
            if not decoded.startswith("data: "):
                continue

            payload = json.loads(decoded[6:])
            event_type = payload.pop("type", None)

            if event_type == "status":
                progress_text.markdown(f"**{payload['message']}**")

            elif event_type == "plan":
                st.session_state.plan_queries = payload.get("queries", [])

            elif event_type == "sources":
                st.session_state.found_sources = payload.get("sources", [])

            elif event_type == "review":
                st.session_state.latest_review = payload

            elif event_type == "complete":
                st.session_state.results = payload.get("result", {})
                status_box.update(label="Research complete!", state="complete", expanded=False)
                break

            elif event_type == "error":
                st.session_state.error = payload.get("message", "Unknown error")
                status_box.update(label="Pipeline failed", state="error")
                break

    except requests.exceptions.ConnectionError:
        st.session_state.error = f"Cannot reach {api_url}."
    except requests.exceptions.Timeout:
        st.session_state.error = "Request timed out after 5 minutes."
    except Exception as e:
        st.session_state.error = f"Unexpected error: {e}"

    st.session_state.running = False
    st.rerun()

if st.session_state.get("error"):
    st.error(st.session_state.error)
    if st.button("Clear"):
        st.session_state.error = None
        st.rerun()

queries = st.session_state.get("plan_queries", [])
if queries and not st.session_state.get("results"):
    with st.expander("Search Queries", expanded=True):
        for q in queries:
            st.code(q)

found = st.session_state.get("found_sources", [])
if found and not st.session_state.get("results"):
    with st.expander(f"Sources Found ({len(found)})", expanded=True):
        for i, src in enumerate(found, 1):
            st.markdown(f"**{i}. {src.get('title', 'Untitled')}**  ")
            st.markdown(f"_{', '.join(src.get('authors', []))}_  ")
            st.markdown(f"`{src.get('citation_key', '')}` — {src.get('source_type', '')}  ")
            st.markdown(f"[Link]({src.get('url', '')})")

if st.session_state.get("latest_review") and not st.session_state.get("results"):
    rv = st.session_state.latest_review
    score = rv.get("score", 0)
    color = "#22c55e" if score >= 80 else "#f97316" if score >= 50 else "#ef4444"
    st.markdown(f"### Review Score: <span style='color:{color}'>{score}/100</span>", unsafe_allow_html=True)

if st.session_state.get("results"):
    data = st.session_state.results
    st.divider()

    score = data.get("review_score", 0)
    status_val = data.get("status", "unknown")

    c1, c2, c3 = st.columns(3)
    color = "#22c55e" if score >= 80 else "#f97316" if score >= 50 else "#ef4444"
    c1.markdown(f"### Review Score")
    c1.markdown(f"<p style='font-size:2.5rem;font-weight:700;color:{color}'>{score}/100</p>", unsafe_allow_html=True)
    c2.markdown(f"### Status")
    icon = "✅" if status_val == "accepted" else "🔄" if status_val == "revising" else "❌"
    c2.markdown(f"<p style='font-size:2rem'>{icon} {status_val}</p>", unsafe_allow_html=True)
    c3.markdown(f"### Sources Found")
    c3.markdown(f"<p style='font-size:2rem;font-weight:600'>{len(data.get('sources', []))}</p>", unsafe_allow_html=True)

    feedback = data.get("review_feedback", "")
    if feedback:
        st.subheader("Review Feedback")
        st.info(feedback)

    latex = data.get("latex_content", "")
    if latex:
        st.subheader("Generated LaTeX Paper")
        st.code(latex, language="latex")

        dl, pdf = st.columns(2)
        tex_payload = {"latex": latex, "filename": "paper"}

        with dl:
            try:
                r = requests.post(f"{api_url}/research/download-latex", json=tex_payload, timeout=10)
                if r.ok:
                    st.download_button("Download .tex", r.content, "paper.tex", "text/plain", use_container_width=True)
            except Exception:
                st.download_button("Download .tex (inline)", latex, "paper.tex", "text/plain", use_container_width=True)

        with pdf:
            if st.button("Compile to PDF", use_container_width=True):
                with st.spinner("Compiling (requires texlive on backend)..."):
                    try:
                        r = requests.post(f"{api_url}/compile", json=tex_payload, timeout=120)
                        if r.ok:
                            st.download_button("Download PDF", r.content, "paper.pdf", "application/pdf", use_container_width=True)
                        else:
                            st.error(f"Compilation failed: {r.json().get('detail', 'unknown')}")
                    except Exception as e:
                        st.error(f"Compilation error: {e}")

    if data.get("sources"):
        st.subheader("Sources")
        for i, src in enumerate(data["sources"], 1):
            with st.expander(f"{i}. {src.get('title', 'Untitled')}"):
                st.markdown(f"**Authors:** {', '.join(src.get('authors', []))}")
                st.markdown(f"**URL:** {src.get('url', 'N/A')}")
                st.markdown(f"**Type:** {src.get('source_type', 'N/A')} — `{src.get('citation_key', 'N/A')}`")
                snippet = src.get("content_snippet", "")
                if snippet:
                    st.markdown(f"**Abstract:** {snippet[:500]}")

    for err in data.get("errors", []):
        st.warning(err)

    if st.button("Run New Research", use_container_width=True):
        for k in ["results", "error", "plan_queries", "found_sources", "latest_review"]:
            st.session_state.pop(k, None)
        st.rerun()
