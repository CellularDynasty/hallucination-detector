"""
app.py — Streamlit Web Interface (Version-5, full landing page)

Run it with:

    streamlit run app.py

Then open the local address it prints (usually http://localhost:8501).

What changed in V5
------------------
The page is now a complete, continuous product page in the style
of modern AI tools: the working detector at the top (headline on
the left, verification card on the right), then scrolling sections
that explain what an AI hallucination is, how the system works,
the three verdicts with sample evidence, the technology behind
it, and an FAQ.

Only the interface changed. The engine underneath — document
loading, chunking, embeddings + FAISS retrieval, sentence-window
evidence, NLI verification — is the unchanged Version-2/3 pipeline
that passed its 8/8 checkpoint.

A light theme is pinned in .streamlit/config.toml so the page
looks the same even when the viewer's system is in dark mode.
"""

import hashlib
import tempfile
from pathlib import Path

import streamlit as st

import pipeline

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_DOC = BASE_DIR / "sample_document.txt"

VERDICT_STYLE = {
    "Supported": ("🟢", "#1e8e4f"),
    "Contradicted": ("🔴", "#d64541"),
    "Insufficient Evidence": ("🟡", "#c98a12"),
}

DEMO_ANSWER = (
    "Aditya-L1 was launched in September 2023 to study the Sun. "
    "Chandrayaan-3 landed near the south pole of the Moon in August 2023. "
    "Mangalyaan was a mission launched to study the Moon. "
    "ISRO has discovered water on an exoplanet."
)

CSS = """
<style>
  .stApp { background: #FAF7F2; }
  header[data-testid="stHeader"] { display: none; }
  footer { display: none; }
  [data-testid="stToolbar"] { display: none; }
  .block-container {
      padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1280px;
  }
  html, body, [class*="css"] {
      font-family: "Inter", "Helvetica Neue", Arial, sans-serif;
      color: #1c1c1c;
  }
  .stMarkdown p, .stMarkdown li { color: #333333; }

  /* Top bar */
  .topbar {
      display: flex; justify-content: space-between; align-items: center;
      padding: 0.4rem 0 1.4rem 0; border-bottom: 1px solid #E8E2D6;
  }
  .logo { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; color: #161616; }
  .logo span { color: #6b5ce7; }
  .topnav { font-size: 0.98rem; }
  .topnav a { color: #444444; text-decoration: none; margin-left: 1.6rem; }
  .topnav a:hover { color: #161616; }
  .topnav .cta {
      background: #161616; color: #ffffff !important; border-radius: 999px;
      padding: 0.55rem 1.3rem; font-weight: 700;
  }

  /* Hero */
  .badge {
      display: inline-block; background: #ffffff; border: 1px solid #E5DED2;
      border-radius: 999px; padding: 0.32rem 0.9rem;
      font-size: 0.85rem; color: #555555; margin-top: 3rem;
  }
  .headline {
      font-size: 3.4rem; line-height: 1.08; font-weight: 800;
      letter-spacing: -0.03em; margin: 1.1rem 0 1.2rem 0; color: #161616;
  }
  .subtext { font-size: 1.08rem; line-height: 1.55; color: #4a4a4a; max-width: 34rem; }
  .legend { margin-top: 1.6rem; font-size: 0.98rem; color: #333333; line-height: 1.9; }

  /* Verification card */
  .st-key-card {
      background: #ffffff; border: 1px solid #E8E2D6; border-radius: 22px;
      box-shadow: 0 18px 45px rgba(60, 50, 30, 0.10);
      padding: 0.4rem 1.4rem 1.2rem 1.4rem; margin-top: 1.6rem;
  }
  [data-baseweb="tab-list"] {
      background: #F3EFE6; border-radius: 14px 14px 0 0;
      margin: 0 -1.4rem; padding: 0 0.6rem; gap: 0.4rem;
      border-bottom: 1px solid #E8E2D6;
  }
  [data-baseweb="tab"] { padding: 0.85rem 1.1rem; }
  [data-baseweb="tab"] p {
      font-size: 1rem !important; font-weight: 600; color: #555555 !important;
  }
  [aria-selected="true"][data-baseweb="tab"] p { color: #161616 !important; }
  [data-baseweb="tab-highlight"] { background: #161616 !important; height: 3px; }
  [data-baseweb="tab-border"] { display: none; }

  .stTextArea textarea {
      border: 1px solid #EDE6D8 !important; border-radius: 12px;
      box-shadow: none !important; font-size: 1.02rem; line-height: 1.55;
      padding: 0.8rem 0.9rem; background: #ffffff; color: #1c1c1c !important;
  }
  .stTextInput input {
      border: 1px solid #E5DED2 !important; border-radius: 12px;
      font-size: 1.02rem; padding: 0.7rem 0.9rem;
      background: #ffffff; color: #1c1c1c !important;
  }
  [data-testid="stFileUploaderDropzone"] {
      background: #FBF9F4; border: 1.5px dashed #D9D0BD; border-radius: 14px;
  }
  [data-testid="stFileUploaderDropzone"] * { color: #555555 !important; }
  [data-testid="stFileUploaderDropzone"] button {
      background: #161616 !important; color: #ffffff !important;
      border: none !important; border-radius: 10px; font-weight: 700;
  }
  [data-testid="stCheckbox"] label p { color: #333333 !important; font-size: 0.95rem; }
  [data-testid="stCaptionContainer"] p { color: #6f6a5e !important; }

  .stButton > button[kind="primary"] {
      background: #161616; color: #ffffff; border: none;
      border-radius: 999px; padding: 0.65rem 1.9rem;
      font-size: 1rem; font-weight: 700;
  }
  .stButton > button[kind="primary"]:hover { background: #333333; color: #ffffff; }
  .stButton > button[kind="secondary"] {
      background: #F3EFE6; color: #333333; border: 1px solid #E5DED2;
      border-radius: 10px; padding: 0.3rem 0.85rem; font-size: 0.88rem;
  }
  .stButton > button[kind="secondary"]:hover {
      background: #EAE3D3; color: #161616; border-color: #D9D0BD;
  }
  .charcount { color: #8a8378; font-size: 0.9rem; padding-top: 0.75rem; }
  .examples-label { color: #8a8378; font-size: 0.9rem; padding-top: 0.45rem; }

  /* Results */
  .results-title {
      font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em;
      margin: 2.4rem 0 0.4rem 0; color: #161616;
  }
  .metric-card {
      background: #ffffff; border: 1px solid #E8E2D6; border-radius: 16px;
      padding: 0.9rem 1.1rem;
  }
  .metric-label { color: #8a8378; font-size: 0.85rem; }
  .metric-value { font-size: 1.7rem; font-weight: 800; color: #161616; }
  .claim-card {
      background: #ffffff; border: 1px solid #E8E2D6; border-radius: 16px;
      padding: 1rem 1.2rem; margin-top: 0.9rem;
  }
  .claim-head { font-weight: 700; font-size: 1.02rem; color: #161616; }
  .claim-text { margin: 0.45rem 0; color: #262626; }
  .evidence {
      background: #FBF9F4; border-left: 4px solid #D9D0BD;
      border-radius: 8px; padding: 0.7rem 0.95rem; color: #3d3d3d;
      font-size: 0.97rem; line-height: 1.55;
  }
  .evidence-meta { color: #8a8378; font-size: 0.85rem; margin-top: 0.5rem; }

  /* Scrolling sections */
  .section { padding: 4.2rem 0 0.6rem 0; }
  .eyebrow {
      font-size: 0.85rem; font-weight: 700; letter-spacing: 0.14em;
      color: #8a8378; text-transform: uppercase;
  }
  .section h2 {
      font-size: 2.5rem; font-weight: 800; letter-spacing: -0.025em;
      line-height: 1.15; color: #161616; margin: 0.7rem 0 1rem 0;
      max-width: 46rem;
  }
  .section .lead {
      font-size: 1.1rem; line-height: 1.6; color: #4a4a4a; max-width: 46rem;
  }
  .divider { border-top: 1px solid #E8E2D6; margin-top: 4rem; }
  .info-card {
      background: #ffffff; border: 1px solid #E8E2D6; border-radius: 18px;
      padding: 1.4rem 1.5rem; height: 100%;
      box-shadow: 0 10px 28px rgba(60, 50, 30, 0.06);
  }
  .info-card h3 { font-size: 1.15rem; font-weight: 800; color: #161616; margin: 0 0 0.55rem 0; }
  .info-card p { color: #4a4a4a; line-height: 1.6; font-size: 0.99rem; margin: 0; }
  .step-num {
      display: inline-block; background: #161616; color: #ffffff;
      width: 1.9rem; height: 1.9rem; line-height: 1.9rem; text-align: center;
      border-radius: 999px; font-weight: 800; margin-bottom: 0.8rem;
  }
  .quote-card {
      background: #ffffff; border: 1px solid #E8E2D6; border-radius: 18px;
      padding: 1.5rem 1.7rem; box-shadow: 0 10px 28px rgba(60, 50, 30, 0.06);
  }
  .quote-card .q { font-size: 1.15rem; line-height: 1.6; color: #262626; }
  .quote-card .why { color: #6f6a5e; margin-top: 0.8rem; line-height: 1.55; }
  .chip {
      display: inline-block; background: #ffffff; border: 1px solid #E5DED2;
      border-radius: 999px; padding: 0.45rem 1.05rem; margin: 0 0.45rem 0.6rem 0;
      font-size: 0.95rem; font-weight: 600; color: #333333;
  }
  .faq-q { font-weight: 800; color: #161616; font-size: 1.05rem; margin-top: 1.5rem; }
  .faq-a { color: #4a4a4a; line-height: 1.6; margin-top: 0.35rem; max-width: 52rem; }
  .footer {
      border-top: 1px solid #E8E2D6; margin-top: 4.5rem; padding: 1.8rem 0 1rem 0;
      color: #8a8378; font-size: 0.92rem;
      display: flex; justify-content: space-between; flex-wrap: wrap; gap: 1rem;
  }
</style>
"""


def index_document(file_bytes, suffix, label):
    """Index the document, rebuilding only when it actually changed."""
    digest = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("doc_hash") == digest:
        return st.session_state.get("doc_chunks", 0)
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(file_bytes)
        tmp_path = tmp.name
    chunks = pipeline.load_and_index(tmp_path)
    st.session_state["doc_hash"] = digest
    st.session_state["doc_chunks"] = chunks
    st.session_state["doc_label"] = label
    return chunks


def show_results(report):
    st.markdown('<div class="results-title">Results</div>',
                unsafe_allow_html=True)
    cols = st.columns(5)
    metrics = [
        ("Claims checked", str(report["total"])),
        ("🟢 Supported", str(report["supported"])),
        ("🔴 Contradicted", str(report["contradicted"])),
        ("🟡 Insufficient", str(report["insufficient"])),
        ("Hallucination score", "%.1f%%" % report["hallucination_score"]),
    ]
    for col, (label, value) in zip(cols, metrics):
        col.markdown(
            '<div class="metric-card"><div class="metric-label">%s</div>'
            '<div class="metric-value">%s</div></div>' % (label, value),
            unsafe_allow_html=True,
        )
    for i, result in enumerate(report["results"], 1):
        icon, colour = VERDICT_STYLE[result["verdict"]]
        st.markdown(
            '<div class="claim-card" style="border-left: 5px solid %s">'
            '<div class="claim-head">%s Claim %d — %s · %.1f%% confidence</div>'
            '<div class="claim-text">%s</div>'
            '<div class="evidence">%s</div>'
            '<div class="evidence-meta">Evidence from chunk %d · '
            'retrieval similarity %.2f</div></div>'
            % (
                colour, icon, i, result["verdict"],
                result["confidence"] * 100, result["claim"],
                result["evidence"], result["chunk_index"],
                result["retrieval_score"],
            ),
            unsafe_allow_html=True,
        )


def run_verification(text, single=False):
    progress = st.progress(0.0, text="Verifying claims...")

    def _tick(done, total):
        progress.progress(done / total, text="Verifying claims...")

    with st.spinner("Retrieving evidence and verifying..."):
        if single:
            one = pipeline.verify_claim_against_document(text.strip())
            report = {
                "results": [one],
                "total": 1,
                "supported": int(one["verdict"] == "Supported"),
                "contradicted": int(one["verdict"] == "Contradicted"),
                "insufficient": int(one["verdict"] == "Insufficient Evidence"),
                "hallucination_score": 100.0
                if one["verdict"] == "Contradicted" else 0.0,
            }
        else:
            report = pipeline.verify_answer(text, progress_callback=_tick)
    progress.empty()
    st.session_state["report"] = report


def hero():
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        st.markdown(
            '<div class="badge">Document-based verification ↓</div>'
            '<div class="headline">Hallucination Detector '
            'for Trusted Information.</div>'
            '<div class="subtext">Upload a document you trust, paste an '
            'AI-generated answer, and every claim in it is checked '
            'against that document — with the exact evidence quoted '
            'behind each verdict. A simple way for students, educators, '
            'and researchers to verify AI output before relying on it.</div>'
            '<div class="legend">'
            '🟢&nbsp; <b>Supported</b> — the document confirms the claim<br>'
            '🔴&nbsp; <b>Contradicted</b> — the document says otherwise<br>'
            '🟡&nbsp; <b>Insufficient Evidence</b> — the document cannot decide'
            '</div>',
            unsafe_allow_html=True,
        )

    with right:
        with st.container(key="card"):
            tab_answer, tab_claim = st.tabs(
                ["📄  Verify Answer", "◎  Single Claim"]
            )

            with tab_answer:
                uploaded = st.file_uploader(
                    "Trusted document (.txt or .pdf)",
                    type=["txt", "pdf"],
                    label_visibility="collapsed",
                )
                use_sample = st.checkbox(
                    "Use the bundled sample document (ISRO missions)",
                    value=uploaded is None,
                )
                chunks = 0
                if uploaded is not None:
                    suffix = Path(uploaded.name).suffix.lower()
                    with st.spinner("Loading and indexing the document..."):
                        chunks = index_document(
                            uploaded.getvalue(), suffix, uploaded.name
                        )
                elif use_sample:
                    with st.spinner("Loading and indexing the sample..."):
                        chunks = index_document(
                            SAMPLE_DOC.read_bytes(), ".txt", SAMPLE_DOC.name
                        )
                if chunks:
                    st.caption(
                        "✓ %s — %d chunks indexed"
                        % (st.session_state.get("doc_label", ""), chunks)
                    )

                if "answer_text" not in st.session_state:
                    st.session_state["answer_text"] = DEMO_ANSWER
                text = st.text_area(
                    "Answer",
                    key="answer_text",
                    height=200,
                    max_chars=10000,
                    placeholder="Paste the AI-generated answer here...",
                    label_visibility="collapsed",
                )
                ex1, ex2, ex3 = st.columns([1.1, 1.6, 1.6])
                ex1.markdown('<div class="examples-label">Examples:</div>',
                             unsafe_allow_html=True)
                if ex2.button("Demo answer", key="ex_demo"):
                    st.session_state["answer_text"] = DEMO_ANSWER
                    st.rerun()
                if ex3.button("Clear", key="ex_clear"):
                    st.session_state["answer_text"] = ""
                    st.rerun()
                foot_l, foot_r = st.columns([1.4, 1])
                foot_l.markdown(
                    '<div class="charcount">%s/10,000 characters</div>'
                    % format(len(text), ","),
                    unsafe_allow_html=True,
                )
                verify = foot_r.button(
                    "Verify →", type="primary", key="verify_answer_btn",
                    use_container_width=True,
                )
                if verify:
                    if not chunks:
                        st.warning("Upload a document or tick the sample first.")
                    elif not text.strip():
                        st.warning("Paste an answer first.")
                    else:
                        run_verification(text)

            with tab_claim:
                st.caption(
                    "Uses the same document selected in the Verify "
                    "Answer tab."
                )
                if "claim_text" not in st.session_state:
                    st.session_state["claim_text"] = (
                        "Aditya-L1 landed on the surface of the Sun."
                    )
                claim = st.text_input(
                    "Claim",
                    key="claim_text",
                    placeholder="Type one claim to check...",
                    label_visibility="collapsed",
                )
                if st.button("Verify claim →", type="primary",
                             key="verify_claim_btn"):
                    if not st.session_state.get("doc_chunks"):
                        st.warning(
                            "Pick a document in the Verify Answer tab first."
                        )
                    elif not claim.strip():
                        st.warning("Type a claim first.")
                    else:
                        run_verification(claim, single=True)


def sections():
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- What is a hallucination? ----
    st.markdown(
        '<div class="section" id="what-is-hallucination">'
        '<div class="eyebrow">The problem</div>'
        '<h2>What is an AI hallucination?</h2>'
        '<div class="lead">Large language models generate text by '
        'predicting what sounds plausible — not by looking facts up. '
        'So they can state wrong things in perfect, confident English: '
        'invented dates, swapped names, missions that never flew to '
        'where the answer says they did. The answer <i>reads</i> '
        'correctly, which is exactly why the error slips through. '
        'That confident falsehood is called a hallucination.</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2, gap="large")
    c1.markdown(
        '<div class="quote-card"><div class="q">“Mangalyaan was a '
        'mission launched to study the Moon.”</div>'
        '<div class="why">Fluent, specific — and false. Mangalyaan is '
        'the Mars Orbiter Mission. A reader who does not already know '
        'this has no way to tell from the sentence alone.</div></div>',
        unsafe_allow_html=True,
    )
    c2.markdown(
        '<div class="quote-card"><div class="q">“ISRO has discovered '
        'water on an exoplanet.”</div>'
        '<div class="why">This one cannot be settled by the trusted '
        'document at all — so an honest checker must say '
        '<b>insufficient evidence</b> instead of guessing. Knowing '
        'when not to judge is half the job.</div></div>',
        unsafe_allow_html=True,
    )

    # ---- How it works ----
    st.markdown(
        '<div class="divider"></div>'
        '<div class="section" id="how-it-works">'
        '<div class="eyebrow">How it works</div>'
        '<h2>Every claim, checked against your document.</h2>'
        '<div class="lead">VerifiAI never asks the model whether an '
        'answer “sounds right”. It compares each claim with evidence '
        'retrieved from a document you chose to trust, and shows you '
        'that evidence with every verdict.</div></div>',
        unsafe_allow_html=True,
    )
    steps = [
        ("1", "Upload a trusted document",
         "A .txt or .pdf — lecture notes, a textbook chapter, a "
         "report. The document is split into overlapping chunks and "
         "indexed for search."),
        ("2", "Paste the AI answer",
         "The answer is split into individual claims, so one wrong "
         "sentence cannot hide inside three correct ones."),
        ("3", "Evidence is retrieved",
         "Each claim is embedded and matched against the document "
         "with FAISS, shortlisting the most relevant sentence "
         "windows as candidate evidence."),
        ("4", "A verifier judges each claim",
         "A DeBERTa natural-language-inference model reads the "
         "evidence and the claim, and labels it Supported, "
         "Contradicted, or Insufficient Evidence — with confidence."),
    ]
    cols = st.columns(4, gap="medium")
    for col, (num, title, body) in zip(cols, steps):
        col.markdown(
            '<div class="info-card"><div class="step-num">%s</div>'
            '<h3>%s</h3><p>%s</p></div>' % (num, title, body),
            unsafe_allow_html=True,
        )

    # ---- The three verdicts ----
    st.markdown(
        '<div class="divider"></div>'
        '<div class="section" id="verdicts">'
        '<div class="eyebrow">Claim accuracy</div>'
        '<h2>Three verdicts. No silent guessing.</h2>'
        '<div class="lead">Most checkers force a yes/no. Real answers '
        'contain claims a document can confirm, claims it flatly '
        'contradicts, and claims it simply does not cover — so the '
        'verdict has three values, and each one quotes its '
        'evidence.</div></div>',
        unsafe_allow_html=True,
    )
    verdicts = [
        ("🟢 Supported", "#1e8e4f",
         "“Chandrayaan-3 landed near the south pole of the Moon in "
         "August 2023.”",
         "Evidence: the document states the landing date and site — "
         "the claim follows from it."),
        ("🔴 Contradicted", "#d64541",
         "“Mangalyaan was a mission launched to study the Moon.”",
         "Evidence: “Mangalyaan, officially called the Mars Orbiter "
         "Mission, was India’s first interplanetary mission.”"),
        ("🟡 Insufficient Evidence", "#c98a12",
         "“ISRO has discovered water on an exoplanet.”",
         "Evidence: nothing in the document covers exoplanets, so "
         "the system declines to judge rather than inventing a "
         "verdict."),
    ]
    cols = st.columns(3, gap="medium")
    for col, (title, colour, claim, ev) in zip(cols, verdicts):
        col.markdown(
            '<div class="info-card" style="border-top: 5px solid %s">'
            '<h3>%s</h3><p style="margin-bottom:0.7rem">%s</p>'
            '<p>%s</p></div>' % (colour, title, claim, ev),
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="lead" style="margin-top:1.6rem">The summary '
        'strip reports a <b>hallucination score</b> — the percentage '
        'of claims the document contradicts. In the demo above, 1 of '
        '4 claims is contradicted: a score of <b>25.0%</b>. '
        'Insufficient-evidence claims are reported separately, never '
        'counted as hallucinations.</div>',
        unsafe_allow_html=True,
    )

    # ---- Why document-based ----
    st.markdown(
        '<div class="divider"></div>'
        '<div class="section">'
        '<div class="eyebrow">Why document-based</div>'
        '<h2>Verdicts you can audit, not vibes you must trust.</h2>'
        '</div>',
        unsafe_allow_html=True,
    )
    reasons = [
        ("Evidence with every verdict",
         "Each label comes with the exact sentences it was judged "
         "against. If the evidence looks wrong, you can see that "
         "immediately — the system shows its work."),
        ("Your source of truth",
         "The document is yours: course notes, a syllabus, an "
         "official report. Verdicts are relative to that document, "
         "which is stated openly instead of pretending to judge "
         "the whole internet."),
        ("Runs entirely on your machine",
         "No answer or document leaves the computer. The models "
         "run locally on CPU, which also makes the system usable "
         "for unpublished or sensitive material."),
    ]
    cols = st.columns(3, gap="medium")
    for col, (title, body) in zip(cols, reasons):
        col.markdown(
            '<div class="info-card"><h3>%s</h3><p>%s</p></div>'
            % (title, body),
            unsafe_allow_html=True,
        )

    # ---- Technology ----
    st.markdown(
        '<div class="divider"></div>'
        '<div class="section">'
        '<div class="eyebrow">Under the hood</div>'
        '<h2>Built with</h2>'
        '<div>'
        '<span class="chip">Python</span>'
        '<span class="chip">PyTorch</span>'
        '<span class="chip">DeBERTa-v3 NLI verifier</span>'
        '<span class="chip">MiniLM sentence embeddings</span>'
        '<span class="chip">FAISS retrieval</span>'
        '<span class="chip">Streamlit interface</span>'
        '</div>'
        '<div class="lead" style="margin-top:0.6rem">Retrieval '
        'shortlists evidence by embedding similarity; verification '
        'runs on sentence windows of one to three sentences, because '
        'inference models judge short, focused evidence far more '
        'reliably than whole paragraphs.</div></div>',
        unsafe_allow_html=True,
    )

    # ---- FAQ ----
    st.markdown(
        '<div class="divider"></div>'
        '<div class="section" id="faq">'
        '<div class="eyebrow">Questions</div>'
        '<h2>Frequently asked</h2>'
        '<div class="faq-q">Does it check against the whole internet?</div>'
        '<div class="faq-a">No — deliberately. It checks against the '
        'document you upload, so every verdict is traceable to a '
        'source you already trust.</div>'
        '<div class="faq-q">What files can I upload?</div>'
        '<div class="faq-a">Plain text (.txt) and PDF (.pdf) '
        'documents. A bundled sample document about ISRO missions is '
        'included so the demo works with no upload at all.</div>'
        '<div class="faq-q">What does the hallucination score mean?</div>'
        '<div class="faq-a">The percentage of checked claims that the '
        'document contradicts. Claims the document cannot decide are '
        'counted separately as insufficient evidence.</div>'
        '<div class="faq-q">What are the limitations?</div>'
        '<div class="faq-a">Claims are split sentence by sentence, so '
        'a compound sentence is judged as one claim. Verdicts are '
        'only as good as the document supplied, and confidence is '
        'the model’s certainty — not a guarantee of correctness.</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="footer">'
        '<div><b style="color:#161616">◎ VerifiAI</b> — AI hallucination '
        'detection using document-based evidence.</div>'
        '<div>Supported · Contradicted · Insufficient Evidence</div>'
        '</div>',
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="VerifiAI — Hallucination Detector", layout="wide"
    )
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="topbar"><div class="logo"><span>◎</span> VerifiAI</div>'
        '<div class="topnav">'
        '<a href="#what-is-hallucination">What is a hallucination?</a>'
        '<a href="#how-it-works">How it works</a>'
        '<a href="#verdicts">Verdicts</a>'
        '<a href="#faq">FAQ</a>'
        '<a class="cta" href="#top">Try it</a>'
        '</div></div>',
        unsafe_allow_html=True,
    )

    hero()

    report = st.session_state.get("report")
    if report:
        show_results(report)

    sections()


if __name__ == "__main__":
    main()
