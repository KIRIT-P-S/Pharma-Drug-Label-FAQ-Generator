import streamlit as st
from pathlib import Path
import os
from phi.agent import Agent
from phi.model.google import Gemini
from phi.embedder.google import GeminiEmbedder
from phi.knowledge.pdf import PDFKnowledgeBase
from phi.knowledge.text import TextKnowledgeBase
from phi.vectordb.lancedb import LanceDb, SearchType
from phi.storage.agent.sqlite import SqlAgentStorage
from phi.document.reader.pdf import PDFReader
import pypdf
import google.generativeai as genai

st.set_page_config(page_title="Pharma LBL FAQ Generator", page_icon="💊", layout="wide")

DATA_DIR = Path("data/lbl_pdfs")
DB_DIR = Path("tmp/lancedb")
AGENT_DB = Path("tmp/agents.db")
DATA_DIR.mkdir(parents=True, exist_ok=True)
DB_DIR.parent.mkdir(parents=True, exist_ok=True)

if "GOOGLE_API_KEY" not in os.environ:
    api_key = st.sidebar.text_input("Enter Google Gemini API Key:", type="password")
    if api_key:
        os.environ["GOOGLE_API_KEY"] = api_key
    else:
        st.warning("Enter your Gemini API key in the sidebar")
        st.info("Get key: https://aistudio.google.com/app/apikey")
        st.stop()

for key in ["knowledge_base", "agent", "faqs_generated", "faq_content", "chat_history", "use_ocr"]:
    if key not in st.session_state:
        st.session_state[key] = None if key in ["knowledge_base", "agent"] else (False if key in ["faqs_generated", "use_ocr"] else ("" if key == "faq_content" else []))


def validate_pdf(pdf_path: Path):
    """Check if PDF needs OCR"""
    try:
        with open(pdf_path, 'rb') as f:
            reader = pypdf.PdfReader(f)
            if len(reader.pages) == 0:
                return False, "PDF has no pages", False
            
            text = ""
            for i in range(min(3, len(reader.pages))):
                text += reader.pages[i].extract_text() or ""
            
            needs_ocr = len(text.strip()) < 50
            msg = f"{'Scanned PDF' if needs_ocr else 'Text-based PDF'} ({len(reader.pages)} pages)"
            return True, msg, needs_ocr
    except Exception as e:
        return False, f"Error: {e}", False


def ocr_with_gemini(pdf_path: str) -> str:
    """Extract text using Gemini Vision API"""
    try:
        genai.configure(api_key=os.environ["GOOGLE_API_KEY"])
        
        with open(pdf_path, 'rb') as f:
            pdf_data = f.read()
        
        st.info("Processing scanned PDF with OCR...")
        
        model = genai.GenerativeModel('gemini-2.5-flash-lite')
        
        response = model.generate_content([
            "Extract ALL text from this pharmaceutical drug label PDF. Include all sections: Indications, Dosage, Warnings, Side Effects, Contraindications. Be thorough and preserve structure.",
            {"mime_type": "application/pdf", "data": pdf_data}
        ])
        
        text = response.text
        
        if len(text.strip()) < 100:
            raise ValueError("Minimal text extracted")
        
        st.success(f"Extracted {len(text)} characters")
        return text
        
    except Exception as e:
        raise Exception(f"OCR failed: {e}")


def init_kb(pdf_path: str, use_ocr: bool):
    """Initialize knowledge base"""
    try:
        embedder = GeminiEmbedder(
            model="models/text-embedding-004",
            api_key=os.environ["GOOGLE_API_KEY"]
        )
        
        if use_ocr:
            text = ocr_with_gemini(pdf_path)
            
            temp_txt_path = DATA_DIR / f"{Path(pdf_path).stem}_extracted.txt"
            with open(temp_txt_path, 'w', encoding='utf-8') as f:
                f.write(text)
            
            kb = TextKnowledgeBase(
                path=str(temp_txt_path),
                vector_db=LanceDb(
                    table_name="pharma_labels",
                    uri=str(DB_DIR),
                    search_type=SearchType.vector,
                    embedder=embedder
                )
            )
            kb.load(recreate=True, upsert=True)
            
        else:
            kb = PDFKnowledgeBase(
                path=str(pdf_path),
                vector_db=LanceDb(
                    table_name="pharma_labels",
                    uri=str(DB_DIR),
                    search_type=SearchType.vector,
                    embedder=embedder
                ),
                reader=PDFReader(chunk=True)
            )
            kb.load(recreate=True, upsert=True)
        
        st.success("Knowledge base created")
        return kb
        
    except Exception as e:
        raise Exception(f"KB initialization failed: {e}")


def create_agent(kb):
    """Create agent"""
    return Agent(
        name="Pharma Assistant",
        model=Gemini(id="gemini-2.5-flash-lite", api_key=os.environ["GOOGLE_API_KEY"]),
        knowledge=kb,
        search_knowledge=True,
        storage=SqlAgentStorage(table_name="sessions", db_file=str(AGENT_DB)),
        show_tool_calls=True,
        markdown=True,
        instructions=[
            "You are a pharmaceutical assistant. Answer ONLY from the drug label.",
            "If info not in label, say 'Not available in this label'.",
            "Cite sections (e.g., 'Per Warnings section...').",
            "Add disclaimer: 'AI-generated. Consult healthcare professionals.'"
        ],
        add_context=True,
    )


def gen_faqs(agent):
    """Generate FAQs"""
    prompt = """Generate 10 FAQs covering:
1. Indications 2. Contraindications 3. Side Effects 4. Dosage 5. Warnings
6. Drug Interactions 7. Pregnancy/Breastfeeding 8. Storage 9. Missed Dose 10. Emergency

Format: ### Q: [Question]\n**A:** [Answer with section reference]\n---"""
    
    return agent.run(prompt).content


st.title("💊 Pharma Drug Label FAQ Generator")
st.markdown("AI-powered FAQ generation and Q&A from pharmaceutical drug labels")
st.markdown("---")

with st.sidebar:
    st.header("Upload Drug Label")
    
    file = st.file_uploader("Upload PDF", type=['pdf'])
    
    if file:
        path = DATA_DIR / file.name
        path.write_bytes(file.read())
        st.success(f"{file.name}")
        
        with st.spinner("Analyzing PDF..."):
            valid, msg, ocr = validate_pdf(path)
            
            if valid:
                st.session_state.use_ocr = ocr
                (st.warning if ocr else st.success)(msg)
            else:
                st.error(msg)
                st.stop()
        
        if st.button("Process Document", type="primary"):
            with st.spinner("Processing..."):
                try:
                    st.session_state.knowledge_base = init_kb(path, st.session_state.use_ocr)
                    st.session_state.agent = create_agent(st.session_state.knowledge_base)
                    st.session_state.faqs_generated = False
                    st.session_state.chat_history = []
                    st.success("Ready")
                    st.rerun()
                except Exception as e:
                    st.error(f"{e}")

if st.session_state.agent is None:
    st.info("Upload a pharmaceutical drug label PDF to begin")
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Features")
        st.markdown("""
        - Auto-generate FAQs from drug labels
        - Works with text and scanned PDFs
        - Custom Q&A interface
        - Source citations from label sections
        """)
    
    with col2:
        st.markdown("### Usage")
        st.markdown("""
        1. Enter Gemini API key
        2. Upload drug label PDF
        3. Process document
        4. Generate FAQs
        5. Ask custom questions
        """)
else:
    tab1, tab2 = st.tabs(["Generated FAQs", "Custom Q&A"])
    
    with tab1:
        st.header("Frequently Asked Questions")
        
        if st.session_state.use_ocr:
            st.info("Document processed with OCR")
        
        if not st.session_state.faqs_generated:
            if st.button("Generate FAQs", type="primary"):
                with st.spinner("Generating FAQs..."):
                    try:
                        st.session_state.faq_content = gen_faqs(st.session_state.agent)
                        st.session_state.faqs_generated = True
                        st.rerun()
                    except Exception as e:
                        st.error(f"{e}")
        
        if st.session_state.faqs_generated:
            st.markdown(st.session_state.faq_content)
            st.download_button("Download FAQs", st.session_state.faq_content, "faqs.md")
    
    with tab2:
        st.header("Ask Questions")
        
        for m in st.session_state.chat_history:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        
        if q := st.chat_input("Ask a question about the drug label..."):
            with st.chat_message("user"):
                st.markdown(q)
            st.session_state.chat_history.append({"role": "user", "content": q})
            
            with st.chat_message("assistant"):
                try:
                    r = st.session_state.agent.run(q)
                    st.markdown(r.content)
                    st.session_state.chat_history.append({"role": "assistant", "content": r.content})
                except Exception as e:
                    st.error(f"{e}")
        
        if st.session_state.chat_history:
            if st.button("Clear Chat"):
                st.session_state.chat_history = []
                st.rerun()

st.markdown("---")
st.caption("Medical Disclaimer: AI-generated information. Always consult healthcare professionals and official prescribing information.")
