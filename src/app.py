import streamlit as st
import pandas as pd
from crawler import crawl_websites
from rag_engine import RAGEngine

# Page Config
st.set_page_config(page_title="UniGuide RAG System", layout="wide")

st.title("🎓 University Study Guide & Scholarship RAG System")
st.markdown("""
This system crawls university/scholarship websites and allows you to search them using Semantic Search (RAG).
""")

# Sidebar - Configuration & Data Ingestion
with st.sidebar:
    st.header("⚙️ Configuration")
    llm_model = st.text_input("Ollama LLM Model", value="llama3")
    embed_model = st.text_input("Ollama Embedding Model", value="nomic-embed-text")
    
    if "rag_engine" not in st.session_state:
        try:
            st.session_state.rag_engine = RAGEngine(model_name=llm_model, embedding_model=embed_model)
            st.success("RAG Engine Initialized!")
        except Exception as e:
            st.error(f"Failed to init RAG Engine: {e}")
            st.info("Make sure Ollama is running and models are pulled.")

    st.divider()
    
    st.header("🕸️ Web Crawler")
    default_urls = "https://www.scholarships.com\nhttps://www.studyinaustralia.gov.au"
    urls_input = st.text_area("Enter URLs (one per line)", value=default_urls, height=150)
    
    if st.button("Start Crawling"):
        if "rag_engine" in st.session_state:
            try:
                with st.spinner("Crawling websites..."):
                    url_list = urls_input.split('\n')
                    documents = crawl_websites(url_list)
                    st.success(f"Crawled {len(documents)} pages.")
                    
                with st.spinner("Indexing documents..."):
                    count = st.session_state.rag_engine.ingest_documents(documents)
                    st.success(f"Indexed {count} chunks into Vector DB.")
            except Exception as e:
                st.error(f"An error occurred: {e}")
        else:
            st.error("RAG Engine not initialized.")

    if st.button("Clear Database"):
        if "rag_engine" in st.session_state:
            st.session_state.rag_engine.clear_database()
            st.success("Database cleared.")

# Main Interface - Search
st.header("🔍 Semantic Search")
query = st.text_input("Enter your search query (e.g., 'PhD scholarships in AI')")

if st.button("Search") and query:
    if "rag_engine" in st.session_state:
        try:
            with st.spinner("Searching..."):
                # 1. Retrieve
                results = st.session_state.rag_engine.search(query, k=10)
                
                if results:
                    # 2. Display Table (The core requirement)
                    st.subheader("📊 Ranked Results Table")
                    
                    # Prepare data for dataframe
                    df_data = []
                    for i, res in enumerate(results):
                        df_data.append({
                            "Rank": i + 1,
                            "Title": res["title"],
                            "Content Snippet": res["content"][:300] + "...", # Truncate for display
                            "Source URL": res["source"],
                            "Score": f"{res['score']:.4f}"
                        })
                    
                    df = pd.DataFrame(df_data)
                    
                    # Use st.dataframe with column config for links
                    st.dataframe(
                        df,
                        column_config={
                            "Source URL": st.column_config.LinkColumn("Source Link"),
                        },
                        hide_index=True,
                        use_container_width=True
                    )
                    
                    # 3. Generate Answer (Optional but requested "using LLM")
                    st.subheader("🤖 AI Summary")
                    answer = st.session_state.rag_engine.generate_answer(query, results)
                    st.write(answer)
                    
                    # 4. Detailed View
                    with st.expander("View Full Source Content"):
                        for res in results:
                            st.markdown(f"**{res['title']}** (Score: {res['score']:.4f})")
                            st.caption(f"Source: {res['source']}")
                            st.text(res['content'])
                            st.divider()
                else:
                    st.warning("No results found.")
        except Exception as e:
            st.error(f"Search failed: {e}")
    else:
        st.error("RAG Engine not initialized. Check sidebar.")
