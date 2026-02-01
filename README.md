# Scholarship & Study Guide RAG System

This project is a Retrieval-Augmented Generation (RAG) system designed to crawl university and scholarship websites, store their content in a vector database, and allow semantic searching using a Local LLM (Ollama).

## Features
- **Web Crawler**: Fetches content from specified scholarship/university websites.
- **Vector Database**: Uses ChromaDB to store and index content for fast retrieval.
- **RAG Engine**: Uses Ollama (local LLM) for embeddings and answer generation.
- **Semantic Search**: Finds relevant information based on meaning, not just keywords.
- **Ranked Results Table**: Displays results with source links, snippets, and relevance scores.

## Prerequisites

1. **Python 3.10+** installed.
2. **Ollama** installed and running.
   - Download from: [https://ollama.com/](https://ollama.com/)
   - **Important**: You must pull the following models before running the app:
     ```bash
     ollama pull llama3
     ollama pull nomic-embed-text
     ```
     *(You can change these model names in the sidebar if you prefer others like `mistral` or `mxbai-embed-large`)*

## Installation

1. Clone or download this repository.
2. Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

## How to Run

1. Make sure **Ollama** is running (usually it runs in the background).
2. Run the Streamlit application:
   ```bash
   streamlit run src/app.py
   ```
3. The application will open in your browser (usually at `http://localhost:8501`).

pip install -r requirements.txt
ollama pull llama3
ollama pull nomic-embed-text
streamlit run src/app.py

## Usage Guide

1. **Configuration**: On the sidebar, confirm the Ollama models match what you pulled (default: `llama3` and `nomic-embed-text`).
2. **Crawling**:
   - Enter URLs of scholarship or university guide websites in the sidebar text area.
   - Click **Start Crawling**.
   - The system will fetch the text, split it into chunks, and index it in the local database.
3. **Searching**:
   - Enter a query like "Computer Science scholarships in Germany" or "Admission requirements for MIT".
   - Click **Search**.
4. **Results**:
   - You will see a **Ranked Results Table** with:
     - **Rank**: The order of relevance.
     - **Title**: The page title.
     - **Content Snippet**: A preview of the text found.
     - **Source URL**: Clickable link to the original page.
     - **Score**: Similarity score (lower/higher depending on metric, usually distance).
   - Below the table, the **AI Summary** will provide a direct answer to your question based on the found data.

## Project Structure

- `src/app.py`: The main user interface (Streamlit).
- `src/crawler.py`: Logic for fetching and parsing websites.
- `src/rag_engine.py`: Handles vector storage, embeddings, and LLM interaction.
- `data/`: Stores the local vector database (ChromaDB).
