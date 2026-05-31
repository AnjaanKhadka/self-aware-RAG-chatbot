# from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import fitz

from dotenv import load_dotenv
load_dotenv()

from CONFIG import (
    SUMMARY_PATH,
    SUMMARY_MODEL,
    EMBEDING_MODEL,
)

# SUMMARY_PATH = "./chroma_langchain_db/summary.txt"
# # SUMMARY_MODEL = "qwen2.5:3b"
# SUMMARY_MODEL = "gemini-3.1-flash-lite"
# EMBEDING_MODEL = "gemini-embedding-2-preview"



def read_pdf(path: str) -> list[dict]:
    pages = []
    with fitz.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            pages.append({
                "page_number": i + 1,
                "text": text.strip(),
            })
    return pages


def generate_summary(pages: list[dict], model: str = SUMMARY_MODEL) -> str:
    """Ask the LLM to produce a concise summary of the ingested content."""
    # combined = "\n\n".join(p["text"] for p in pages)

    # llm = OllamaLLM(model=model)
    llm = ChatGoogleGenerativeAI(model=model)
    # Loop through the pages and create a combined summary that captures the main topics and information civered.
    summary = ""

    for page in pages:
        text = f"Page {page['page_number']}: {page['text']}\n\n"

        prompt = (
            "You are a document summarizer.\n"
            "In 3-5 sentences, describe what topics and information this document covers. "
            "Be specific enough and make sure to not miss the main points and topics that a router can decide whether a user question is relevant to it.\n\n"
            f"Document excerpt:\n{text}\n\n"
            "Summary:"
        )
        summary += llm.invoke([{"role": "user", "content": prompt}]).content[0].get('text').strip() + "\n\n"
    print(summary)
    prompt = (
        "You are a summarization assistant. Combine the following summaries into one concise summary that captures contents from entire document.prompt"
        "Condense the following page wise summaries into 6-7 sentences summary. Make sure to include all keypoints and topics covered in the document. This summary will be used by a router to determine relevance of user questions, so be specific and informative.\n\n"
        f"page wise summaries: {summary}\n\n"
        "Final summary:"
    )
    return llm.invoke([{"role": "user", "content": prompt}]).content[0].get('text').strip()


def save_summary(summary: str, path: str = SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"[ingest] Summary saved → {path}")


def load_summary(path: str = SUMMARY_PATH) -> str:
    """Helper imported by the agent to read the stored summary."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read().strip()
    except FileNotFoundError:
        return ""


def main():
    pages = read_pdf("data/sample.pdf")

    # embeddings = OllamaEmbeddings(model="nomic-embed-text")
    embeddings = GoogleGenerativeAIEmbeddings(model=EMBEDING_MODEL)
    vector_store = Chroma(
        collection_name="knowledge_base",
        embedding_function=embeddings,
        persist_directory="./chroma_langchain_db",
    )
    vector_store.add_texts(texts=[p["text"] for p in pages])
    print(f"[ingest] Stored {len(pages)} page(s) in Chroma.")

    print("[ingest] Generating summary...")
    summary = generate_summary(pages)
    save_summary(summary)
    print(f"[ingest] Summary preview: {summary[:200]}...")


if __name__ == "__main__":  
    main()