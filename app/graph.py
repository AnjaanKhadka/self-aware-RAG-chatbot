from typing import TypedDict, List
# from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, START, END
from app.ingest import load_summary
from dotenv import load_dotenv

load_dotenv() 

from app.prompts import (
    RELEVANCE_PROMPT,
    GENERATION_PROMPT,
    REWRITE_PROMPT,
    CONVERSATION_PROMPT,
    INTENT_PROMPT,
)

from CONFIG import (
    CHAT_MODEL,
    DECISION_LLM,
    MAX_REWRITES,
    TOP_K_RESULTS,
    CHROMA_DIR,
    CHROMA_COLLECTION,
)

# CHAT_MODEL = "qwen2.5:3b"
# DECISION_LLM = "qwen2.5:3b"
# CHAT_MODEL = "gemini-3.1-flash-lite"
# DECISION_LLM = "gemini-3.1-flash-lite"
# MAX_REWRITES = 2
# TOP_K_RESULTS = 3
# CHROMA_DIR = "./chroma_langchain_db"
# CHROMA_COLLECTION = "knowledge_base"


class RAGState(TypedDict):
    messages: List[str]
    question: str
    documents: List[str]
    generation: str
    rewrite_count: int
    summary: str 


# llm = init_chat_model(CHAT_MODEL, model_provider="ollama")
# decision_llm = init_chat_model(DECISION_LLM, model_provider="ollama")
llm = ChatGoogleGenerativeAI(model=CHAT_MODEL)
decision_llm = ChatGoogleGenerativeAI(model=DECISION_LLM)
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")



def call_llm(prompt: str, small: bool = False) -> str:
    llm_instance = decision_llm if small else llm
    response = llm_instance.invoke([{"role": "user", "content": prompt}])
    print(f"[LLM] {response}")
    return response.content[0].get('text').strip()

vector_store = Chroma(
    collection_name=CHROMA_COLLECTION,
    embedding_function=embedding_model,
    persist_directory=CHROMA_DIR,
)


def retrieve_from_vectordb(query: str) -> List[str]:
    results = vector_store.similarity_search(query, k=TOP_K_RESULTS)
    return [doc.page_content for doc in results]


def log(node: str, message: str) -> None:
    print(f"[{node}] {message}")


def retrieve(state: RAGState) -> dict:
    log("retrieve", f"Querying for: '{state['question']}'")
    docs = retrieve_from_vectordb(state["question"])
    return {"documents": docs}


def grade_documents(state: RAGState) -> dict:
    log("grade_documents", f"Grading {len(state['documents'])} document(s)...")
    question = state["question"]
    relevant = []

    for doc in state["documents"]:
        prompt = RELEVANCE_PROMPT.format(question=question, document=doc)
        verdict = call_llm(prompt, small=True).lower()
        if "yes" in verdict:
            relevant.append(doc)
            log("grade_documents", f" relevant  — {doc[:60]}...")
        else:
            log("grade_documents", f" filtered  — {doc[:60]}...")

    return {"documents": relevant}


def generate(state: RAGState) -> dict:
    log("generate", "Generating answer...")
    context = "\n\n---\n\n".join(state["documents"])
    prompt = GENERATION_PROMPT.format(
        context=context, 
        question=state["question"],
        history=state.get("messages", [])
    )
    answer = call_llm(prompt)
    log("generate", f"Answer: {answer[:120]}...")
    return {"generation": answer}


def rewrite_query(state: RAGState) -> dict:
    log("rewrite_query", f"Rewriting (attempt {state['rewrite_count'] + 1}/{MAX_REWRITES})...")
    prompt = REWRITE_PROMPT.format(
        question=state["question"],
        history=state.get("messages", [])
    )
    new_question = call_llm(prompt)
    log("rewrite_query", f"Rewritten: {new_question}")
    return {
        "question": new_question,
        "rewrite_count": state["rewrite_count"] + 1,
    }


def conversation(state: RAGState) -> dict:
    """Handle greetings, small talk, and general questions that don't need the KB."""
    log("conversation", f"Handling conversationally: '{state['question']}'")
    prompt = CONVERSATION_PROMPT.format(
        question=state["question"], 
        summary=state.get("summary", ""), 
        history=state.get("messages", [])
    )
    answer = call_llm(prompt)
    log("conversation", f"Answer: {answer[:120]}...")
    return {"generation": answer}


def route_intent(state: RAGState) -> str:
    """
    Entry-point router. Classify whether the question needs the knowledge base
    (→ "retrieve") or can be answered with small talk (→ "conversation").
    Uses the small/fast LLM; expects "rag" or "chat" in the reply.
    """
    prompt = INTENT_PROMPT.format(
        question=state["question"],
        summary=state.get("summary", ""),
        history=state.get("messages", [])
    )
    verdict = call_llm(prompt, small=True).lower()
    if "rag" in verdict:
        log("router", "intent=rag → retrieve")
        return "retrieve"
    log("router", "intent=chat → conversation")
    return "conversation"


def route_after_grading(state: RAGState) -> str:
    """
    generate — relevant docs exist, or the rewrite budget is exhausted.
    rewrite — no relevant docs and rewrites remaining.
    """
    has_relevant_docs = bool(state["documents"])
    budget_exhausted  = state["rewrite_count"] >= MAX_REWRITES

    if has_relevant_docs or budget_exhausted:
        reason = "relevant docs found" if has_relevant_docs else "max rewrites reached"
        log("router", f"{reason} → generate")
        return "generate"

    log("router", "no relevant docs → rewrite")
    return "rewrite"


def build_graph() -> StateGraph:
    builder = StateGraph(RAGState)

    # Nodes
    builder.add_node("retrieve", retrieve)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("generate", generate)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("conversation", conversation)

    # START branches on intent
    builder.add_conditional_edges(
        START,
        route_intent,
        {"retrieve": "retrieve", "conversation": "conversation"},
    )

    # Direct edges
    builder.add_edge("retrieve",      "grade_documents")
    builder.add_edge("rewrite_query", "retrieve")
    builder.add_edge("generate",      END)
    builder.add_edge("conversation",  END)

    # Conditional edges
    builder.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {"generate": "generate", "rewrite": "rewrite_query"},
    )

    return builder.compile()


graph = build_graph()


def run() -> None:
    print("Self-Reflective RAG  |  type 'exit' to quit\n")
    summary = load_summary()
    
    initial_state: RAGState = {
            "question": user_input,
            "documents": [],
            "generation": "",
            "rewrite_count": 0,
            "summary": summary, 
            "messages": [],
        }
    
    while True:
        user_input = input("User: ").strip()
        if not user_input or user_input.lower() in ("exit", "quit"):
            break
        initial_state["messages"].append({"role": "user", "content": user_input})
        final_state = graph.invoke(initial_state)
        initial_state["messages"].append({"role": "assistant", "content": final_state["generation"]})
        print(f"\nAssistant: {final_state['generation']}\n")
        print("─" * 60)


if __name__ == "__main__":
    run()