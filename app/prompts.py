RETRIEVAL_ROUTER_PROMPT = """\
You are a decision-maker determining wether a user's query retreval of new documents is necessary in order to answer it.

question: {question}

contexts available for the retrieval of documents:
{summary}

history:
{history}

Reply with ONLY 'retrieve' if the question requires retrieval of new documents, or 'end' if it can be answered based on the current context and retrieved documents.\
"""

CONVERSATION_PROMPT = """\
You are a helpful assistant having a conversation with a user. You are tasked to reply to the users greetings and small talk. Besides you need to guide user to what you know and what you can do.
You are meant to make natural conversarion with the user.

You can guide the user with the information based on the summary provided.
You can answer something like: "I am an assistant. I can tell you about X, Y and Z. What would you like to know more about?"
contexts available for the retrieval of documents:
{summary}

history:
{history}

user: {question}
"""

RELEVANCE_PROMPT = """
You are a grader assessing whether a document is relevant to a user question.

Question: {question}

Document:
{document}

Reply with ONLY 'yes' if the document is relevant, or 'no' if it is not.\
"""

GENERATION_PROMPT = """\
You are an assistant answering questions using the provided context.

Context:
{context}

history:
{history}

Question: {question}

Answer concisely and accurately based only on the context above.\
"""

REWRITE_PROMPT = """\
The following question did not yield useful retrieval results.
Rewrite it to be clearer and more specific for a semantic search engine.

Original question: {question}

Rewritten question (respond with ONLY the rewritten question):\
"""

USEFULNESS_PROMPT = """\
You are a grader assessing whether an answer fully addresses a question.

Question: {question}

Answer:
{generation}

Is this a useful response to the question?
Reply with ONLY 'yes' or 'no'.\
"""


INTENT_PROMPT = """You are an intent classifier for a RAG assistant.

The knowledge base contains: {summary}

User question: {question}

Decide whether answering this question requires looking up the knowledge base, or whether it is small talk / a general question you can answer directly.

Reply with exactly one word:
- "rag"  — the question needs the knowledge base
- "chat" — the question is small talk or general conversation

Reply:"""