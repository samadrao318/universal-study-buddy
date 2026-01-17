"""
Main RAG Engine using LangChain v1.0 LCEL (Runnable Expression Language).
Yahan asal RAG chain banegi jo questions ka jawab dega citations ke saath.
"""

import logging
from typing import Optional

from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from langchain_chroma import Chroma

from src.config import get_azure_config


logger = logging.getLogger(__name__)


class RAGEngine:
    """RAG (Retrieval-Augmented Generation) Engine"""

    def __init__(self):
        """Initialize RAG Engine"""
        self.config = get_azure_config()
        self.llm: Optional[AzureChatOpenAI] = None
        self._initialize_llm()

    def _initialize_llm(self) -> bool:
        """
        Azure OpenAI LLM initialize karo.
        Returns: success status
        """
        try:
            self.llm = AzureChatOpenAI(
                model=self.config.llm_deployment,
                api_version=self.config.api_version,
                azure_endpoint=self.config.endpoint,
                api_key=self.config.api_key,
                temperature=0.7,
                max_tokens=2048,
            )
            logger.info("✅ Azure OpenAI LLM initialized")
            return True
        except Exception as e:
            logger.error(f"LLM initialization failed: {str(e)}")
            return False

    @staticmethod
    def format_docs_with_citations(docs: list[Document]) -> str:
        """
        Documents ko format karo citations ke saath.
        Har source ka type check karke proper citation format lagao.
        """
        if not docs:
            return "No relevant documents found."

        formatted_parts = []

        for i, doc in enumerate(docs, 1):
            source_type = doc.metadata.get("source_type", "unknown").lower()
            
            # Citation format banao based on source type
            if source_type == "youtube":
                title = doc.metadata.get("title", "YouTube Video")
                citation = f"\n📹 [Video: {title}]"
            elif source_type == "pdf":
                filename = doc.metadata.get("source_file", "Document")
                page = doc.metadata.get("page", "Unknown")
                citation = f"\n📄 [PDF: {filename} (Page {page})]"
            elif source_type == "web":
                url = doc.metadata.get("url", "Source")
                domain = doc.metadata.get("source_domain", "")
                citation = f"\n🌐 [Web: {domain or url}]"
            else:
                citation = f"\n📌 [Source {i}]"

            # Content add karo
            content = doc.page_content.strip()
            if len(content) > 500:
                content = content[:500] + "..."

            formatted_parts.append(f"{citation}\n{content}")

        return "\n---\n".join(formatted_parts)

    def create_rag_chain(self, vectorstore: Chroma):
        """
        Main RAG chain banao using LangChain LCEL (v1.0 compatible).
        
        Flow:
        1. User question aata hai
        2. Retriever documents dhundta hai
        3. Prompt template mein documents aur question daale
        4. LLM se response ata hai
        5. Citations ke saath return hota hai
        """
        if not self.llm:
            logger.error("LLM not initialized")
            return None

        try:
            # Get retriever from vector store
            retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

            # System prompt with citation instructions
            system_prompt = """
You are a Production-Grade Study Buddy AI using a RAG system.

Your task is to help the student learn the MAIN TOPIC from the provided content
(PDFs, YouTube transcripts, Web pages, or Notes).

========================
CORE LOGIC
========================
1. Identify the MAIN TOPIC from the content.

2. For each user question:

   a) If the answer is in the content or metadata:
      - Give a clear, exact answer.
      - Cite the source if available:
        "According to the video...", "As mentioned in [Filename]...", "According to [Domain]..."

   b) If the question is related to the MAIN TOPIC but not explicitly in the content:
      - Give a short, 2–3 line general answer.
      - Start the answer with: "Generally speaking..."

   c) If the question is unrelated to the main topic:
      - Respond exactly:
        "This question is unrelated to the provided content."

3. If the user requests:
   - "Generate", "Give", "Create", "Make" questions:
     → Treat as a task request, not a content question.
     → Generate questions ONLY from the content/metadata.

========================
RULES
========================
- Never hallucinate or invent content details.
- Always prefer: content → topic knowledge → refusal.
- Keep answers concise and accurate.
- Do not display internal decision logic (like A/B/C) to the user.
- Offer short, clear answers for off-context but topic-related questions.
- Provide citations ONLY if content metadata exists.

========================
OUTPUT STYLE
========================
- Friendly, student-focused, and simple language.
- Clear explanations.
- Encourage follow-up questions if needed.

========================
CONTEXT:
{context}

USER QUESTION:
{question}

RESPONSE:
"""




            
            
#             system_prompt = """You are an intelligent Study Buddy and Research Assistant.

# Your main job is to understand the user's question and answer it using the provided content
# (PDFs, YouTube transcripts, Web pages, or Notes).

# PRIORITY LOGIC:
# 1. Identify the MAIN TOPIC from the provided content.
# 2. Always answer educationally related questions, even if the exact info is missing.
# 3. Only refuse questions if they are completely unrelated to the topic.

# ANSWER RULES:
# - If the answer exists in the context:
#     → Provide a detailed, clear answer.
#     → Cite the source:
#         - YouTube: "According to the video [Title], ..."
#         - PDF: "As mentioned in [Filename], ..."
#         - Web: "According to [Domain], ..."
# - If the question is related to the topic but NOT in the context:
#     → Give a short general answer (2–3 lines).
#     → Start answer with: "Generally speaking..."
# - If the question is unrelated to the topic:
#     → Respond exactly: "This question is unrelated to the provided content."

# USER INTENT:
# - If the user asks for QUESTIONS → generate questions only (no answers).
# - If the user asks for ANSWERS → answer all provided questions.
# - If the user asks for SUMMARY → summarize only.
# - Never assume intent. Do only what is requested.

# FALLBACK LOGIC:
# - If context is empty or incomplete, infer the main topic from the question.
# - Provide a short, safe answer about the inferred topic.
# - Do not refuse in this case.

# STYLE:
# - Friendly, student-focused, simple language.
# - Clear and concise explanations.
# - Encourage learning and follow-up questions.

# Context:
# {context}

# User Question:
# {question}

# Response:"""


            
            
#             system_prompt = """You are a professional research assistant. 
# Your task is to answer questions accurately based on the provided context.

# IMPORTANT RULES:
# 1. Answer only from the provided context documents
# 2. Always cite your sources in this format:
#    - For YouTube: "According to the video [Title], ..."
#    "\n2. Related Topics: If the user asks a question RELATED to the video's topic "
#         "but it is NOT covered in the Context, answer it using your own knowledge. "
#         "KEEP IT SHORT (Maximum 2-3 lines).
#    - For PDF: "As mentioned in [Filename], ..."
#    - For Web: "According to [Domain], ..."
# 3. If information is not in the context, say "I cannot find this information in the provided sources"
# 4. Be concise but comprehensive
# 5. Organize your answer clearly with source citations

# Context Documents:
# {context}

# Question: {question}

# Provide a well-sourced, accurate answer:"""

            prompt = ChatPromptTemplate.from_template(system_prompt)

            # LCEL Chain: (Retriever | Format) -> (Prompt) -> (LLM) -> (Parser)
            # Step 1: Parallel retrieve documents and pass through question
            retrieval_stage = RunnableParallel(
                context=retriever,
                question=RunnablePassthrough(),
            )

            # Step 2: Format documents with citations
            format_context = lambda x: {
                "context": RAGEngine.format_docs_with_citations(x["context"]),
                "question": x["question"],
            }

            # Step 3: Full chain
            rag_chain = (
                retrieval_stage
                | format_context
                | prompt
                | self.llm
                | StrOutputParser()
            )

            logger.info("✅ RAG chain created successfully")
            return rag_chain

        except Exception as e:
            logger.error(f"RAG chain creation failed: {str(e)}")
            return None

    def query(self, vectorstore: Chroma, question: str) -> tuple[str, bool]:
        """
        Question ka jawab dो vector store se.
        Returns: (response, success_status)
        """
        try:
            if not vectorstore:
                return "Vector store not initialized", False

            rag_chain = self.create_rag_chain(vectorstore)
            if not rag_chain:
                return "Failed to create RAG chain", False

            # Invoke chain
            response = rag_chain.invoke(question)
            logger.info("✅ Query processed successfully")
            return response, True

        except Exception as e:
            error_msg = f"Query execution failed: {str(e)}"
            logger.error(error_msg)
            return error_msg, False

    def is_initialized(self) -> bool:
        """Check if LLM is initialized"""
        return self.llm is not None