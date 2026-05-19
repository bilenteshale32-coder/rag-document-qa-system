"""
LLM-powered Question Answering chain with prompt engineering.
"""

import logging
from typing import Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline as hf_pipeline
import torch

from .config import LLMConfig

logger = logging.getLogger(__name__)

# ── Prompt Templates ─────────────────────────────────────────────────────────

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful AI assistant. Answer the question based ONLY on the provided context.
If the context does not contain enough information to answer, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer: Let me provide a detailed answer based on the context above.
""",
)

QA_PROMPT_WITH_SOURCES = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful AI assistant. Answer the question based ONLY on the provided context.
After your answer, list the source documents you used.
If the context does not contain enough information, say so.

Context:
{context}

Question: {question}

Answer:""",
)

CONDENSED_QUESTION_PROMPT = PromptTemplate(
    input_variables=["chat_history", "question"],
    template="""Given the following conversation history and a follow-up question, rephrase the follow-up
question to be a standalone question that captures the full intent.

Chat History:
{chat_history}

Follow Up Question: {question}

Standalone Question:""",
)


class QAChain:
    """Question-answering chain backed by an LLM and retrieved context."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.llm = self._load_llm()

    def _load_llm(self):
        if self.config.model_type == "huggingface":
            logger.info("Loading HuggingFace LLM: %s", self.config.model_name)
            tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
            model = AutoModelForCausalLM.from_pretrained(
                self.config.model_name,
                torch_dtype=torch.bfloat16,
                device_map="auto",
            )
            pipe = hf_pipeline(
                "text-generation",
                model=model,
                tokenizer=tokenizer,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
                top_p=self.config.top_p,
                do_sample=self.config.temperature > 0,
            )
            return HuggingFacePipeline(pipeline=pipe)
        elif self.config.model_type == "openai":
            from langchain_openai import ChatOpenAI

            return ChatOpenAI(
                model_name=self.config.model_name,
                openai_api_key=self.config.openai_api_key,
                temperature=self.config.temperature,
                max_tokens=self.config.max_new_tokens,
            )
        else:
            raise ValueError(f"Unknown LLM type: {self.config.model_type}")

    # ── context formatting ───────────────────────────────────────────────

    @staticmethod
    def _format_context(documents: List[Document]) -> str:
        """Combine retrieved documents into a single context string."""
        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "")
            header = f"[Source {i}: {source}"
            if page:
                header += f", Page {page}"
            header += "]"
            parts.append(f"{header}\n{doc.page_content}")
        return "\n\n---\n\n".join(parts)

    @staticmethod
    def _extract_sources(documents: List[Document]) -> List[Dict]:
        """Extract source metadata from documents."""
        sources = []
        seen = set()
        for doc in documents:
            source = doc.metadata.get("source", "Unknown")
            if source not in seen:
                seen.add(source)
                sources.append({
                    "source": source,
                    "page": doc.metadata.get("page"),
                    "chunk_index": doc.metadata.get("chunk_index"),
                })
        return sources

    # ── answering ────────────────────────────────────────────────────────

    def answer(
        self,
        question: str,
        documents: List[Document],
        return_sources: bool = True,
    ) -> Dict:
        """Generate an answer given a question and retrieved documents."""
        context = self._format_context(documents)
        prompt = QA_PROMPT_WITH_SOURCES if return_sources else QA_PROMPT
        formatted = prompt.format(context=context, question=question)

        logger.info("Generating answer for: %s", question[:80])
        response = self.llm.invoke(formatted)

        # Handle different response types
        answer_text = response if isinstance(response, str) else response.content

        result = {
            "question": question,
            "answer": answer_text.strip(),
            "context_used": context,
            "num_sources": len(documents),
        }
        if return_sources:
            result["sources"] = self._extract_sources(documents)

        return result

    def answer_with_history(
        self,
        question: str,
        documents: List[Document],
        chat_history: List[Dict],
    ) -> Dict:
        """Answer considering conversation history (multi-turn)."""
        if chat_history:
            history_str = "\n".join(
                f"{turn['role'].title()}: {turn['content']}"
                for turn in chat_history
            )
            condensed_prompt = CONDENSED_QUESTION_PROMPT.format(
                chat_history=history_str,
                question=question,
            )
            standalone_q = self.llm.invoke(condensed_prompt)
            if not isinstance(standalone_q, str):
                standalone_q = standalone_q.content
            question = standalone_q.strip()

        return self.answer(question, documents)
