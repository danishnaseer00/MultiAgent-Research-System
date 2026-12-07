import contextlib
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from app.state import Source


def make_mock_response(content: str) -> AIMessage:
    return AIMessage(content=content)


def _prompt_text(messages: list) -> str:
    return " ".join(str(getattr(m, "content", "")) for m in messages).lower()


MOCK_PLANNER_RESPONSE = """{
  "queries": ["LoRA fine-tuning survey 2024", "LoRA variants rank adaptation", "LoRA for LLM efficiency", "parameter-efficient fine-tuning 2025"],
  "direction": "LoRA (Low-Rank Adaptation) has become the dominant PEFT method for LLMs. Recent work extends LoRA through adaptive rank allocation, dynamic rank scheduling, and quantization-aware variants.",
  "key_concepts": ["low-rank adaptation", "parameter-efficient fine-tuning", "rank allocation", "quantization"]
}"""

MOCK_SEARCHER_RESPONSE = """{
  "sources": [
    {
      "title": "LoRA: Low-Rank Adaptation of Large Language Models",
      "authors": ["Edward Hu", "Yelong Shen", "Phillip Wallis"],
      "url": "https://arxiv.org/abs/2106.09685",
      "source_type": "arxiv",
      "published_date": "2021-10-16",
      "content_snippet": "Low-Rank Adaptation (LoRA) is a method that freezes pre-trained model weights and injects trainable rank decomposition matrices.",
      "citation_key": "hu2021lora"
    },
    {
      "title": "QLoRA: Efficient Finetuning of Quantized Language Models",
      "authors": ["Tim Dettmers", "Artidoro Pagnoni", "Ari Holtzman"],
      "url": "https://arxiv.org/abs/2305.14314",
      "source_type": "arxiv",
      "published_date": "2023-05-23",
      "content_snippet": "QLoRA backpropagates gradients through a frozen, 4-bit quantized pretrained language model into Low-Rank Adapters.",
      "citation_key": "dettmers2023qlora"
    }
  ],
  "notes": "Two foundational papers on LoRA: the original LoRA paper introducing low-rank adaptation, and QLoRA combining quantization with LoRA for memory-efficient fine-tuning."
}"""

MOCK_WRITER_RESPONSE = r"""\documentclass{article}
\usepackage{graphicx, amsmath, amssymb}

\title{A Survey of LoRA Fine-Tuning for Large Language Models}
\author{Research Agent}

\begin{document}
\maketitle

\begin{abstract}
Low-Rank Adaptation (LoRA) has emerged as the dominant parameter-efficient fine-tuning method for large language models. This paper surveys the core methodology, recent extensions, and practical applications of LoRA.
\end{abstract}

\section{Introduction}
Fine-tuning large language models is computationally expensive. LoRA \cite{hu2021lora} addresses this by freezing pre-trained weights and injecting trainable rank decomposition matrices.

\section{Related Work}
Parameter-efficient fine-tuning (PEFT) methods reduce the number of trainable parameters. LoRA \cite{hu2021lora} achieves this through low-rank decomposition. QLoRA \cite{dettmers2023qlora} extends this to quantized models.

\section{Method}
LoRA represents weight updates as $\Delta W = BA$, where $B$ and $A$ are low-rank matrices. The rank $r$ controls the number of trainable parameters.

\section{Discussion}
LoRA enables fine-tuning of models with billions of parameters on consumer hardware. Key trade-offs include rank selection and adapter placement.

\section{Conclusion and Future Work}
LoRA has become a standard tool for LLM adaptation. Future work includes dynamic rank allocation and multi-adapter composition.

\begin{thebibliography}{99}
\bibitem{hu2021lora} E. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," 2021.
\bibitem{dettmers2023qlora} T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized Language Models," 2023.
\end{thebibliography}

\end{document}"""

MOCK_REVIEWER_RESPONSE = """{
  "score": 85,
  "feedback": "The paper covers the key LoRA papers and provides a clear introduction. Citations are accurate and match the provided sources. The structure follows standard academic format. Some sections could be expanded with more technical depth.",
  "issues": [
    {
      "severity": "minor",
      "location": "Section 3",
      "problem": "The method section could include more detail on rank selection strategies.",
      "fix": "Add discussion of how rank r affects model capacity and computational cost."
    }
  ]
}"""

MOCK_ANALYST_RESPONSE = """{
  "findings": [
    {
      "claim": "LoRA freezes pre-trained weights and injects trainable rank decomposition matrices.",
      "location": "Introduction",
      "status": "supported",
      "support": "hu2021lora abstract confirms frozen weights and rank decomposition matrices.",
      "fix": "No change needed."
    }
  ],
  "summary": "The central LoRA claim is supported by hu2021lora. No unsupported claims were found."
}"""


def mock_llm_invoke(messages: list, **kwargs: Any) -> AIMessage:
    lower = _prompt_text(messages)

    if "research source curator" in lower:
        return make_mock_response(MOCK_SEARCHER_RESPONSE)
    if "claim analyst" in lower:
        return make_mock_response(MOCK_ANALYST_RESPONSE)
    if "search planning specialist" in lower or "search plan" in lower:
        return make_mock_response(MOCK_PLANNER_RESPONSE)
    if "thebibliography" in lower or "academic ai research paper writer" in lower:
        return make_mock_response(MOCK_WRITER_RESPONSE)
    if "fact-check" in lower:
        return make_mock_response(MOCK_REVIEWER_RESPONSE)
    if "style and latex reviewer" in lower:
        return make_mock_response(MOCK_REVIEWER_RESPONSE)
    return make_mock_response(MOCK_PLANNER_RESPONSE)


def make_search_side_effect():
    """Call a tool on any turn whose last transcript message is not a tool result.

    This also supports supervisor repair rounds, which reset the transcript
    and therefore need a fresh tool call.
    """
    calls = {"reason": 0}

    def side_effect(messages: list, **kwargs: Any) -> AIMessage:
        lower = _prompt_text(messages)

        if "search agent" in lower:
            calls["reason"] += 1
            last = messages[-1] if messages else None
            if not isinstance(last, ToolMessage):
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "arxiv_search",
                        "args": {"query": "LoRA fine-tuning", "max_results": 5},
                        "id": f"call_search_{calls['reason']}",
                    }],
                )
            return AIMessage(content="Coverage looks sufficient.")

        if "research source curator" in lower:
            return make_mock_response(MOCK_SEARCHER_RESPONSE)

        return make_mock_response("{}")

    return side_effect


MOCK_SOURCE = Source(
    title="LoRA: Low-Rank Adaptation of Large Language Models",
    authors=["Edward Hu"],
    url="https://arxiv.org/abs/2106.09685",
    source_type="arxiv",
    citation_key="hu2021lora",
)


@pytest.fixture(autouse=True)
def mock_search_tools():
    with (
        patch("app.agents.searcher.search_arxiv", return_value=[MOCK_SOURCE]),
        patch("app.agents.searcher.search_openalex", return_value=[]),
        patch("app.agents.searcher.search_exa", return_value=[]),
    ):
        yield


@pytest.fixture(autouse=True)
def fast_settings(monkeypatch):
    from app.config import settings

    monkeypatch.setattr(settings, "compile_pdfs", False)
    monkeypatch.setattr(settings, "search_max_iterations", 3)
    monkeypatch.setattr(settings, "max_search_rounds", 1)
    monkeypatch.setattr(settings, "max_analyst_rounds", 1)
    monkeypatch.setattr(settings, "human_approval", False)
    yield


@pytest.fixture(autouse=True)
def mock_mistral():
    side_effects = {
        "app.agents.planner": mock_llm_invoke,
        "app.agents.searcher": make_search_side_effect(),
        "app.agents.writer": mock_llm_invoke,
        "app.agents.reviewer": mock_llm_invoke,
        "app.agents.analyst": mock_llm_invoke,
    }

    with contextlib.ExitStack() as stack:
        mocks: dict[str, Any] = {}
        for module, side_effect in side_effects.items():
            mock_cls = stack.enter_context(patch(f"{module}.ChatMistralAI"))
            instance = mock_cls.return_value
            instance.invoke = MagicMock(side_effect=side_effect)
            instance.bind_tools = MagicMock(return_value=instance)
            mocks[module] = mock_cls
        yield mocks


@pytest.fixture
def research_state():
    from app.config import settings
    from app.state import ResearchState

    return ResearchState(
        topic="LoRA fine-tuning for large language models",
        max_budget=0.50,
        max_revisions=3,
        max_search_rounds=settings.max_search_rounds,
        max_analyst_rounds=settings.max_analyst_rounds,
    )
