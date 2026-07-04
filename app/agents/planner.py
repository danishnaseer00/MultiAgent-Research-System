import json
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from app.config import settings
from app.state import ResearchState

PLANNER_PROMPT = """You are an AI research planning specialist. Your job is to take a research topic and produce a structured search plan that will find relevant, citable academic papers.

## Rules
1. Break the topic into 4-8 specific search queries that will find papers on ArXiv, OpenAlex, and general academic sources.
2. Prioritize recent papers (last 2 years), but include older seminal/landmark papers if the topic requires them.
3. Each query should be specific enough to return < 50 results but broad enough to capture relevant work.
4. Cover different angles: methods, applications, benchmarks, surveys, theoretical foundations.
5. If the topic names specific authors or methods, include them in queries.
6. Return ONLY valid JSON with no markdown fences.

## Output format
{
  "queries": [
    "query string 1",
    "query string 2",
    ...
  ],
  "direction": "brief 2-3 sentence summary of the research direction",
  "key_concepts": ["concept1", "concept2", ...]
}
"""


def planner_node(state: ResearchState) -> dict:
    llm = ChatMistralAI(
        model=settings.mistral_model,
        api_key=settings.mistral_api_key,
        temperature=0.1,
    )

    msg = llm.invoke([
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=f"Topic: {state.topic}"),
    ])

    content = msg.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[-1]
        content = content.rsplit("\n", 1)[0]
        if content.endswith("```"):
            content = content[:-3]

    plan = json.loads(content)

    return {
        "search_plan": plan["queries"],
        "notes": plan.get("direction", ""),
        "status": "searching",
    }
