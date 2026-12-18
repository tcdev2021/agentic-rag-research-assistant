"""Optional LLM-judged faithfulness with RAGAS. Separate from the app; needs GROQ_API_KEY.

    pip install -r requirements-eval.txt
    python -m evaluation.judge_ragas samples.json

``samples.json`` is a list of {"id", "question", "answer", "contexts": [...]}.
A judge model can be wrong: a person should review a sample of its scores, especially
low scores and any item that involves numbers.
"""

from __future__ import annotations

import asyncio
import json
import sys

from src.config import get_secret


async def judge(samples: list[dict]) -> list[dict]:
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    # RAGAS accepts Groq through its OpenAI-compatible endpoint.
    client = AsyncOpenAI(api_key=get_secret("GROQ_API_KEY"),
                         base_url="https://api.groq.com/openai/v1")
    llm = llm_factory("openai/gpt-oss-20b", provider="openai", client=client)
    metric = Faithfulness(llm=llm)
    scores = []
    for sample in samples:
        result = await metric.ascore(user_input=sample["question"], response=sample["answer"],
                                     retrieved_contexts=sample["contexts"])
        scores.append({"id": sample["id"], "judge_faithfulness": result.value})
    return scores


if __name__ == "__main__":
    with open(sys.argv[1], encoding="utf-8") as handle:
        print(json.dumps(asyncio.run(judge(json.load(handle))), indent=2))
