"""Write the answer from the excerpts, using Groq."""

import httpx

from rag_legislativo.answering.interpreter import GROQ_URL
from rag_legislativo.config.prompts import WRITE_PROMPT


def write_answer(
    client: httpx.Client, api_key: str, model: str, question: str, context: str
) -> str:
    """Ask the model to answer using only the context."""
    response = client.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": WRITE_PROMPT},
                {"role": "user", "content": f"Pergunta: {question}\n\n{context}"},
            ],
        },
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]
