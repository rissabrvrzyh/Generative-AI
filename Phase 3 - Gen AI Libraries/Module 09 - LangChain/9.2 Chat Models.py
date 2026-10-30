# 9.2 Chat Models (Halaman 101-103)

from pathlib import Path
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# Baca .env dari folder yang sama dengan file Python
env_path = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(dotenv_path=env_path)

api_key = os.getenv("OPENROUTER_API_KEY")

if not api_key or api_key == "your-openrouter-key":
    raise ValueError(
        f"OPENROUTER_API_KEY tidak ditemukan atau belum valid. "
        f"Periksa file .env di: {env_path}"
    )

llm_oai = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",
    temperature=0.7,
    max_tokens=1024,
    api_key=api_key,
)

llm_ant = ChatOpenAI(
    base_url="https://openrouter.ai/api/v1",
    model="openrouter/free",
    temperature=0.7,
    max_tokens=1024,
    api_key=api_key,
)

# Both accept the same message types
messages = [
    SystemMessage(content="You are a concise technical assistant."),
    HumanMessage(content="What is LangChain Expression Language?"),
]

if __name__ == "__main__":
    # Invoke (blocking)
    print("=== Invoke Anthropic ===")
    response = llm_ant.invoke(messages)
    print(response.content)

    # Stream
    print("\n=== Stream Anthropic ===")
    for chunk in llm_ant.stream(messages):
        print(chunk.content, end="", flush=True)
    print()

    # Batch - run multiple inputs in parallel
    print("\n=== Batch Anthropic ===")
    responses = llm_ant.batch([
        [HumanMessage(content="What is RAG?")],
        [HumanMessage(content="What is a vector database?")],
    ])
    for r in responses:
        print(r.content[:80])
