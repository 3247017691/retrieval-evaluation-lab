"""Use Ragas Yeah. dataset.json Medium RAG Resultsevaluated (ragas 0.3.x API)."""

import json
import os
import sys
from pathlib import Path

import nest_asyncio





nest_asyncio.apply = lambda *args, **kwargs: None

from datasets import Dataset
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,  # Faith.
    LLMContextPrecisionWithReference,  # ContextPrecision
    LLMContextRecall,  # ContextrecallRate
    ResponseRelevancy,  # Relevance of theanswer
)
from ragas.run_config import RunConfig

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "output" / "dataset.json"
OUTPUT_PATH = BASE_DIR / "output" / "ragas_evaluation_results.csv"


def get_env(name: str, default: str | None = None) -> str:
    value = os.getenv(name, default)
    if not value:
        raise SystemExit(f"Missingenvironmentvariable {name}, Check it out. .env Documentation")
    return value


def build_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=get_env("LLM_MODEL"),
        api_key=get_env("LLM_API_KEY"),
        base_url=get_env("LLM_BASE_URL"),
        temperature=0,
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "8192")),
        timeout=float(os.getenv("RAGAS_TIMEOUT", "180")),
        max_retries=int(os.getenv("RAGAS_MAX_RETRIES", "5")),
    )


def build_embeddings() -> OpenAIEmbeddings:

    return OpenAIEmbeddings(
        model=get_env("EMBEDDING_MODEL"),
        api_key=get_env("EMBEDDING_API_KEY"),
        base_url=get_env("EMBEDDING_BASE_URL"),
        check_embedding_ctx_length=False,
    )


def load_dataset() -> Dataset:
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    eval_data = {
        "user_input": [item["question"] for item in data],
        "response": [item["answer"] for item in data],
        "retrieved_contexts": [item["context"] for item in data],
        "reference": [item["ground_truth"] for item in data],
    }
    return Dataset.from_dict(eval_data)


def main() -> None:

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv(BASE_DIR / ".env")

    dataset = load_dataset()
    print(f"Loaded {len(dataset)} Table 1{DATASET_PATH}")

    run_config = RunConfig(
        max_workers=int(os.getenv("RAGAS_MAX_WORKERS", "8")),
        timeout=int(os.getenv("RAGAS_TIMEOUT", "180")),
        max_retries=int(os.getenv("RAGAS_MAX_RETRIES", "5")),
    )

    metrics = [
        Faithfulness(),  # Faithfulnesswhether theanswer isbased oncontext


        ResponseRelevancy(strictness=1),  # Relevance of theanswer thematchbetween theanswer and thequestion
        LLMContextPrecisionWithReference(),  # ContextprecisionDoes thecontextcontainonlyrelevantinformation
        LLMContextRecall(),  # ContextrecallrateDoes thecontextcontain allnecessaryinformation
    ]

    print("Start theevaluation.Pleasewait......")
    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=LangchainLLMWrapper(build_llm(), run_config=run_config),
        embeddings=LangchainEmbeddingsWrapper(build_embeddings()),
        run_config=run_config,

        raise_exceptions=True,
    )

    print("\nRAGAS Averagescore")
    print(result)

    result_df = result.to_pandas()
    result_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nDetailssaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
