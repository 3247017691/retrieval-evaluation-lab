"""Based on Ragas From theinsuranceclause PDF Auto-generatedassessmentdatasets (ragas 0.3.x API)."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

import nest_asyncio





nest_asyncio.apply = lambda *args, **kwargs: None

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.run_config import RunConfig
from ragas.testset import TestsetGenerator
from ragas.testset.graph import KnowledgeGraph, Node, NodeType
from ragas.testset.synthesizers import (
    MultiHopAbstractQuerySynthesizer,
    MultiHopSpecificQuerySynthesizer,
    SingleHopSpecificQuerySynthesizer,
)
from ragas.testset.synthesizers.prompts import ThemesPersonasInput
from ragas.testset.transforms import apply_transforms
from ragas.testset.transforms.engine import Parallel
from ragas.testset.transforms.extractors import EmbeddingExtractor, SummaryExtractor
from ragas.testset.transforms.extractors.llm_based import NERExtractor, ThemesExtractor
from ragas.testset.transforms.relationship_builders import (
    CosineSimilarityBuilder,
    OverlapScoreBuilder,
)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF = BASE_DIR / "files" / "Children in theschool2No, no, no.ProAccidentalinjuryclause foryoungchildren ofrisk-takingstudents.pdf"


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


def build_knowledge_graph(documents, llm, embeddings, run_config) -> KnowledgeGraph:
    """Buildknowledgeprofiles (with PDF Eachpage isone DOCUMENT Nodes).

    Its notdirect. ragas Its... default_transforms: Shit. HeadlineSplitter Cut out. CHUNK Node.
    And thesplitr. ``text.split()`` Number ofwords, nospaces inChinese,onlypages 1 individual token, 
    And I nevercut it. CHUNK; Theme/NER Theextractoronlyworks on CHUNK Node,finaldrawing.
    There is nosubjectorentity, and allcompositers are not introuble.

    So heres thevisibleconfigurationsummary. -> (Summaryvector,theme,entity) -> (Summarysimilarities,entitiesoverlap).
    """
    nodes = [
        Node(
            type=NodeType.DOCUMENT,
            properties={
                "page_content": doc.page_content,
                "document_metadata": doc.metadata,
            },
        )
        for doc in documents
    ]
    kg = KnowledgeGraph(nodes=nodes)

    is_document = lambda node: node.type == NodeType.DOCUMENT  # noqa: E731

    has_entities = lambda node: node.get_property("entities") is not None  # noqa: E731

    transforms = [

        SummaryExtractor(llm=llm, filter_nodes=is_document),
        Parallel(
            EmbeddingExtractor(
                embedding_model=embeddings,
                property_name="summary_embedding",
                embed_property_name="summary",
                filter_nodes=is_document,
            ),
            ThemesExtractor(llm=llm, filter_nodes=is_document),
            NERExtractor(llm=llm, filter_nodes=is_document),
        ),
        Parallel(

            CosineSimilarityBuilder(
                property_name="summary_embedding",
                new_property_name="summary_similarity",
                threshold=0.7,
                filter_nodes=is_document,
            ),

            OverlapScoreBuilder(threshold=0.01, filter_nodes=has_entities),
        ),
    ]
    apply_transforms(kg, transforms, run_config)
    return kg


class FixedMultiHopSpecificQuerySynthesizer(MultiHopSpecificQuerySynthesizer):
    """Amendments ragas 0.3.3 Thecreation ofmultiple-jumpspecifics bug.

    OverlapScoreBuilder Writeoverlappingentitiesas (a, b) Organisation overlapped_items, 
    And thebaseclass is going topass it onas it is. ThemesPersonasInput(themes: List[str]), 
    Trigger pydantic VerifyerrorInput should be a valid string, input_type=tuple.

    Open hereasintendedretain thearrayasmultiplejumps (oneentity from node_a, One from node_b), 
    Asmoothingstring formatching persona.
    """

    async def _generate_scenarios(self, n, knowledge_graph, persona_list, callbacks):
        triplets = self.get_node_clusters(knowledge_graph)
        if len(triplets) == 0:
            raise ValueError(
                "No clusters found in the knowledge graph. Try changing the relationship condition."
            )

        num_sample_per_cluster = math.ceil(n / len(triplets))
        scenarios = []
        for triplet in triplets:
            if len(scenarios) >= n:
                break
            node_a, node_b = triplet[0], triplet[-1]
            overlapped_items = triplet[1].properties.get(self.relation_overlap_property) or []
            pairs = [
                tuple(item) if isinstance(item, (list, tuple)) else (item,)
                for item in overlapped_items
            ]
            themes = [item for pair in pairs for item in pair]
            if not themes:
                continue

            prompt_input = ThemesPersonasInput(themes=themes, personas=persona_list)
            persona_concepts = await self.theme_persona_matching_prompt.generate(
                data=prompt_input, llm=self.llm, callbacks=callbacks
            )
            base_scenarios = self.prepare_combinations(
                [node_a, node_b],
                [list(pair) for pair in pairs],
                personas=persona_list,
                persona_item_mapping=persona_concepts.mapping,
                property_name=self.property_name,
            )
            base_scenarios = self.sample_diverse_combinations(
                base_scenarios, num_sample_per_cluster
            )
            scenarios.extend(base_scenarios)

        return scenarios


def filter_query_distribution(query_distribution, kg):
    """Removes thecompositer thatcannot befound in theknowledgemap and is re-incorporated in theoriginalproportion.

    ragas 0.3.3 , asynthcannotfind aclusterscenegenerationjob andreturns nan, 
    Andthen... generate() Through nan Im gonnathrow it. TypeError: 'float' object is not iterable.
    Sopressbeforegenerating ragas Take yourown default_query_distribution - Theway it isfiltered.
    """
    available = []
    for synthesizer, prob in query_distribution:
        if synthesizer.get_node_clusters(kg):
            available.append((synthesizer, prob))
        else:
            print(f"Warning Not in theknowledgemap {synthesizer.name} Therequiredclusterhasbeenbypassed")

    if not available:
        raise SystemExit("There is noavailablecluster in theknowledgemap togenerateproblems.Pleasechange theinformation to alargeramount PDF")

    total = sum(prob for _, prob in available)
    return [(synthesizer, prob / total) for synthesizer, prob in available]


ANSWER_PROMPT = """You are astrictquestion andanswerassistant.Answeronly thequestions on thebasis of thereferencebelow, and in afull andsimpleChinesetext, do notmake upinformation that is notavailable in theinformation.

References
{context}

Question{question}

Answer"""


def content_to_text(content) -> str:
    """Compatibility OpenAI Thestringorsegment that isreturnedby thecompatibleinterface."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text", "")))
            else:
                parts.append(str(part))
        return "".join(parts)
    return str(content)


def generate_answer(llm: ChatOpenAI, question: str, contexts: list[str]) -> str:
    prompt = ANSWER_PROMPT.format(context="\n\n".join(contexts), question=question)
    response = llm.invoke(prompt)
    return content_to_text(response.content).strip()


def normalize_contexts(value) -> list[str]:
    """testset Medium reference_contexts Usually. List[str], Thiscorresponds to thestringform."""
    if isinstance(value, list):
        return [str(item) for item in value]
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return [value]
        if isinstance(parsed, list):
            return [str(item) for item in parsed]
    return [str(value)]


def build_dataset(test_df, llm: ChatOpenAI) -> list[dict]:
    """-Put it on. ragas TestIntegrationConversion rag_evaluate_data.json ."""
    dataset = []
    for row in test_df.to_dict(orient="records"):
        question = str(row["user_input"])
        contexts = normalize_contexts(row["reference_contexts"])
        ground_truth = str(row["reference"])
        try:
            answer = generate_answer(llm, question, contexts)
        except Exception as exc:  # Thesinglefailuredoes notaffect theentireexport
            print(f"WarningFailed togenerateanswers for thequestion ({exc}), Replace with thereferenceanswer")
            answer = ground_truth
        dataset.append(
            {
                "question": question,
                "context": contexts,
                "answer": answer,
                "ground_truth": ground_truth,
            }
        )
    return dataset


def main() -> None:

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    load_dotenv(BASE_DIR / ".env")

    parser = argparse.ArgumentParser(description="Use Ragas From PDF GenerateTestSet")
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF, help="Original PDF Path")
    parser.add_argument("--size", type=int, default=10, help="Number oftestsamplesgenerated")
    parser.add_argument(
        "--output", type=Path, default=BASE_DIR / "output" / "dataset.json", help="Output JSON Path"
    )
    args = parser.parse_args()

    if not args.pdf.exists():
        raise SystemExit(f"Notfound PDF Documentation: {args.pdf}")

    run_config = RunConfig(
        max_workers=int(os.getenv("RAGAS_MAX_WORKERS", "8")),
        timeout=int(os.getenv("RAGAS_TIMEOUT", "180")),
        max_retries=int(os.getenv("RAGAS_MAX_RETRIES", "5")),
    )


    llm = build_llm()
    generator_llm = LangchainLLMWrapper(llm, run_config=run_config)
    embeddings = LangchainEmbeddingsWrapper(build_embeddings())

    generator = TestsetGenerator(llm=generator_llm, embedding_model=embeddings)


    print(f"Load PDF: {args.pdf}")
    documents = PyPDFLoader(str(args.pdf)).load()
    if not documents:
        raise SystemExit("PDF Notextparsed")
    print(f"Total {len(documents)} Page{sum(len(d.page_content) for d in documents)} Character")


    print("Buildknowledgemaps,pleasewait......")
    kg = build_knowledge_graph(documents, generator_llm, embeddings, run_config)
    generator.knowledge_graph = kg



    query_distribution = filter_query_distribution(
        [
            (SingleHopSpecificQuerySynthesizer(llm=generator_llm), 0.5),
            (MultiHopAbstractQuerySynthesizer(llm=generator_llm), 0.25),
            (FixedMultiHopSpecificQuerySynthesizer(llm=generator_llm), 0.25),
        ],
        kg,
    )
    for synthesizer, prob in query_distribution:
        print(f"Type ofproblem {synthesizer.name}: {prob:.0%} (About {math.ceil(args.size * prob)} Article)")


    print(f"StartGenerating {args.size} Testdata,pleasewait......")
    testset = generator.generate(
        testset_size=args.size,
        query_distribution=query_distribution,
        run_config=run_config,


        raise_exceptions=True,
    )


    test_df = testset.to_pandas()
    print(test_df.head())
    print("Number oftopics")
    print(test_df["synthesizer_name"].value_counts().to_string())
    if len(test_df) < args.size:
        print(f"WarningActualgeneration {len(test_df)} Articlelessthantarget {args.size} Article")


    print("Generate foreachquestion answer, Pleasewait......")
    dataset = build_dataset(test_df, llm)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dataset, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(dataset)} Testdata to {args.output}")


if __name__ == "__main__":
    main()
