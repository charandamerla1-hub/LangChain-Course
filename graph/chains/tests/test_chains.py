from dotenv import load_dotenv
load_dotenv()

from pprint import pprint
from graph.chains.tests.retrieval_grader import GradeDocuments,retriever_grader
from ingestion import retriever
from graph.chains.tests.generation import generation_chain
from graph.chains.tests.hallucination_grader import GradeHallucinations, hallucination_grader
from graph.chains.tests.router import question_router, RouteQuery

def test_retrieval_grader_answer_yes() -> None:
    question = "agent memory"
    docs =  retriever.invoke(question)
    doc_txt = docs[1].page_content

    res: GradeDocuments = retriever_grader.invoke(
        {"question": question,"document":doc_txt}
    )    
    assert res.binary_score == "yes"

def test_retrival_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    doc_txt = docs[1].page_content

    res: GradeDocuments = retriever_grader.invoke(
        {"question": "how to make pizaa", "document": doc_txt}
    )

    assert res.binary_score == "no"

def test_generation_chain() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    generation = generation_chain.invoke({"context": docs, "question": question})
    pprint(generation)

def test_hallucination_grader_answer_yes() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)

    generation = generation_chain.invoke({"context": docs, "question": question})
    res: GradeHallucinations = hallucination_grader.invoke(
        {"documents": docs, "generation": generation}
    )
    assert res.binary_score


def test_hallucination_grader_answer_no() -> None:
    question = "agent memory"
    docs = retriever.invoke(question)
    print("\n--- RETRIEVED DOCUMENTS ---")

    for i, doc in enumerate(docs):
       print(f"\nDocument {i + 1}:")
       print(doc.page_content[:500])

    res: GradeHallucinations = hallucination_grader.invoke(
        {
            "documents": docs,
            "generation": "In order to make pizza we need to first start with the dough",
        }
    )
    assert not res.binary_score


def test_router_to_vectorstore() -> None:
    question = "agent memory"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "vectorstore"


def test_router_to_websearch() -> None:
    question = "how to make chicken biryani"

    res: RouteQuery = question_router.invoke({"question": question})
    assert res.datasource == "websearch"
