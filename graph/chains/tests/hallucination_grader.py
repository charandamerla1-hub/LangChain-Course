from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableSequence
from langchain_ollama import ChatOllama

llm = ChatOllama(model="qwen3:4b",temperature=0)


class GradeHallucinations(BaseModel):
    """Binary score for hallucination present in generation answer."""

    binary_score: bool = Field(
        description="Answer is grounded in the facts, 'yes' or 'no'"
    )


structured_llm_grader = llm.with_structured_output(GradeHallucinations)

system = """You are a strict grader assessing whether an LLM generation
is supported by the retrieved documents.

Return True or False.

Rules:
1. Return True ONLY when the generated answer is supported by the
   retrieved documents.
2. Return False if the answer contains information not supported
   by the retrieved documents.
3. Return False if the answer discusses a completely unrelated topic.
4. Use ONLY the retrieved documents. Do not use your general knowledge.
5. When the documents do not provide evidence for the answer, return False.

Examples:

Documents: Information about agent memory, memory streams and retrieval.
Answer: Generative agents use memory streams to store past experiences.
Score: True.

Documents: Information about agent memory, memory streams and retrieval.
Answer: In order to make pizza we need to first start with the dough.
Score: False.

Be strict. Do not mark an answer as True just because it sounds correct.
"""

hallucination_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system),
        ("human", "Set of facts: \n\n {documents} \n\n LLM generation: {generation}"),
    ]
)

hallucination_grader: RunnableSequence = hallucination_prompt | structured_llm_grader