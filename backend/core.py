import os
from typing import Any, Dict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.messages import ToolMessage
from langchain.tools import  tool
from langchain_pinecone import PineconeVectorStore
from langchain_ollama import OllamaEmbeddings

load_dotenv()

embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
)
vectorstore = PineconeVectorStore(
    index_name="langchain-docs", embedding=embeddings
)

model = init_chat_model("llama3.2",model_provider="ollama")

@tool(response_format="content_and_artifact")
def retrieve_context(query:str):
    """Retrieve relevent documentation to help answer the user queries about langchain."""
    retrieved_docs = vectorstore.as_retriever().invoke(query,k=4)
   
    # Serialize documents for the model
    serialized = "\n\n".join(
        (f"Source: {doc.metadata.get('source', 'Unknown')}\n\nContent: {doc.page_content}")
        for doc in retrieved_docs
    )
    
    # Return both serialized content and raw documents
    return serialized, retrieved_docs

def run_llm(query: str) -> Dict[str, Any]:
    """
    Run the RAG pipeline to answer a query using retrieved documentation.
    
    Args:
        query: The user's question
        
    Returns:
        Dictionary containing:
            - answer: The generated answer
            - context: List of retrieved documents
    """
    # Create the agent with retrieval tool
    system_prompt = (
        "You are a helpful AI assistant that answers questions about LangChain documentation. "
        "You have access to a tool that retrieves relevant documentation. "
        "Use the tool to find relevant information before answering questions. "
        "Always cite the sources you use in your answers. "
        "If you cannot find the answer in the retrieved documentation, say so."
    )
    
    agent = create_agent(model, tools=[retrieve_context], system_prompt=system_prompt)
    
    # Build messages list
    messages = [{"role": "user", "content": query}]
    
    # Invoke the agent
    response = agent.invoke({"messages": messages})
    print("\n========== FULL RESPONSE ==========")
    print(response)

    print("\n========== ALL MESSAGES ==========")

    for i, message in enumerate(response["messages"]):
       print(f"\nMessage {i}")
       print("Type:", type(message))
       print("Content:", message.content)

    if isinstance(message, ToolMessage):
        print("Tool Name:", message.name)
        print("Artifact:", message.artifact)
    
    # Extract the answer from the last AI message
    answer = response["messages"][-1].content

    context_docs = []
    for message in response["messages"]:
        # Check if this is a ToolMessage with artifact
        if isinstance(message, ToolMessage) and hasattr(message, "artifact"):
            # The artifact should contain the list of Document objects
            if isinstance(message.artifact, list):
                context_docs.extend(message.artifact)
    
    return {
        "answer": answer,
        "context": context_docs
    }

if __name__ == '__main__':
    result = run_llm(query="what are deep agents?")
    print(result)