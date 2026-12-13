
from typing import TypedDict

from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_ollama import ChatOllama
from langchain_pinecone import Pinecone as PineconeVectorStore
from langchain_tavily import TavilySearch

from langgraph.graph import StateGraph, START, END


load_dotenv()


# -----------------------------------------
# 1. Initialize Models
# -----------------------------------------

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

ollama_model = ChatOllama(
    model="llama3.2:latest",
    temperature=0
)


# -----------------------------------------
# 2. Initialize Tavily Web Search
# -----------------------------------------

web_search = TavilySearch(
    max_results=5,
    topic="general"
)


# -----------------------------------------
# 3. Initialize Pinecone
# -----------------------------------------

embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

try:
    vector_store = PineconeVectorStore(
        index_name="hrdocumentsv3",
        embedding=embedding_model,
        namespace="hr-document"
    )
except Exception as e:
    print(f"Pinecone initialization warning: {e}")
    vector_store = None


# -----------------------------------------
# 4. Define RAG State
# -----------------------------------------

class RagState(TypedDict):
    question: str
    context: str
    is_relevant: bool
    answer: str
    enriched_question: str
    web_result: str


# -----------------------------------------
# 5. Enhance User Query
# -----------------------------------------

def enhance_query_with_llm(user_query: str) -> str:

    enhancement_prompt = f"""
    You are a query optimization expert for an HR knowledge base.

    Expand the query to improve document retrieval.

    Original query: {user_query}

    Instructions:
    1. Expand abbreviations (PTO = Paid Time Off,
       HR = Human Resources).
    2. Include relevant HR keywords.
    3. Preserve the original meaning.
    4. Return only the enhanced query.
    """

    try:
        response = ollama_model.invoke(enhancement_prompt)
        return response.content.strip()

    except Exception as e:
        print(f"Query enhancement error: {e}")
        return user_query


# -----------------------------------------
# 6. Retrieve Context from Pinecone
# -----------------------------------------

def retrieve_context(query: str, num_results: int = 3) -> str:

    if vector_store is None:
        return "No relevant documents found. (Pinecone index 'hrdocumentsv3' is not available.)"

    retrieved_docs = vector_store.similarity_search_with_score(
        query,
        k=num_results
    )

    if not retrieved_docs:
        return "No relevant documents found."

    results = "\n\n".join(
        f"""
        Score: {score}
        Metadata: {doc.metadata}
        Content: {doc.page_content}
        """
        for doc, score in retrieved_docs
    )

    print("\nRetrieved Context:")
    print(results)

    return results


# -----------------------------------------
# 7. Validate Retrieved Context
# -----------------------------------------

def validate_context(question: str, context: str) -> bool:

    validation_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a strict context relevance validator.

            Determine whether the retrieved context contains
            sufficient information to directly answer the question.

            Return only YES or NO.

            YES: The context contains relevant information
            that can answer the question.

            NO: The context is irrelevant, insufficient,
            or does not contain the required information.
            """
        ),
        (
            "human",
            """
            Question: {question}

            Retrieved Context:
            {context}
            """
        )
    ])

    validation_chain = validation_prompt | llm

    result = validation_chain.invoke({
        "question": question,
        "context": context
    })

    return result.content.strip().upper().startswith("YES")


# -----------------------------------------
# 8. Query Enhancement Node
# -----------------------------------------

def enhance_query_node(state: RagState):

    enriched_question = enhance_query_with_llm(
        state["question"]
    )

    print("\nEnhanced Question:")
    print(enriched_question)

    return {
        "enriched_question": enriched_question
    }


# -----------------------------------------
# 9. Retrieve Node
# -----------------------------------------

def retrieve_node(state: RagState):

    context = retrieve_context(
        state["enriched_question"]
    )

    return {
        "context": context
    }


# -----------------------------------------
# 10. Validate Node
# -----------------------------------------

def validate_node(state: RagState):

    is_relevant = validate_context(
        state["question"],
        state["context"]
    )

    print("\nContext Relevant:", is_relevant)

    return {
        "is_relevant": is_relevant
    }


# -----------------------------------------
# 11. Conditional Routing
# -----------------------------------------

def route_after_validation(state: RagState):

    if state["is_relevant"]:
        print("\nRelevant context found.")
        print("Using Pinecone knowledge base.")

        return "generate_from_context"

    else:
        print("\nNo relevant context found.")
        print("Switching to web search.")

        return "web_search_node"


# -----------------------------------------
# 12. Generate Answer from Pinecone
# -----------------------------------------

def generate_from_context_node(state: RagState):

    answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an HR assistant.

            Answer the user's question using ONLY the
            retrieved HR document context.

            Instructions:
            1. Do not invent information.
            2. If information is missing, mention it.
            3. Provide a clear and accurate answer.
            4. Use the retrieved context as your source.
            """
        ),
        (
            "human",
            """
            Question: {question}

            Retrieved Context:
            {context}

            Generate the answer.
            """
        )
    ])

    answer_chain = answer_prompt | llm

    result = answer_chain.invoke({
        "question": state["question"],
        "context": state["context"]
    })

    return {
        "answer": result.content
    }


# -----------------------------------------
# 13. Web Search Node
# -----------------------------------------

def web_search_node(state: RagState):

    try:
        search_result = web_search.invoke({
            "query": state["question"]
        })

        if isinstance(search_result, str):
            web_result = search_result
        else:
            import json
            web_result = json.dumps(
                search_result,
                ensure_ascii=False,
                default=str
            )

        print("\nWeb Search Results:")
        print(web_result)

        return {
            "web_result": web_result
        }

    except Exception as e:

        print(f"Web search error: {e}")

        return {
            "web_result": "Web search failed. No external results available."
        }


# -----------------------------------------
# 14. Generate Answer from Web Results
# -----------------------------------------

def generate_from_web_node(state: RagState):

    web_answer_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are an HR assistant with web research capabilities.

            Answer the user's question using the provided
            web search results.

            Instructions:
            1. Use the supplied search results as evidence.
            2. Do not invent facts.
            3. If the results are insufficient, say so.
            4. Include source URLs when available.
            5. Clearly distinguish external web information
               from company-specific HR policies.
            """
        ),
        (
            "human",
            """
            Question: {question}

            Web Search Results:
            {web_result}

            Generate a clear and accurate answer.
            """
        )
    ])

    answer_chain = web_answer_prompt | llm

    result = answer_chain.invoke({
        "question": state["question"],
        "web_result": state["web_result"]
    })

    return {
        "answer": result.content
    }


# -----------------------------------------
# 15. Build Adaptive RAG Graph
# -----------------------------------------

workflow = StateGraph(RagState)


# Add Nodes

workflow.add_node(
    "enhance_query",
    enhance_query_node
)

workflow.add_node(
    "retrieve_context",
    retrieve_node
)

workflow.add_node(
    "validate_context",
    validate_node
)

workflow.add_node(
    "generate_from_context",
    generate_from_context_node
)

workflow.add_node(
    "web_search_node",
    web_search_node
)

workflow.add_node(
    "generate_from_web",
    generate_from_web_node
)


# Add Edges

workflow.add_edge(
    START,
    "enhance_query"
)

workflow.add_edge(
    "enhance_query",
    "retrieve_context"
)

workflow.add_edge(
    "retrieve_context",
    "validate_context"
)


# Conditional Edge

workflow.add_conditional_edges(
    "validate_context",
    route_after_validation,
    {
        "generate_from_context": "generate_from_context",
        "web_search_node": "web_search_node"
    }
)


# Final Answer Paths

workflow.add_edge(
    "generate_from_context",
    END
)

workflow.add_edge(
    "web_search_node",
    "generate_from_web"
)

workflow.add_edge(
    "generate_from_web",
    END
)


# -----------------------------------------
# 16. Compile Graph
# -----------------------------------------

adaptive_rag = workflow.compile()


# -----------------------------------------
# 17. Run Adaptive RAG
# -----------------------------------------

def run_adaptive_rag(question: str):

    initial_state = {
        "question": question,
        "context": "",
        "is_relevant": False,
        "answer": "",
        "enriched_question": "",
        "web_result": ""
    }

    result = adaptive_rag.invoke(initial_state)

    print("\n================================")
    print("FINAL ANSWER")
    print("================================")

    print(result["answer"])

    return result


# -----------------------------------------
# 18. Main Execution
# -----------------------------------------

if __name__ == "__main__":

    question = input("\nAsk your HR question: ")

    run_adaptive_rag(question)
