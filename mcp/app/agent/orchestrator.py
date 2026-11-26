from agent.router import route_question
from rag.qa import answer_question


def run_agent(question: str):

    decision = route_question(question)

    route = decision["route"]

    if route == "RAG":

        answer = answer_question(question)

        return {
            "route": "RAG",
            "answer": answer
        }

    if route == "MCP":

        return {
            "route": "MCP",
            "message": (
                "MCP tool execution will be handled here."
            )
        }

    if route == "BOTH":

        rag_answer = answer_question(question)

        return {
            "route": "BOTH",
            "rag_result": rag_answer,
            "message": (
                "MCP tool execution will be handled here."
            )
        }

    return {
        "error": "Unknown route"
    }