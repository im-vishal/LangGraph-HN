from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
import httpx

load_dotenv()

llm = ChatOpenAI(http_client=httpx.Client(verify=False))


class BasicChatState(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: BasicChatState):
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(BasicChatState)

graph.add_node("chatbot", chatbot)

graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

app = graph.compile()

while True:
    try:
        user_input = input("User: ")
        if user_input.lower() in ["exit", "quit", "end"]:
            break
        response = app.invoke({"messages": [HumanMessage(content=user_input)]})
        print(f"Bot: {response['messages'][-1].content}")
    except KeyboardInterrupt:
        print("\nExiting chatbot.")
        break
    except Exception as e:
        print(f"An error occurred: {e}")
