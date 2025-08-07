from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import InMemorySaver
import httpx

load_dotenv()

memory = InMemorySaver()

llm = ChatOpenAI(http_client=httpx.Client(verify=False))


class BasicChatBot(TypedDict):
    messages: Annotated[list, add_messages]


def chatbot(state: BasicChatBot):
    return {"messages": [llm.invoke(state["messages"])]}


graph = StateGraph(BasicChatBot)

graph.add_node("chatbot", chatbot)

graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

app = graph.compile(checkpointer=memory)

CONFIG = {"configurable": {"thread_id": 1}}

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break

    response = app.invoke(
        {"messages": [HumanMessage(content=user_input)]}, config=CONFIG
    )

    print(
        "Bot:", response["messages"][-1].content
    )  # Print the last message from the bot
