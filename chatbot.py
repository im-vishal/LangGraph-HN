from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, START, END, add_messages
from langchain_core.messages import AIMessage, HumanMessage
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode
import httpx

load_dotenv()

llm = ChatOpenAI(http_client=httpx.Client(verify=False))

search_tool = TavilySearch(max_results=2)
tools = [search_tool]

llm_with_tools = llm.bind_tools(tools=tools)

class BasicChatBot(TypedDict):
    messages: Annotated[list, add_messages]

def chatbot(state: BasicChatBot):
    return {
        'messages': [llm_with_tools.invoke(state['messages'])]
    }

def tools_router(state: BasicChatBot):
    last_msg = state['messages'][-1]

    if (hasattr(last_msg, "tool_calls") and len(last_msg.tool_calls) > 0):
        return "tool_node"
    else:
        return END
    
tool_node = ToolNode(tools=tools)

graph = StateGraph(BasicChatBot)

graph.add_node('chatbot', chatbot)
graph.add_node('tools', tool_node)

graph.add_edge(START, 'chatbot')
graph.add_conditional_edges('chatbot', tools_router)
graph.add_edge('tools', 'chatbot')

app = graph.compile()

while True:
    user_input = input("User: ")
    if (user_input in ["exit", "end"]):
        break
    else:
        result = app.invoke({
            'messages': [HumanMessage(content=user_input)]
        })

        print(result)