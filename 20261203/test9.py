#使用tool node 完成agent loop的构建



from langgraph.prebuilt import ToolNode

from langgraph.graph import StateGraph,START,END


from langgraph.graph.message import MessagesState

from langgraph.checkpoint.memory import InMemorySaver


from langchain_ollama import ChatOllama

from langchain_core.tools import tool

from pydantic import BaseModel,Field

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from langchain.agents import create_agent




class Weather(BaseModel):
    city: str = Field(description="The city to get the weather of")


@tool(args_schema=Weather)
def get_weather(city: str) -> Weather:
    """获取指定城市的天气信息"""
    return f"{city}的天气是晴天"



tool_list = [get_weather]

#模型绑定工具
llm = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")
model_with_tools = llm.bind_tools(tool_list)

#节点注入工具
tool_node = ToolNode(tools=tool_list)


def chatbot(state: MessagesState):

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful assistant that can answer questions and help with tasks."),
        MessagesPlaceholder(variable_name="messages"),
    ])

    chain = prompt | model_with_tools

    result = chain.invoke(state["messages"])

    return {"messages": [result]}



def continue_to_tool(state: MessagesState):
    if state["messages"][-1].tool_calls:
        return "tool_node"
    else:
        return END


builder = StateGraph(MessagesState)

builder.add_node("chatbot", chatbot)
builder.add_node("tool_node", tool_node)


builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", continue_to_tool,["tool_node", END])
builder.add_edge("tool_node", "chatbot")

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)

result = graph.invoke({"messages": [("user","北京今天天气怎么样？")]},config={"configurable":{"thread_id":"123"}})
print(result["messages"][-1].content)









# if __name__ == "__main__":
#     while True:
#         user_input = input("请输入问题:")
#         result = graph.invoke({"messages": [("user",user_input)]})
#         print(result["messages"][-1].content)



