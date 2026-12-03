from langgraph.graph import StateGraph,START,END

from langgraph.checkpoint.memory import InMemorySaver

from langgraph.graph.message import MessagesState


from langchain_ollama import ChatOllama


model = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")



def chatbot(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}



builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

checkpoint = InMemorySaver()

graph = builder.compile(checkpointer=checkpoint)

print(graph.invoke({"messages": [("user","我叫张三你叫啥名字？")]},config={"configurable":{"thread_id":"123"}}))

print(graph.invoke({"messages": [("user","我叫啥名字？")]},config={"configurable":{"thread_id":"456"}}))

