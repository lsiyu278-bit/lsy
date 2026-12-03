from langgraph.graph import StateGraph,START,END


# pip install langgraph-checkpoint-mysql

# pip install langgraph-checkpoint-redis
from langgraph.checkpoint.redis import RedisSaver

from langgraph.graph.message import MessagesState


from langchain_ollama import ChatOllama


model = ChatOllama(model="qwen3.5:9b", base_url="http://192.168.1.105:11434")


db_url = "redis://192.168.2.197:6379/0"


def chatbot(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}



builder = StateGraph(MessagesState)
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)







with RedisSaver.from_conn_string(db_url) as checkpointer:
    checkpointer.setup()  #创建索引

    graph = builder.compile(checkpointer=checkpointer)



    result = graph.invoke({"messages": [("user","我叫张三你叫啥名字？")]},config={"configurable":{"thread_id":"123"}})

    print(result)







