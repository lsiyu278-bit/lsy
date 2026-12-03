from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage,MessagesState


#追加列表中的元素

class State(TypedDict):
    data_list: Annotated[list, add]
    messages: Annotated[list[AnyMessage], add_messages]


def chatbot(state: State) -> State:
    return {"messages": [3]}


graph = StateGraph(State)

graph.add_node("chatbot", chatbot)
graph.add_edge(START, "chatbot")
graph.add_edge("chatbot", END)

result = graph.compile()


if __name__ == "__main__":
    response = result.invoke({"messages": [2]})
    print(response)