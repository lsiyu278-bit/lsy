from langgraph.graph import StateGraph, START, END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage,MessagesState
from langchain_core.messages import HumanMessage,AIMessage


# class State(TypedDict):
#     foo : Annotated[list[int], add]



# def node1(state: State) -> State:
#     return {"foo": [state["foo"][-1] + 1]}

# def node2(state: State) -> State:
#     return {"foo": [state["foo"][-1] + 2]}

# def node3(state: State) -> State:
#     return {"foo": [state["foo"][-1] + 3]}


# graph = StateGraph(State)

# graph.add_node("node1", node1)
# graph.add_node("node2", node2)
# graph.add_node("node3", node3)
# graph.add_edge(START, "node1")
# graph.add_edge(START, "node2")
# graph.add_edge("node1", "node3")
# graph.add_edge("node2", "node3")
# graph.add_edge("node3", END)  


# result = graph.compile()

# if __name__ == "__main__":
#     response = result.invoke({"foo": [0]})
#     print(response)


class State(TypedDict):
    messages: Annotated[list, add]


def node0(state: State) -> State:
    return {"messages": ["node0"]}

def node1(state: State) -> State:
    return {"messages": ["node1"]}

def node2(state: State) -> State:
    return {"messages": ["node2"]}

def node3(state: State) -> State:
    return {"messages": ["node3"]}


def node4(state: State) -> State:
    return {"messages": ["node4"]}


graph = StateGraph(State)

graph.add_node("node1", node1)
graph.add_node("node2", node2)
graph.add_node("node3", node3)
graph.add_node("node4", node4)
graph.add_node("node0", node0)

graph.add_edge(START, "node0")
graph.add_edge("node0", "node1")
graph.add_edge("node1", "node4")
graph.add_edge("node0", "node2")
graph.add_edge("node4", "node3")
graph.add_edge("node2", "node3")
graph.add_edge("node3", END)  


result = graph.compile()

if __name__ == "__main__":
    response = result.invoke({"messages": ["hello"]})
    print(response)