
#分发

from langgraph.types import Send

from langgraph.graph import StateGraph,START,END

from typing import TypedDict,Annotated
from operator import add


class State(TypedDict):
    subject: list[str]  #主题 [cats,dogs]
    jokes: Annotated[list[str],add]




def generate_joke(state: State):
    return {"jokes": [f"Joke about {state['subject']}"]}



#定义条件边

def continue_to_jokes(state: State):
    result = []

    for s in state['subject']:
        result.append(Send("generate_joke", {"subject": s}))
    

    return result



builder = StateGraph(State)


builder.add_node("generate_joke", generate_joke)
builder.add_conditional_edges(START, continue_to_jokes)
builder.add_edge("generate_joke", END)


graph = builder.compile()

print(graph.invoke({"subject": ["cats", "dogs"]}))











