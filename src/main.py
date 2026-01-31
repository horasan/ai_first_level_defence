from app_graph.graph import GRAPH_ROUTER
from app_graph.graph_state import WFGraphState
import typer
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os
from openai import OpenAI
from uuid import uuid4
from app_tracing.app_tracing import TracingUtils

gr = GRAPH_ROUTER
tracing_utils = TracingUtils()

print(gr.get_graph().print_ascii())
USER_NAME = "John"
BOT_NAME = "minusten"

def typer_main_old():

    wf_router_config = {
    "configurable": {"thread_id": "1001"}
    }

    b_s = {
        "messages":[],
        "validation_steps":[]
        }

    while True:
        user_input = typer.prompt(USER_NAME)

        if user_input.lower() in ["exit", "quit"]:
            typer.echo(f"{BOT_NAME}: Bye ...")
            break

        human_message = HumanMessage(content = user_input)
        b_s["messages"].append(human_message)

        bot_reply = "-----"
        
        gr_response = gr.invoke(input=b_s, config=wf_router_config)
        
        bot_reply = gr_response["messages"][-1].content
   
        typer.echo(f"{BOT_NAME}: {bot_reply}")

def typer_main():

    tracing_langfuse_client = tracing_utils.get_tracing_client()
    tracing_langfuse_callback_handler = tracing_utils.get_tracing_callback_handler()
    tracing_trace_id = tracing_utils.get_tracing_trace_id()

    while True:
        
        # Start with new thread_id
        thread_id = str(uuid4())
        wf_config = {
            "configurable": {"thread_id": thread_id},
            "callbacks": [tracing_langfuse_callback_handler]
        }

        # initialize full graph state
        b_s = {
            "messages":[],
            "validation_steps":[]
        }

        user_input = typer.prompt(USER_NAME)
        if user_input.lower() in ["exit", "quit"]:
            typer.echo(f"{BOT_NAME}: You can trace the chat with trace_id: {tracing_trace_id} . \nBye ...")
            break
        
        with tracing_langfuse_client.start_as_current_span(
            name=f"{BOT_NAME}-agent",
            trace_context={"trace_id":tracing_trace_id}
            ) as span:
            span.update_trace(input=user_input)

            human_message = HumanMessage(content = user_input)
            b_s["messages"].append(human_message)

            bot_reply = "-----"
            
            gr_response = gr.invoke(input=b_s, config=wf_config)
            
            bot_reply = gr_response["messages"][-1].content
    
            typer.echo(f"{BOT_NAME}: {bot_reply}")

            span.update_trace(input=bot_reply)

if __name__ == "__main__":
    typer.run(typer_main)

