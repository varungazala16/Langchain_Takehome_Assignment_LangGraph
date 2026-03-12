import operator
from typing import Annotated, TypedDict, List
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from tavily import TavilyClient
import os
import concurrent.futures
from dotenv import load_dotenv

load_dotenv()

class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], operator.add]
    query: str
    search_queries: List[str]
    search_context: str
    report: str
    max_results: int
    model_name: str
    system_prompt: str
    report_structure: str
    search_tool: str

from exa_py import Exa

def plan_node(state: AgentState):
    messages = state.get("messages", [])
    if messages and isinstance(messages[-1], HumanMessage):
        query = messages[-1].content
    else:
        query = state.get("query", "")

    model_name = state.get("model_name", "gpt-4o")
    llm = ChatOpenAI(model=model_name, temperature=0)

    prompt = f"Decompose the following complex research topic into exactly 3 highly specific search engine queries.\nTopic: {query}\n\nOutput only the 3 queries, separated by newlines, with absolutely no numbering or extra text."
    response = llm.invoke([HumanMessage(content=prompt)])
    
    queries = [q.strip() for q in response.content.split("\n") if q.strip()]
    # Fallback if parsing fails
    if not queries:
        queries = [query]
        
    return {"search_queries": queries, "query": query}

def search_node(state: AgentState):
    queries = state.get("search_queries", [])
    if not queries:
        queries = [state.get("query", "")]

    max_results = state.get("max_results", 3)
    search_tool = state.get("search_tool", "tavily").lower()

    context = ""

    def search_exa(q):
        try:
            exa_client = Exa(api_key=os.getenv("EXA_API_KEY"))
            response = exa_client.search_and_contents(q, type="auto", num_results=max_results, text=True)
            res_context = ""
            for res in response.results:
                clean_text = " ".join(res.text.split())[:2000] 
                res_context += f"URL: {res.url}\nContent: {clean_text}\n\n"
            return res_context
        except Exception:
            return ""

    def search_tavily(q):
        try:
            tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
            response = tavily_client.search(query=q, search_depth="advanced", max_results=max_results, include_raw_content=False)
            res_context = ""
            for res in response.get("results", []):
                clean_text = " ".join(res['content'].split())
                res_context += f"URL: {res['url']}\nContent: {clean_text}\n\n"
            return res_context
        except Exception:
            return ""

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        if search_tool == "exa":
            results = executor.map(search_exa, queries)
        else:
            results = executor.map(search_tavily, queries)
            
        for result in results:
            context += result
        
    return {"search_context": context}

def report_node(state: AgentState):
    query = state.get("query", "")
    context = state.get("search_context", "")

    model_name = state.get("model_name", "gpt-4o")
    system_prompt = state.get("system_prompt", "Write a comprehensive report based on the context.")
    report_structure = state.get("report_structure", "Ensure the report is well-structured and easy to read.")
    
    prompt = f"Topic: {query}\n\nContext:\n{context}\n\nInstructions:\n{system_prompt}\n\nStructure:\n{report_structure}"
    
    llm = ChatOpenAI(model=model_name, temperature=0)
    response = llm.invoke([HumanMessage(content=prompt)])
    
    return {"report": response.content, "messages": [AIMessage(content=response.content)]}

def create_agent():
    workflow = StateGraph(AgentState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("search", search_node)
    workflow.add_node("generate_report", report_node)
    
    workflow.set_entry_point("plan")
    workflow.add_edge("plan", "search")
    workflow.add_edge("search", "generate_report")
    workflow.add_edge("generate_report", END)
    return workflow.compile()
