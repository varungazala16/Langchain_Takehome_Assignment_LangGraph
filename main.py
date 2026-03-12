import sys
from langchain_core.messages import HumanMessage
from agent import create_agent
from evaluate import evaluate_report
from dotenv import load_dotenv
import warnings

warnings.filterwarnings("ignore")
load_dotenv()

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py <query>")
        sys.exit(1)
        
    query = sys.argv[1]
    
    agent = create_agent()
    
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "max_results": 3,
        "search_tool": "tavily", # Toggle between "tavily" and "exa"
        "model_name": "gpt-4o",
        "system_prompt": "You are an expert researcher. Write a highly detailed report grounded only in the provided context.",
        "report_structure": "Format in Markdown. Include an Executive Summary, Key Findings, Detailed Analysis with inline citations, Conclusion, and a Sources References list."
    }
    
    print("Running deep research agent...")
    
    report = ""
    context = ""
    
    # Stream the graph execution to provide real-time updates
    for output in agent.stream(initial_state):
        if "plan" in output:
            print("=> Agent is planning sub-queries...")
        elif "search" in output:
            print(f"=> Agent is searching the web using {initial_state['search_tool']}...")
            context = output["search"].get("search_context", "")
        elif "generate_report" in output:
            print("=> Agent is writing the final report...")
            report = output["generate_report"].get("report", "")
            
    print("\n" + "="*50)
    print("RESEARCH REPORT")
    print("="*50)
    print(report)
    print("="*50 + "\n")
    
    print("Evaluating report with Ragas...")
    eval_result = evaluate_report(query, context, report)
    
    print("\nEVALUATION RESULTS:")
    print(eval_result)

if __name__ == "__main__":
    main()
