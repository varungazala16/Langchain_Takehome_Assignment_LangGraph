# LangGraph Deep Research Agent

A powerful, entirely autonomous deep research agent built using [LangGraph](https://langchain-ai.github.io/langgraph/). It programmatically dissects complex questions, iteratively executes parallel web queries, filters for clean text context, and produces visually stunning, fully-cited research reports—evaluated autonomously using the Ragas library.

<p align="center">
  <img src="graph.png" alt="LangGraph Architecture Agent Workflow Diagram" width="500"/>
  <br>
  <em>Graph generated programmatically using LangGraph's get_graph().draw_mermaid_png() to visualize the agent's state transitions.</em>
</p>

## Overview

The agent executes across a 3-node LangGraph cyclic workflow:
1. **`plan`**: Takes a complex user query and utilizes an OpenAI LLM to decompose the topic into `N` specific search queries.
2. **`search`**: Accepts the decomposed search queries and executes them simultaneously utilizing highly parallelized `ThreadPoolExecutor` threads. Users can natively toggle between **Exa** API and **Tavily** API for backend fetching. It strictly enforces URL citations.
3. **`generate_report`**: Accepts the aggregated snippets via the `AgentState` context dictionary and uses an LLM to generate a synthesized markdown report.

The output report natively tracks LangGraph state inside an `AIMessage` history and automatically undergoes statistical Ragas evaluations scoring the system against **Faithfulness** and **Answer Relevancy**.

## 🚀 Setup Instructions

1. **Clone the repository and move to directory:**
   ```bash
   git clone <your-repo>
   cd Langchain_Assignment
   ```

2. **Initialize a Virtual Environment & Install Dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Update the `.env` file in the root directory with your API keys:
   ```env
   OPENAI_API_KEY=your-openai-api-key
   TAVILY_API_KEY=your-tavily-api-key
   EXA_API_KEY=your-exa-api-key
   ```

## 🛠️ Execution & Configurations

Run the agent dynamically via the terminal. It strictly utilizes streaming output (`agent.stream()`) to give progress updates (e.g., *"Agent is planning sub-queries..."*).

```bash
python main.py "The state of Quantum Computing in 2026"
```

### Configurable Preferences
You can quickly modify the agent behavior inside the `initial_state` variable within `main.py`:

```python
initial_state = {
    "messages": [HumanMessage(content=query)],
    "max_results": 3,
    "search_tool": "tavily", # Toggle between "tavily" and "exa"
    "model_name": "gpt-4o",
    "system_prompt": "You are an expert researcher. Write a highly detailed report grounded only in the provided context.",
    "report_structure": "Format in Markdown. Include an Executive Summary, Key Findings, Detailed Analysis with inline citations, Conclusion, and a Sources References list."
}
```

## 🧠 Evaluation

After generating the markdown report, `evaluate.py` will autonomously process the original query, the aggregated web context strings, and the AI's final system report against **Ragas**. It checks to verify the AI did not hallucinate (`Faithfulness`) and addressed the exact question (`Answer Relevancy`) natively inside the terminal!
