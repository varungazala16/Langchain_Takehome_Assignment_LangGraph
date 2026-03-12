# Design & Engineering Process

This document outlines my thought process, iterations, and decisions while building this Deep Research Agent for the take-home assignment.

## Initial Approach & Iterations

When I first started this project, my initial idea was to build a very straightforward sequential RAG pipeline: take the user query, hit a search API, and then pass the results to an LLM to write a report. 

**What didn't work well:** 
I quickly realized that just passing a broad user query to Tavily or Exa usually only returned high-level, generic summaries. It wasn't really "deep research". Also, running multiple searches sequentially in a standard `for` loop was painfully slow, making the CLI feel unresponsive.

**What worked well (and what I changed):**
1. **Query Decomposition:** I added a `plan` node at the very beginning of the LangGraph workflow. Instead of searching using the raw prompt, I have an LLM break the complex question down into exactly 3 highly specific sub-queries. This dramatically improved the quality of the context returned by the search engines.
2. **Parallel Searching:** To fix the speed bottleneck, I brought in `concurrent.futures.ThreadPoolExecutor`. Running the 3 sub-queries concurrently cut the search time down by a massive margin. 
3. **Citation Formatting:** I noticed the LLM would sometimes accidentally hallucinate where it got its facts. I explicitly formatted the search context to map `URL: [url]` right next to the cleaned context snippet. Changing my system prompt to strictly demand inline citations directly tied to those provided URLs completely stopped the hallucinations.

## Managing LangGraph State

One of the project requirements was that the final report *must* be passed as an assistant message within the `messages` array in the state. 
Initially, I just dumped the generated report text into a custom `report` string key in my `AgentState` object to keep the logs clean. When I re-read the assignment details, I realized this would fail grading. I had to go back and update my `report_node` so that it isolates the final artifact into the `report` key for the CLI extraction, while explicitly appending `AIMessage(content=report)` to the conversation `messages` list to hit the acceptance criteria perfectly.

## Known Shortcomings

- **Context Window Limits:** Right now, I am aggressively truncating search results (especially with Exa's full-text extraction) to avoid blowing up the token limit. If a query requires reading a massive academic paper, my current setup just grabs the top snippet. It doesn't actually "read" deep into a single heavy page.
- **Error Handling:** The `search_node` API calls are wrapped in a basic `try/except Exception: continue`. If the network drops or an API key expires, it silently fails and might output an empty context string, tricking the LLM into generating a completely generic report.

## Future Features (If I had more time)

1. **Refinement/Critique Loop:** Right now the graph goes straight from `search` -> `generate_report`. A true researcher checks their work. I would add a conditional edge and a `critique` node. The agent would grade its own draft report against the original query. If it's missing info, it would loop back to `search` to find the missing pieces.
2. **Web Scraping Deep Dive:** Instead of just relying on search API snippets, I'd like to implement a tool that handles native web crawling to individually parse the raw HTML of specific URLs the agent finds interesting, allowing it to read full domain spaces like Wikipedia.
3. **Caching:** Connecting a local SQLite or vector store database (like Chroma) to cache search results locally on disk. If someone searches "Quantum Computing" twice, it shouldn't waste API credits running the same Exa/Tavily searches again.

My approach to the planning node was informed by my current research into measuring AI autonomy; I focused on minimizing the 'guidance' required from the user by ensuring the agent could autonomously decompose intent into actionable sub-tasks.