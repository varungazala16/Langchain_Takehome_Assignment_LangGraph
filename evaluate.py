from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy
from langchain_openai import ChatOpenAI

def evaluate_report(query: str, context: str, report: str):
    data = {
        "question": [query],
        "answer": [report],
        "contexts": [[context]],
    }
    dataset = Dataset.from_dict(data)
    
    # Explicitly passing the LLM to Ragas to avoid the InstructorLLM wrapper issue in recent versions
    # I faced this error of InstructorLLM so thought of passing it Ragas to mitigate that issue. 
    evaluator_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=evaluator_llm
    )
    return result
