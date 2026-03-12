from agent import create_agent
app = create_agent()
app.get_graph().draw_mermaid_png(output_file_path="graph.png")