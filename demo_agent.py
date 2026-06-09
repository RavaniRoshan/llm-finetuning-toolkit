import os
import sys

def main():
    print("================================================================")
    print("  🚀 AGENTIC SLM BUILDER TOOLKIT DEMO")
    print("================================================================")
    
    print("\n[1/2] Generating Synthetic Data...")
    sys.path.append(os.path.abspath(os.path.dirname(__file__)))
    from data.agent_data_synthesizer import main as synthesize_data
    synthesize_data()
    
    print("\n[2/2] Running ReAct Agent Executor (Mock Mode)...")
    from runtime.agent_executor import MockModel, AgentExecutor, scenarios
    mock_model = MockModel(scenarios)
    executor = AgentExecutor(model_fn=mock_model)
    
    for query in scenarios.keys():
        print(f"\n🗣️  User Query: {query}")
        executor.run(query)

if __name__ == "__main__":
    main()
