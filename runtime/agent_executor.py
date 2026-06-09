import json
import re
from typing import Callable, Dict, List, Any
import sys
import os

# Add repo root to path to import tools
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from runtime.tools import ToolRegistry, registry as default_registry

class AgentExecutor:
    def __init__(self, model_fn: Callable, tool_registry: ToolRegistry = default_registry, max_iterations: int = 10, verbose: bool = True):
        self.model_fn = model_fn
        self.tool_registry = tool_registry
        self.max_iterations = max_iterations
        self.verbose = verbose

    def run(self, user_query: str) -> str:
        messages = [
            {"role": "system", "content": self.tool_registry.to_system_prompt()},
            {"role": "user", "content": user_query}
        ]
        
        iterations = 0
        while iterations < self.max_iterations:
            if self.verbose:
                print(f"\n--- Iteration {iterations + 1} ---")
            
            response_text = self.model_fn(messages)
            messages.append({"role": "assistant", "content": response_text})
            
            # Parse tags
            thought_match = re.search(r"<thought>(.*?)</thought>", response_text, re.DOTALL)
            tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", response_text, re.DOTALL)
            answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.DOTALL)
            
            if self.verbose and thought_match:
                print(f"\033[93m🤔 Thought: {thought_match.group(1).strip()}\033[0m")
                
            if tool_call_match:
                try:
                    tool_data = json.loads(tool_call_match.group(1).strip())
                    name = tool_data.get("name")
                    arguments = tool_data.get("arguments", {})
                    
                    if self.verbose:
                        print(f"\033[96m🔧 Tool Call: {name}({arguments})\033[0m")
                        
                    result = self.tool_registry.execute(name, arguments)
                    
                    if self.verbose:
                        print(f"\033[92m📋 Observation: {result}\033[0m")
                        
                    messages.append({
                        "role": "tool_response",
                        "content": f"<observation>{result}</observation>"
                    })
                    
                except json.JSONDecodeError:
                    error_msg = "Error: Invalid JSON in tool call."
                    if self.verbose: print(f"\033[91m{error_msg}\033[0m")
                    messages.append({"role": "tool_response", "content": error_msg})
                    
            elif answer_match:
                final_answer = answer_match.group(1).strip()
                if self.verbose:
                    print(f"\n\033[1;97m✅ Final Answer: {final_answer}\033[0m")
                return final_answer
            else:
                if self.verbose:
                    print(f"\n\033[1;97m✅ Direct Answer: {response_text.strip()}\033[0m")
                return response_text.strip()
                
            iterations += 1
            
        return "Error: Max iterations reached without a final answer."

class MockModel:
    def __init__(self, scenarios: Dict[str, List[str]]):
        self.scenarios = scenarios
        self.state: Dict[str, int] = {query: 0 for query in scenarios}

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        user_query = ""
        for msg in messages:
            if msg["role"] == "user":
                user_query = msg["content"]
                
        if user_query in self.scenarios:
            step = self.state.get(user_query, 0)
            if step < len(self.scenarios[user_query]):
                response = self.scenarios[user_query][step]
                self.state[user_query] = step + 1
                return response
            return "<answer>I have no more scripted steps.</answer>"
        return "<answer>I don't know how to respond to that.</answer>"

# Pre-scripted responses for the mock model
scenarios = {
    "What's the weather like in Paris?": [
        "<thought>I should check the weather in Paris.</thought>\n<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>",
        "<thought>The weather is sunny and 22 degrees.</thought>\n<answer>The weather in Paris is currently 22 degrees and sunny.</answer>"
    ],
    "What is 25 * 42?": [
        "<thought>I need to calculate 25 multiplied by 42.</thought>\n<tool_call>{\"name\": \"calculator\", \"arguments\": {\"expression\": \"25 * 42\"}}</tool_call>",
        "<thought>The result is 1050.</thought>\n<answer>25 multiplied by 42 is 1050.</answer>"
    ],
    "Can you search the knowledge base for 'Python' and remind me to study it in 30 minutes?": [
        "<thought>First, I will search the knowledge base for Python.</thought>\n<tool_call>{\"name\": \"search_knowledge_base\", \"arguments\": {\"query\": \"Python\"}}</tool_call>",
        "<thought>Now I will set a reminder to study it.</thought>\n<tool_call>{\"name\": \"create_reminder\", \"arguments\": {\"message\": \"Study Python\", \"minutes\": 30}}</tool_call>",
        "<thought>Both tasks are complete.</thought>\n<answer>I found that Python was created by Guido van Rossum. I have also set a reminder for you to study it in 30 minutes.</answer>"
    ]
}

if __name__ == "__main__":
    mock_model = MockModel(scenarios)
    executor = AgentExecutor(model_fn=mock_model)
    
    print("================================================================")
    print("  Agentic ReAct Executor Demo")
    print("================================================================\n")
    
    for query in scenarios.keys():
        print(f"\n🗣️  User Query: {query}")
        executor.run(query)
