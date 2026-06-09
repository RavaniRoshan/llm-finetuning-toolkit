import gradio as gr
import sys
import os
import json
import time
import re

# Add repo root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from runtime.agent_executor import MockModel, scenarios
from runtime.tools import registry

def agent_chat(user_message, history):
    mock_model = MockModel(scenarios)
    
    messages = [
        {"role": "system", "content": registry.to_system_prompt()},
        {"role": "user", "content": user_message}
    ]
    
    iterations = 0
    full_output = ""
    
    while iterations < 10:
        response_text = mock_model(messages)
        messages.append({"role": "assistant", "content": response_text})
        
        thought_match = re.search(r"<thought>(.*?)</thought>", response_text, re.DOTALL)
        tool_call_match = re.search(r"<tool_call>(.*?)</tool_call>", response_text, re.DOTALL)
        answer_match = re.search(r"<answer>(.*?)</answer>", response_text, re.DOTALL)
        
        if thought_match:
            full_output += f"🤔 **Thought:** {thought_match.group(1).strip()}\n\n"
            yield full_output
            time.sleep(0.5)
            
        if tool_call_match:
            try:
                tool_data = json.loads(tool_call_match.group(1).strip())
                name = tool_data.get("name")
                arguments = tool_data.get("arguments", {})
                
                full_output += f"🔧 **Tool Call:** `{name}({json.dumps(arguments)})`\n\n"
                yield full_output
                
                result = registry.execute(name, arguments)
                
                full_output += f"📋 **Observation:** {result}\n\n"
                yield full_output
                time.sleep(0.5)
                
                messages.append({
                    "role": "tool_response",
                    "content": f"<observation>{result}</observation>"
                })
            except Exception as e:
                messages.append({"role": "tool_response", "content": f"Error: {e}"})
                
        elif answer_match:
            full_output += f"✅ **Answer:** {answer_match.group(1).strip()}\n"
            yield full_output
            break
        else:
            full_output += f"✅ **Answer:** {response_text.strip()}\n"
            yield full_output
            break
            
        iterations += 1

with gr.Blocks() as demo:
    gr.Markdown(
        """
        # 🤖 Agentic SLM Toolkit — UI Playground
        Interact with your fine-tuned ReAct Agent. Watch as it reasons, calls local python tools, and formulates an answer.
        *(Note: Currently running in Mock Mode using pre-scripted scenarios for offline dev).*
        """
    )
    
    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.ChatInterface(
                fn=agent_chat,
                examples=list(scenarios.keys()),
                title="Agent Chat",
                description="Ask a question and watch the agent's thought process.",
            )
        with gr.Column(scale=1):
            gr.Markdown("### 🛠️ Available Tools")
            tools_list = registry.schemas.values()
            for t in tools_list:
                with gr.Accordion(t["name"], open=False):
                    gr.Markdown(f"**Description:** {t['description']}")
                    gr.Markdown("**Parameters:**")
                    gr.JSON(t["parameters"])

def main():
    print("🚀 Starting Agentic SLM Gradio UI on http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, share=True, theme=gr.themes.Soft(primary_hue="indigo"))

if __name__ == "__main__":
    main()
