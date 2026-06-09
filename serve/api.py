from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import time
import sys
import os

# Add repo root to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from runtime.agent_executor import MockModel, AgentExecutor, scenarios
from runtime.tools import registry

app = FastAPI(title="Agentic SLM API", description="OpenAI-compatible endpoints for the local Agentic SLM")

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 1024

class ChatCompletionResponseChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionResponseChoice]

@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def create_chat_completion(request: ChatCompletionRequest):
    # Setup mock model
    mock_model = MockModel(scenarios)
    executor = AgentExecutor(model_fn=mock_model, tool_registry=registry, verbose=False)
    
    # Extract latest user message
    user_query = ""
    for msg in reversed(request.messages):
        if msg.role == "user":
            user_query = msg.content
            break
            
    if not user_query:
        raise HTTPException(status_code=400, detail="No user message found")
        
    try:
        # Run agent
        response_text = executor.run(user_query)
        
        return ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time())}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=response_text),
                    finish_reason="stop"
                )
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

def main():
    import uvicorn
    print("🚀 Starting Agentic SLM FastAPI Server on http://localhost:8000")
    uvicorn.run("serve.api:app", host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
