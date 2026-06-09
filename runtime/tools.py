import inspect
import json
from datetime import datetime
from typing import Any, Callable, Dict, get_type_hints

class ToolRegistry:
    """A singleton-like registry for agent tools."""
    
    def __init__(self):
        self.tools: Dict[str, Callable] = {}
        self.schemas: Dict[str, Dict[str, Any]] = {}

    def register(self, func: Callable):
        name = func.__name__
        self.tools[name] = func
        self.schemas[name] = self._generate_schema(func)
        return func

    def _generate_schema(self, func: Callable) -> Dict[str, Any]:
        doc = inspect.getdoc(func) or ""
        hints = get_type_hints(func)
        sig = inspect.signature(func)
        
        properties = {}
        required = []
        for param_name, param in sig.parameters.items():
            if param_name == 'return': continue
            param_type = "string"
            if param_name in hints:
                if hints[param_name] == int: param_type = "integer"
                elif hints[param_name] == float: param_type = "number"
                elif hints[param_name] == bool: param_type = "boolean"
            
            properties[param_name] = {"type": param_type, "description": f"Parameter {param_name}"}
            if param.default == inspect.Parameter.empty:
                required.append(param_name)
                
        return {
            "name": func.__name__,
            "description": doc.split('\n')[0] if doc else "No description provided.",
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required
            }
        }

    def execute(self, name: str, arguments: Dict[str, Any]) -> str:
        if name not in self.tools:
            return f"Error: Tool '{name}' not found."
        try:
            return str(self.tools[name](**arguments))
        except Exception as e:
            return f"Error executing '{name}': {str(e)}"

    def to_system_prompt(self) -> str:
        tools_str = json.dumps(list(self.schemas.values()), indent=2)
        return (
            "You are a helpful AI assistant with access to tools.\n"
            "You must use them to gather information before answering.\n\n"
            "Tools available:\n"
            f"{tools_str}\n\n"
            "Format your responses exactly as follows:\n"
            "To reason: <thought>Your thinking here</thought>\n"
            "To call a tool: <tool_call>{\"name\": \"tool_name\", \"arguments\": {\"arg1\": \"value1\"}}</tool_call>\n"
            "To answer the user finally: <answer>Your final answer</answer>\n"
        )

registry = ToolRegistry()

def tool(func: Callable):
    """Decorator to register a function as a tool."""
    return registry.register(func)

@tool
def calculator(expression: str) -> str:
    """Evaluates a mathematical expression safely."""
    try:
        # Basic safe eval wrapper for demonstration
        allowed_names = {"__builtins__": None}
        return str(eval(expression, allowed_names, {}))
    except Exception as e:
        return f"Math error: {e}"

@tool
def get_current_time() -> str:
    """Returns the current date and time."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@tool
def get_weather(city: str) -> str:
    """Returns mock weather for a given city."""
    return json.dumps({"temperature": 22, "condition": "Sunny", "city": city})

@tool
def search_knowledge_base(query: str) -> str:
    """Searches a mock knowledge base."""
    return f"Found results for '{query}': 1. The capital of France is Paris. 2. Python was created by Guido van Rossum."

@tool
def create_reminder(message: str, minutes: int) -> str:
    """Creates a reminder."""
    return f"Reminder set for {minutes} minutes from now: '{message}'"
