# ------------------------------------------------------------------
# Helper: render a single tool description
# ------------------------------------------------------------------
from pydantic import BaseModel

def generate_tool_prompt(
    name_for_model: str,
    name_for_human: str,
    description_for_model: str,
    schema: type[BaseModel],
) -> str:
    # JSON schema (Pydantic v2)
    schema_dict = schema.model_json_schema() if not isinstance(schema, dict) else schema

    # Build parameter list
    props = schema_dict.get("properties", {})
    if props:
        param_lines = []
        required_fields = schema_dict.get("required", [])
        for field_name, info in props.items():
            desc = info.get("description", "No description")
            type_ = info.get("type", "unknown")
            required = "required" if field_name in required_fields else "optional"
            param_lines.append(f"- `{field_name}` ({type_}, {required}): {desc}")
        parameters = "\n".join(param_lines)
    else:
        parameters = "- This tool takes no parameters."

    prompt = (
        f"{name_for_model}: Call this tool to interact with the {name_for_human} API.\n"
        f"What is the {name_for_human} API useful for? {description_for_model}\n"
        f"Parameters:\n{parameters}\n\n"
    )
    return prompt

from typing import List
from utilities.schemas import ReWOOState  # now Pydantic models

def render_step_for_prompt(steps, results=None):
    """
    Return a list of formatted strings, one per ReWOOStep,
    combining step metadata with any available results.
    """
    rendered: List[str] = []
    for step in steps: # Pydantic attribute access
        if results:
            result = results.get(step.step_name)
        else:
            result = None
        block = (
            f"Step {step.step_name}: Selected '{step.agent_name}' to handle this task.\n"
            f"Task: {step.task}\n"
            f"Input: {step.agent_input}\n"
            f'Status: {"completed" if step.completed else "not completed"}'
        )
        if result and (not step.completed):
            block += f"\nTask failed, Result: {result}\n"
        # else:
        #     block += "\nNote: pending for execution\n"

        rendered.append(block)
    return "\n\n".join(rendered)