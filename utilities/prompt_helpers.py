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