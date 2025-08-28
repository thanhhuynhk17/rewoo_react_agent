from langchain_openai import ChatOpenAI

def load_model(base_url="http://localhost:8000/v1", api_key="dummy_text"):
    """
    Defines and returns the language model instance
    """
    model = ChatOpenAI(
        model="qwen3-30b-a3b",
        base_url=base_url,
        api_key=api_key,
        temperature=0.6,
        top_p=0.95,
        max_tokens=4096,   # set max output tokens
        extra_body={
            "top_k": 20,
            "min_p": 0.0,
            # "repeat_penalty": 1.05,
        },
        streaming=True,
    )
    return model

def load_structured_output_model(base_url="http://localhost:8000/v1", api_key="dummy_text"):
    """
    Defines and returns the language model instance
    """
    model = ChatOpenAI(
        model="qwen3-30b-a3b",
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        # top_p=0.95,
        # max_tokens=4096,   # set max output tokens
        # extra_body={
        #     "top_k": 20,
        #     "min_p": 0.0,
        #     # "repeat_penalty": 1.05,
        # },
        streaming=True,
    )
    return model