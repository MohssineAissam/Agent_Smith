import os
from dotenv import load_dotenv
from time import perf_counter
from openrouter import OpenRouter
from contracts.schemas import LlmResponse


load_dotenv()
OPENROUTER_API_KEY = os.getenv("API_KEY")

def llm_caller(message):
    max_retries = 3
    retries = 0
    API_URL = "https://openrouter.ai/api/v1"
    model_name = "openrouter/free"
    start = perf_counter()
    while True:
        try:
            with OpenRouter(api_key=OPENROUTER_API_KEY) as openrouter:
                res = openrouter.chat.send(model=model_name,
                    messages=message,stream=False,reasoning=None
                )
            # print(res)
            # print(res.choices[0].message.content)
            # print(res.usage)
            # print(res.usage.prompt_tokens)
            request_time_ms = (perf_counter() - start) * 1000
            return LlmResponse(raw_text=res.choices[0].message.content,
                            api_url=API_URL, retries=retries,
                            input_tokens=res.usage.prompt_tokens,
                            output_tokens=res.usage.completion_tokens,
                            model_name=res.model,
                            request_time_ms=request_time_ms)
        except Exception:
            if retries >= max_retries:
                raise
            retries += 1
messages = [
        {"role": "system", "content": "you are a helpful coding assitant"},
        {"role": "user", "content": "Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].'"}
    ]

print(llm_caller(messages))