import time
from time import perf_counter
from contracts.schemas import StepMetrics, LlmResponse
from openrouter import OpenRouter
import os
from dotenv import load_dotenv
# these are just test data the actual limits should come from the SWE and MBPP implemetation

load_dotenv()
API_KEY = os.getenv("API_KEY")
MAX_ITERATION = 10
MAX_INPUT_TOKENS = 6000
MAX_OUTPUT_TOKENS = 1500
MAX_TIME = 120

def llm_caller(message):
    max_retries = 3
    retries = 0
    API_URL = "https://openrouter.ai/api/v1"
    model_name = "openrouter/free"
    start = perf_counter()
    while True:
        try:
            with OpenRouter(api_key=API_KEY) as openrouter:
                res = openrouter.chat.send(model=model_name,
                    messages=message,stream=False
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
        {"role": "user", "content": "waht is the capital of france"}
    ]

print(llm_caller(messages))

def agent_loop(llm_caller,extractor, sandbox_runner):
    input_tokens = 0
    output_tokens = 0
    request_time_ms = 0
    sandbox_output = ""
    retries = 0
    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": ""}
    ]

    start_time = time.monotonic()
    iteration = 0

    total_input_tokens = 0
    total_output_tokens = 0
    total_requests = 0
    success = False
    solution = ""
    error = None
    steps = []
    while True:
        if iteration >= MAX_ITERATION:
            error = "MAX itteration reached"
            break
        if total_input_tokens >= MAX_INPUT_TOKENS:
            error = "MAX Input Tokens reached"
            break
        if total_output_tokens >= MAX_OUTPUT_TOKENS:
            error = "MAX output tokens reached"
            break
        if time.monotonic() - start_time >= MAX_TIME:
            "MAX time reached"
            break
        elapsed = time.monotonic() - start_time
        response = llm_caller(messages.copy())
        messages.append({"role": "assistant",
                        "content": response.raw_text})
        
        code = extractor(response.raw_text)
        sandbox_output = sandbox_runner(code)
        messages.append({"role": "user",
                        "content": sandbox_output.output})
        input_tokens = response.input_tokens
        output_tokens = response.output_tokens
        total_input_tokens += input_tokens
        total_output_tokens += output_tokens
        iteration += 1
        retries = response.retries
        total_requests += 1 + retries
        steps.append(StepMetrics(step=iteration,
                                 input_tokens = input_tokens, output_tokens=output_tokens,
                                 request_time_ms = response.request_time_ms,
                                 api_url=response.api_url, model_name=response.model_name,
                                 llm_output=response.raw_text, sandbox_input=code,
                                 sandbox_output=sandbox_output.output, retries=retries))

        if sandbox_output.is_final_answer:
            success = True
            solution = sandbox_output.final_answer_value
            break

    print(messages)

    print(steps)