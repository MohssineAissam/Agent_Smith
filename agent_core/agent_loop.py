import time

from contracts.schemas import StepMetrics, SolutionOutput, SandboxResult


def extractor(code):
    return code
def sandbox(code):
    return SandboxResult(output="test", timed_out=False, truncated=False,
                         is_final_answer=True, final_answer_value="aaa")
def agent_loop(llm_caller,extractor, sandbox_runner, task_id,
               benchmark, max_iterations, max_input_tokens, max_output_tokens, max_time,
               system_prompt, user_task):
    input_tokens = 0
    output_tokens = 0
    sandbox_output = ""
    retries = 0
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_task}
    ]

    start_time = time.monotonic()
    iteration = 0

    total_input_tokens = 0
    total_output_tokens = 0
    total_requests = 0
    success = False
    solution = ""
    error = None
    output = None
    steps = []
    try:
        while True:
            if iteration >= max_iterations:
                error = "MAX iteration reached"
                break
            if total_input_tokens >= max_input_tokens:
                error = "MAX Input Tokens reached"
                break
            if total_output_tokens >= max_output_tokens:
                error = "MAX output tokens reached"
                break
            if time.monotonic() - start_time >= max_time:
                error = "MAX time reached"
                break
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
                solution = sandbox_output.final_answer_value or ""
                break
    except Exception as e:
        error = str(e)
    finally:
        output = SolutionOutput(task_id=task_id,benchmark=benchmark,success=success,
                                solution=solution, iterations=iteration,total_requests=total_requests,
                                total_output_tokens=total_output_tokens, total_input_tokens=total_input_tokens,
                                total_time_seconds=(time.monotonic() - start_time), steps=steps, system_prompt=messages[0]["content"],error=error)
    return output
