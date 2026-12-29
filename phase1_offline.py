from vllm import LLM, SamplingParams

if __name__ == "__main__":                       # vLLM starts worker processes; this guard is required
    llm = LLM(
        model="Qwen/Qwen2.5-0.5B-Instruct",      # same model as the notebook (already downloaded)
        gpu_memory_utilization=0.8,              # use 80% of GPU memory (leave room for your display)
        max_model_len=4096,                      # longest conversation allowed (model supports 32K)
    )
    params = SamplingParams(temperature=0, max_tokens=50)   # temperature 0 = greedy, like the notebook
    outputs = llm.generate(["The capital of France is"], params)
    print("\nANSWER:", outputs[0].outputs[0].text)