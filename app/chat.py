from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# The app's memory: the whole conversation, starting with the system instructions
history = [{"role": "system", "content": "You are a friendly travel assistant. Keep answers under 3 sentences."}]

while True:
    user = input("\nYou: ")
    if user.strip().lower() in {"quit", "exit"}:
        break
    history.append({"role": "user", "content": user})               # 1. add the new question

    stream = client.chat.completions.create(                         # 2. send the WHOLE history
        model=MODEL, messages=history, max_tokens=150, temperature=0.7,
        stream=True, stream_options={"include_usage": True},          #    ask for token counts at the end
    )
    print("Bot: ", end="", flush=True)
    reply = ""
    for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:          # 3. print tokens as they arrive
            piece = chunk.choices[0].delta.content
            print(piece, end="", flush=True)
            reply += piece
        if chunk.usage:                                               #    the final chunk carries the counts
            usage = chunk.usage

    history.append({"role": "assistant", "content": reply})          # 4. remember the answer
    print(f"\n   [messages sent: {len(history) - 1} | prompt tokens: {usage.prompt_tokens} | reply tokens: {usage.completion_tokens}]")