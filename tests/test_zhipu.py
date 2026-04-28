from openai import OpenAI
from dotenv import load_dotenv
import os
import time

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")

print("Step 1: API key loaded:", bool(api_key))
print("Step 2: Creating client...")

client = OpenAI(
    api_key=api_key,
    base_url="https://open.bigmodel.cn/api/paas/v4",
    timeout=30.0,   # 最多等待 30 秒
)

print("Step 3: Sending request...")
t0 = time.time()

try:
    resp = client.chat.completions.create(
        model="glm-4.7-flash",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Reply with exactly: API OK"}
        ],
        temperature=0.1,
        max_tokens=50
    )

    print("Step 4: Response received.")
    print("Elapsed:", round(time.time() - t0, 2), "seconds")
    print(resp.choices[0].message.content)

except Exception as e:
    print("API request failed.")
    print("Elapsed:", round(time.time() - t0, 2), "seconds")
    print("Error type:", type(e).__name__)
    print("Error:", e)