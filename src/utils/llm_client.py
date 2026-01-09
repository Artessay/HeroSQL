import os
from openai import OpenAI

class OpenAIClient:
    def __init__(self):
        api_key = os.environ.get("OPENAI_API_KEY", None)
        base_url = os.environ.get("OPENAI_API_BASE_URL", None)
        self.model_name = os.environ.get("OPENAI_MODEL_NAME", "")

        self.client = OpenAI(
            api_key=api_key, 
            base_url=base_url,
        )

    def __call__(self, prompt):
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
        )

        response = response.choices[0].message.content
        return response
    

if __name__ == '__main__':
    import dotenv
    dotenv.load_dotenv()

    client = OpenAIClient()
    prompt = "Hello, how are you?"
    response = client(prompt)
    print(response)