from google import genai
from google.genai import types
import base64
import os
from dotenv import load_dotenv
load_dotenv()

def generate():
  client = genai.Client(
      vertexai=True,
      api_key=os.environ.get("GOOGLE_CLOUD_API_KEY"),
  )


  model = "gemini-3.1-flash-lite-preview"
  contents = [
    types.Content(
      role="user",
      parts=[
        types.Part(text="who is president of us"),
      ]
    )
  ]
  tools = [
    types.Tool(
      google_search=types.GoogleSearch()
    ),
  ]
  # Optional: Use dynamic retrieval to only search when necessary
  dynamic_retrieval_config = types.DynamicRetrievalConfig(
    dynamic_threshold=0.7 # Only search if model confidence is below this
  )

  generate_content_config = types.GenerateContentConfig(
    temperature = 1,
    top_p = 0.95,
    max_output_tokens = 65535,
    safety_settings = [types.SafetySetting(
      category="HARM_CATEGORY_HATE_SPEECH",
      threshold="OFF"
    ),types.SafetySetting(
      category="HARM_CATEGORY_DANGEROUS_CONTENT",
      threshold="OFF"
    ),types.SafetySetting(
      category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
      threshold="OFF"
    ),types.SafetySetting(
      category="HARM_CATEGORY_HARASSMENT",
      threshold="OFF"
    )],
    tools = [
      types.Tool(
        google_search=types.GoogleSearch()
      )
    ],
    # thinking_config=types.ThinkingConfig(
    #   thinking_level="LOW",
    # ),
  )

  for chunk in client.models.generate_content_stream(
    model = model,
    contents = contents,
    config = generate_content_config,
    ):
    if not chunk.candidates or not chunk.candidates[0].content or not chunk.candidates[0].content.parts:
        continue
    print(chunk.text, end="")

generate()