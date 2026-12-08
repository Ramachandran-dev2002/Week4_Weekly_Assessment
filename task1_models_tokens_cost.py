
import tiktoken

models = [
    {
        "family": "GPT",
        "owner": "OpenAI",
        "weights": "Closed",
        "context": "1,047,576 tokens (GPT-4.1)",
        "strengths": "Reasoning, coding and tool use"
    },
    {
        "family": "Claude",
        "owner": "Anthropic",
        "weights": "Closed",
        "context": "200,000 tokens (Claude Sonnet 4.5)",
        "strengths": "Writing, coding and analysis"
    },
    {
        "family": "Llama",
        "owner": "Meta",
        "weights": "Downloadable weights under Meta license",
        "context": "10,000,000 tokens (Llama 4 Scout)",
        "strengths": "Customization and local deployment"
    },
    {
        "family": "Gemini",
        "owner": "Google",
        "weights": "Closed",
        "context": "1,048,576 tokens (Gemini 2.5 Flash)",
        "strengths": "Multimodal tasks and long context"
    }
]

print("\nMODEL COMPARISON")
print("=" * 80)

for model in models:
    print(f"\nFamily: {model['family']}")
    print(f"Owner: {model['owner']}")
    print(f"Weights: {model['weights']}")
    print(f"Context window: {model['context']}")
    print(f"Strengths: {model['strengths']}")

encoding = tiktoken.get_encoding("o200k_base")

texts = {
    "Sentence": "Large language models can understand and generate human language.",
    "Paragraph": "Artificial intelligence is changing many industries. Large language models help people write, summarize, translate and analyze information. They are also used in chatbots, education, software development and customer support.",
    "Page": """Large language models are trained on large collections of text and other data.
They learn patterns in language and use those patterns to generate responses.
Tokens are the small units of text processed by a language model.
A token can be a word, part of a word, punctuation mark or character.
Different models can use different tokenizers.
A context window determines how much information a model can process in one request.
A larger context window can help with long documents and conversations.
However, a larger context window does not guarantee a correct answer.
Models can sometimes produce incorrect or made-up information.
This is known as hallucination.
Users should verify important information before relying on it.
Businesses can use language models for customer support and document processing.
They should also protect private information and test model outputs.
Prompt engineering helps users give clear instructions to language models.
Good prompts usually include a task, context and expected output format.""",
    "JSON": '{"name": "Arun", "skills": ["Python", "SQL", "Machine Learning"], "experience": 2}',
    "Tamil": "செயற்கை நுண்ணறிவு தொழில்நுட்பம் உலகை மாற்றி வருகிறது."
}

print("\nTOKEN COUNT TABLE")
print("=" * 80)
print(f"{'Text':<15}{'Words':<15}{'Tokens':<15}{'Words per token':<20}")

token_counts = {}

for name, text in texts.items():
    tokens = encoding.encode(text)
    words = len(text.split())
    count = len(tokens)
    token_counts[name] = count
    ratio = words / count if count else 0
    print(f"{name:<15}{words:<15}{count:<15}{ratio:<20.3f}")

print("\nCONTEXT WINDOW COMPARISON")
print("=" * 80)

for name, count in token_counts.items():
    print(
        f"{name}: {count} tokens | "
        f"8K: {'Fits' if count <= 8000 else 'Does not fit'} | "
        f"128K: {'Fits' if count <= 128000 else 'Does not fit'}"
    )


def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    input_cost = (input_tokens / 1_000_000) * price_in
    output_cost = (output_tokens / 1_000_000) * price_out
    return input_cost + output_cost


print("\nMONTHLY API COST ESTIMATION")
print("=" * 80)

chats_per_day = 1000
input_tokens_per_chat = 1500
output_tokens_per_chat = 400
days_per_month = 30

monthly_input_tokens = chats_per_day * input_tokens_per_chat * days_per_month
monthly_output_tokens = chats_per_day * output_tokens_per_chat * days_per_month

price_in = 1.00
price_out = 5.00

monthly_cost = estimate_cost(
    monthly_input_tokens,
    monthly_output_tokens,
    price_in,
    price_out
)

print(f"Chats per day: {chats_per_day}")
print(f"Input tokens per chat: {input_tokens_per_chat}")
print(f"Output tokens per chat: {output_tokens_per_chat}")
print(f"Monthly input tokens: {monthly_input_tokens:,}")
print(f"Monthly output tokens: {monthly_output_tokens:,}")
print(f"Input price per million tokens: ${price_in}")
print(f"Output price per million tokens: ${price_out}")
print(f"Estimated monthly cost: ${monthly_cost:.2f}")

print("\nMODEL RECOMMENDATIONS")
print("=" * 80)

print("""
Public customer-support bot:
GPT is recommended for language understanding, structured responses
and integration with business applications.

Private on-premise tool:
Llama is recommended because its downloadable weights allow deployment
on company-controlled infrastructure.

Both models should be tested for accuracy, privacy and reliability.
""")

print("\nTASK 1 COMPLETED")
