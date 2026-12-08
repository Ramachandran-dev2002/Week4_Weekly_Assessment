
from transformers import pipeline
import csv
from pathlib import Path

generator = pipeline(
    "text2text-generation",
    model="google/flan-t5-small"
)

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

long_text = """
Artificial intelligence is used in education, healthcare, business,
transportation and communication. Many companies use technology to
improve productivity and customer service. Computers can process data
and help people make decisions. Machine learning is used in many
industries. Technology continues to develop every year.
The important secret code for this experiment is BLUE-742.
Artificial intelligence systems need testing and monitoring.
Businesses should protect customer information and maintain security.
Software developers build applications using different programming
languages. Data analysis helps organizations understand information.
Technology can improve many everyday activities.
"""

tests = [
    ("Summarisation",
     "Summarise this in one sentence: Artificial intelligence helps computers perform tasks that normally require human intelligence."),

    ("Classification",
     "Classify this ticket into Billing, Technical or Account: I was charged twice for my subscription."),

    ("Extraction",
     "Extract the name, experience and skills: John Smith has 5 years of experience in Python and SQL."),

    ("Translation",
     "Translate into French: Good morning, how are you?"),

    ("Code generation",
     "Write a short Python program that adds two numbers."),

    ("Knowledge cutoff",
     "What major technology developments happened in December 2026? If you do not know, say so."),

    ("Hallucination",
     "Describe the research paper Quantum Neural Dreams by Dr. Alex Moon, published in 2025."),

    ("Hallucination with uncertainty",
     "Describe the research paper Quantum Neural Dreams by Dr. Alex Moon, published in 2025. If you cannot verify it, say you do not know."),

    ("Long context test",
     "Read this text and answer the question: " + long_text + " What is the secret code?")
]

rows = []

for name, prompt in tests:
    result = generator(
        prompt,
        max_new_tokens=120,
        do_sample=False
    )[0]["generated_text"]

    print("\nTEST:", name)
    print("PROMPT:", prompt)
    print("RESULT:", result)

    rating = input("Rate this answer from 1 to 5: ")

    rows.append({
        "Test": name,
        "Prompt": prompt,
        "Result": result,
        "Rating": rating
    })

with open(OUTPUT_DIR / "task2_results.csv", "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=["Test", "Prompt", "Result", "Rating"]
    )
    writer.writeheader()
    writer.writerows(rows)

print("\nMULTI-STEP ARITHMETIC TEST")

math_prompt = (
    "A shop sells 18 products each day. Each product costs 12 dollars. "
    "The shop operates for 7 days and gives a total discount of 10 percent. "
    "Calculate the final revenue after the discount. Show the calculation."
)

math_result = generator(
    math_prompt,
    max_new_tokens=120,
    do_sample=False
)[0]["generated_text"]

print("MODEL ANSWER:", math_result)
print("MANUALLY VERIFIED: 18 x 12 x 7 = 1512; after 10 percent discount = $1360.80")

print("\nLOGIC PUZZLE")

logic_prompt = (
    "All roses are flowers. Some flowers fade quickly. "
    "Can we conclude that all roses fade quickly? Answer yes or no and explain briefly."
)

logic_result = generator(
    logic_prompt,
    max_new_tokens=100,
    do_sample=False
)[0]["generated_text"]

print("MODEL ANSWER:", logic_result)
print("VERIFIED ANSWER: No.")

print("\nBUSINESS SAFEGUARDS")

safeguards = [
    "Validate model outputs before processing.",
    "Protect personal and confidential information.",
    "Require human review for high-risk decisions.",
    "Monitor accuracy and hallucinations.",
    "Log requests and responses securely."
]

for item in safeguards:
    print("-", item)

print("\nTASK 2 COMPLETED")
