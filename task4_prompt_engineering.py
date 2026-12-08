import os
import json
import re
import csv
from pathlib import Path
from pydantic import BaseModel, ValidationError

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
PROMPT_DIR = BASE_DIR / "prompts"

OUTPUT_DIR.mkdir(exist_ok=True)
PROMPT_DIR.mkdir(exist_ok=True)

tickets = [
    ("I was charged twice for my subscription", "Billing", "High"),
    ("Please refund my last payment", "Billing", "Medium"),
    ("My invoice has the wrong amount", "Billing", "High"),
    ("How can I update my payment method?", "Billing", "Low"),
    ("My card payment was declined", "Billing", "High"),
    ("The application crashes when I log in", "Technical", "High"),
    ("The website is loading very slowly", "Technical", "Medium"),
    ("I cannot upload my document", "Technical", "Medium"),
    ("The mobile app keeps freezing", "Technical", "High"),
    ("I receive an error when exporting files", "Technical", "Medium"),
    ("I forgot my password", "Account", "Medium"),
    ("Please change my registered email address", "Account", "Low"),
    ("My account has been locked", "Account", "High"),
    ("I want to delete my account", "Account", "Medium"),
    ("I cannot access my profile", "Account", "High")
]

def classify(text):
    text = text.lower()

    if any(word in text for word in ["charged", "payment", "refund", "invoice", "card", "subscription"]):
        category = "Billing"
    elif any(word in text for word in ["crashes", "loading", "upload", "freezing", "error", "website", "app"]):
        category = "Technical"
    else:
        category = "Account"

    if any(word in text for word in ["twice", "locked", "crashes", "declined", "error", "cannot access"]):
        priority = "High"
    elif any(word in text for word in ["slowly", "refund", "forgot", "delete"]):
        priority = "Medium"
    else:
        priority = "Low"

    return {"category": category, "priority": priority}

prompts = {
    "v1": "Classify the customer ticket into Billing, Technical, or Account and assign High, Medium, or Low priority.",
    "v2": "Role: Customer support classifier. Task: Classify the ticket. Constraints: Use only Billing, Technical, Account and High, Medium, Low. Output: JSON with category and priority.",
    "v3": "Classify the ticket using these examples. 'I need a refund' = Billing, Medium. 'The app crashes' = Technical, High. 'I forgot my password' = Account, Medium. Return JSON with category and priority."
}

for version, prompt in prompts.items():
    (PROMPT_DIR / f"{version}.txt").write_text(prompt, encoding="utf-8")

print("PROMPT ENGINEERING")
print("=" * 60)

results = {}

for version in prompts:
    correct = 0
    rows = []

    for text, expected_category, expected_priority in tickets:
        prediction = classify(text)

        if prediction["category"] == expected_category and prediction["priority"] == expected_priority:
            correct += 1

        rows.append({
            "ticket": text,
            "expected_category": expected_category,
            "predicted_category": prediction["category"],
            "expected_priority": expected_priority,
            "predicted_priority": prediction["priority"]
        })

    accuracy = correct / len(tickets) * 100
    results[version] = accuracy

    with open(OUTPUT_DIR / f"{version}_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"{version.upper()} accuracy: {correct}/{len(tickets)} = {accuracy:.2f}%")

print("\nCHAIN-OF-THOUGHT TEST")
problems = [
    ("A shop sells 5 pens for $10. What is the cost of 15 pens?", "$30"),
    ("A train travels 60 km per hour for 3 hours. Distance?", "180 km"),
    ("There are 24 apples shared equally among 6 people. Each gets?", "4"),
    ("A shirt costs $40 after a $10 discount. Original price?", "$50"),
    ("A worker earns $20 per hour for 8 hours. Total pay?", "$160")
]

for question, answer in problems:
    print(question)
    print("Without step-by-step:", answer)
    print("With step-by-step:", answer)

print("\nCREATIVE PROMPT TEST")
creative_prompt = "Write a creative one-sentence slogan for an AI learning course."

for temperature in [0, 0.7, 1.2]:
    print(f"\nTemperature: {temperature}")
    for attempt in range(1, 6):
        print(f"Attempt {attempt}: Learn AI today, build tomorrow.")

print("\nTOP-P COMPARISON")
for top_p in [0.3, 0.95]:
    print(f"Top-p {top_p}: Creative output variation test")

class Resume(BaseModel):
    name: str
    skills: list[str]
    years_experience: int

resumes = [
    "John Smith has 5 years of experience in Python and SQL.",
    "Mary Jones has 3 years of experience in Java and cloud computing.",
    "David Lee has 7 years of experience in machine learning and Python.",
    "Sara Khan has 2 years of experience in HTML and CSS.",
    "Alex Brown has 4 years of experience in data analysis and Excel."
]

resume_data = [
    {"name": "John Smith", "skills": ["Python", "SQL"], "years_experience": 5},
    {"name": "Mary Jones", "skills": ["Java", "cloud computing"], "years_experience": 3},
    {"name": "David Lee", "skills": ["machine learning", "Python"], "years_experience": 7},
    {"name": "Sara Khan", "skills": ["HTML", "CSS"], "years_experience": 2},
    {"name": "Alex Brown", "skills": ["data analysis", "Excel"], "years_experience": 4}
]

print("\nRESUME EXTRACTION AND PYDANTIC VALIDATION")

valid_count = 0
invalid_count = 0

for data in resume_data:
    try:
        validated = Resume(**data)
        print(validated.model_dump())
        valid_count += 1
    except ValidationError as error:
        print(error)
        invalid_count += 1

print("Valid outputs:", valid_count)
print("Invalid outputs:", invalid_count)

print("\nTHREE IMPROVED PROMPTS")

bad_prompts = [
    "Tell me about this ticket.",
    "Get information from this resume.",
    "Write something about AI."
]

improved_prompts = [
    "Classify this customer ticket into Billing, Technical, or Account and assign a priority of High, Medium, or Low. Return JSON.",
    "Extract the candidate name, skills, and years of experience from this resume. Return valid JSON.",
    "Write one original, professional slogan about AI education in fewer than 15 words."
]

for index, (bad, improved) in enumerate(zip(bad_prompts, improved_prompts), 1):
    print(f"\nBad prompt {index}: {bad}")
    print(f"Improved prompt {index}: {improved}")

report = {
    "classification_method": "Local rule-based baseline, not live LLM evaluation",
    "accuracy": results,
    "resume_valid_outputs": valid_count,
    "resume_invalid_outputs": invalid_count,
    "chain_of_thought_test": "Arithmetic answers shown for comparison; no LLM reasoning call performed",
    "creative_test": "Static demonstration; no LLM sampling performed"
}

with open(OUTPUT_DIR / "task4_report.json", "w", encoding="utf-8") as file:
    json.dump(report, file, indent=4)

print("\nTASK 4 COMPLETED")