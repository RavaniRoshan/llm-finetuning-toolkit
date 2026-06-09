#!/usr/bin/env python3
"""
prepare_axolotl_data.py
=======================
Generates a sample **custom_dataset.jsonl** in the Alpaca instruction-
tuning format expected by Axolotl.

Each record contains:
  - instruction : the task description
  - input       : optional context (can be empty)
  - output      : the ideal completion

Run:
    python prepare_axolotl_data.py

The script writes to `custom_dataset.jsonl` in the current directory.
Replace these toy examples with your real data before training.
"""

from __future__ import annotations

import json
import pathlib

# ---------------------------------------------------------------------------
# Sample data  – replace with your own task-specific examples
# ---------------------------------------------------------------------------
SAMPLES: list[dict[str, str]] = [
    # --- Summarisation ---
    {
        "instruction": "Summarise the following paragraph in one sentence.",
        "input": (
            "The Amazon rainforest, often referred to as the 'lungs of the Earth', "
            "produces approximately 20%% of the world's oxygen. Spanning across nine "
            "countries in South America, it is the largest tropical rainforest in the "
            "world and is home to an estimated 10%% of all species on Earth."
        ),
        "output": (
            "The Amazon rainforest is the world's largest tropical rainforest, "
            "spanning nine South American countries, producing ~20%% of global "
            "oxygen and harbouring ~10%% of all species."
        ),
    },
    {
        "instruction": "Summarise the key point.",
        "input": (
            "Photosynthesis is the process by which green plants convert sunlight, "
            "water, and carbon dioxide into glucose and oxygen. It occurs mainly in "
            "the leaves, where chlorophyll absorbs light energy."
        ),
        "output": (
            "Photosynthesis lets plants use sunlight, water, and CO₂ to produce "
            "glucose and oxygen, primarily in their chlorophyll-containing leaves."
        ),
    },
    # --- Translation ---
    {
        "instruction": "Translate the following English sentence to French.",
        "input": "The weather is beautiful today.",
        "output": "Le temps est magnifique aujourd'hui.",
    },
    {
        "instruction": "Translate the following English sentence to Spanish.",
        "input": "I would like a cup of coffee, please.",
        "output": "Me gustaría una taza de café, por favor.",
    },
    {
        "instruction": "Translate the following English sentence to German.",
        "input": "Where is the nearest train station?",
        "output": "Wo ist der nächste Bahnhof?",
    },
    # --- Code Generation ---
    {
        "instruction": "Write a Python function that checks whether a string is a palindrome.",
        "input": "",
        "output": (
            "def is_palindrome(s: str) -> bool:\n"
            "    \"\"\"Return True if *s* reads the same forwards and backwards.\"\"\"\n"
            "    cleaned = s.lower().replace(' ', '')\n"
            "    return cleaned == cleaned[::-1]"
        ),
    },
    {
        "instruction": "Write a Python function to compute the factorial of a non-negative integer.",
        "input": "",
        "output": (
            "def factorial(n: int) -> int:\n"
            "    \"\"\"Return n! for non-negative n.\"\"\"\n"
            "    if n < 0:\n"
            "        raise ValueError('n must be non-negative')\n"
            "    result = 1\n"
            "    for i in range(2, n + 1):\n"
            "        result *= i\n"
            "    return result"
        ),
    },
    {
        "instruction": "Write a Python function that returns the Fibonacci sequence up to n terms.",
        "input": "",
        "output": (
            "def fibonacci(n: int) -> list[int]:\n"
            "    \"\"\"Return the first *n* Fibonacci numbers.\"\"\"\n"
            "    if n <= 0:\n"
            "        return []\n"
            "    seq = [0, 1]\n"
            "    while len(seq) < n:\n"
            "        seq.append(seq[-1] + seq[-2])\n"
            "    return seq[:n]"
        ),
    },
    # --- Classification ---
    {
        "instruction": "Classify the sentiment of the following review as positive, negative, or neutral.",
        "input": "The food was okay, nothing special but not bad either. Service was slow.",
        "output": "Neutral",
    },
    {
        "instruction": "Classify the sentiment of the following review.",
        "input": "Absolutely loved the experience! The staff was incredibly welcoming and the ambiance was perfect.",
        "output": "Positive",
    },
    {
        "instruction": "Classify the sentiment of the following review.",
        "input": "Terrible experience. The product broke after two days and customer support was unhelpful.",
        "output": "Negative",
    },
    # --- Q&A ---
    {
        "instruction": "Answer the question based on the provided context.",
        "input": (
            "Context: The Great Wall of China stretches over 13,000 miles and was "
            "built over many centuries to protect against invasions.\n"
            "Question: How long is the Great Wall of China?"
        ),
        "output": "The Great Wall of China stretches over 13,000 miles.",
    },
    {
        "instruction": "Answer the question.",
        "input": "What is the boiling point of water at sea level in Celsius?",
        "output": "The boiling point of water at sea level is 100 °C (212 °F).",
    },
    # --- Rewriting / Style Transfer ---
    {
        "instruction": "Rewrite the following sentence in a formal tone.",
        "input": "Hey, can you send me that report ASAP?",
        "output": "Could you please forward the report at your earliest convenience?",
    },
    {
        "instruction": "Rewrite the following sentence to be more concise.",
        "input": "In my personal opinion, I think that the project will be completed by the end of the month.",
        "output": "I believe the project will be completed by month-end.",
    },
    # --- Maths ---
    {
        "instruction": "Solve the following maths problem step by step.",
        "input": "What is 15%% of 240?",
        "output": "15%% of 240 = 0.15 × 240 = 36.",
    },
    {
        "instruction": "Solve the equation for x: 2x + 5 = 17.",
        "input": "",
        "output": "2x + 5 = 17  →  2x = 12  →  x = 6.",
    },
    # --- Creative ---
    {
        "instruction": "Write a haiku about the ocean.",
        "input": "",
        "output": "Waves crash on the shore,\nSalt air whispers ancient songs,\nSea meets sky in blue.",
    },
    {
        "instruction": "Write a short limerick about a cat.",
        "input": "",
        "output": (
            "A cat from the town of Devizes,\n"
            "Had fur of unusual sizes,\n"
            "It napped in the sun,\n"
            "Chased mice just for fun,\n"
            "And won all the neighbourhood prizes."
        ),
    },
    # --- Extraction ---
    {
        "instruction": "Extract all email addresses from the following text.",
        "input": "Please contact us at support@example.com or sales@example.com for more details.",
        "output": "support@example.com, sales@example.com",
    },
    {
        "instruction": "Extract the names of people mentioned in the text.",
        "input": "Yesterday, Alice and Bob met with Charlie at the conference.",
        "output": "Alice, Bob, Charlie",
    },
    # --- Explanation ---
    {
        "instruction": "Explain what a neural network is in simple terms.",
        "input": "",
        "output": (
            "A neural network is a computer system inspired by the human brain. "
            "It consists of layers of interconnected nodes ('neurons') that learn "
            "to recognise patterns in data by adjusting the strength of their "
            "connections during training."
        ),
    },
    {
        "instruction": "Explain the difference between supervised and unsupervised learning.",
        "input": "",
        "output": (
            "In supervised learning the model is trained on labelled data — it "
            "learns a mapping from inputs to known outputs. In unsupervised "
            "learning the model works with unlabelled data and must discover "
            "structure (e.g. clusters or patterns) on its own."
        ),
    },
    # --- Misc / Logic ---
    {
        "instruction": "List 5 creative uses for a paperclip.",
        "input": "",
        "output": (
            "1. Bookmark for a novel\n"
            "2. SIM-card ejector tool\n"
            "3. Mini cable organiser\n"
            "4. Zipper pull replacement\n"
            "5. Reset button poker for electronics"
        ),
    },
    {
        "instruction": "Given the premise, draw a logical conclusion.",
        "input": "All mammals are warm-blooded. Whales are mammals.",
        "output": "Therefore, whales are warm-blooded.",
    },
    {
        "instruction": "Identify the logical fallacy in the following argument.",
        "input": "Everyone is buying this phone, so it must be the best phone on the market.",
        "output": "This is an *argumentum ad populum* (appeal to popularity) — popularity does not prove quality.",
    },
    # --- Data / Structured ---
    {
        "instruction": "Convert the following data into a markdown table.",
        "input": "Name: Alice, Age: 30, City: London; Name: Bob, Age: 25, City: Paris",
        "output": (
            "| Name  | Age | City   |\n"
            "|-------|-----|--------|\n"
            "| Alice | 30  | London |\n"
            "| Bob   | 25  | Paris  |"
        ),
    },
    {
        "instruction": "Parse the JSON and list the keys.",
        "input": '{"name": "Alice", "age": 30, "city": "London"}',
        "output": "The keys are: name, age, city.",
    },
    # --- Additional variety to reach ~50 samples ---
    {
        "instruction": "Correct the grammar in the following sentence.",
        "input": "Their going to the store tommorow to by some grocerys.",
        "output": "They're going to the store tomorrow to buy some groceries.",
    },
    {
        "instruction": "Provide a brief definition of 'machine learning'.",
        "input": "",
        "output": (
            "Machine learning is a branch of artificial intelligence where "
            "algorithms learn patterns from data and improve their performance "
            "on tasks without being explicitly programmed for each case."
        ),
    },
    {
        "instruction": "What are the three states of matter?",
        "input": "",
        "output": "The three classical states of matter are solid, liquid, and gas.",
    },
    {
        "instruction": "Explain the concept of supply and demand in two sentences.",
        "input": "",
        "output": (
            "Supply and demand describes how the price of a good is determined "
            "by its availability (supply) and how much people want it (demand). "
            "When demand exceeds supply, prices tend to rise; when supply exceeds "
            "demand, prices tend to fall."
        ),
    },
    {
        "instruction": "Rewrite this paragraph for a 10-year-old audience.",
        "input": (
            "Quantum entanglement is a phenomenon in quantum physics where two "
            "particles become linked and the state of one instantly influences "
            "the state of the other, regardless of distance."
        ),
        "output": (
            "Imagine you have two magic coins. No matter how far apart they are, "
            "whenever one lands on heads, the other always lands on tails — "
            "instantly! Scientists call this 'quantum entanglement'."
        ),
    },
    {
        "instruction": "Generate three potential titles for a blog post about remote work.",
        "input": "",
        "output": (
            "1. 'Beyond the Office: Thriving in the Remote Work Era'\n"
            "2. 'Home Is Where the Work Is: A Guide to Productive Remote Work'\n"
            "3. 'The Future Is Flexible: Why Remote Work Is Here to Stay'"
        ),
    },
    {
        "instruction": "Write a SQL query to select all users older than 25.",
        "input": "Table name: users, columns: id, name, age, email",
        "output": "SELECT * FROM users WHERE age > 25;",
    },
    {
        "instruction": "Describe the water cycle in three steps.",
        "input": "",
        "output": (
            "1. Evaporation — water from oceans and lakes turns into vapour.\n"
            "2. Condensation — water vapour cools and forms clouds.\n"
            "3. Precipitation — water falls back to Earth as rain, snow, or hail."
        ),
    },
    {
        "instruction": "Compare and contrast TCP and UDP protocols.",
        "input": "",
        "output": (
            "TCP is connection-oriented, reliable, and guarantees ordered delivery "
            "of packets, making it ideal for web browsing and email. UDP is "
            "connectionless, faster, and does not guarantee delivery or order, "
            "making it suitable for video streaming and online gaming."
        ),
    },
    {
        "instruction": "What is the time complexity of binary search?",
        "input": "",
        "output": (
            "Binary search has a time complexity of O(log n), where n is the "
            "number of elements in the sorted array."
        ),
    },
    {
        "instruction": "Explain the CAP theorem in distributed systems.",
        "input": "",
        "output": (
            "The CAP theorem states that a distributed data store can guarantee "
            "at most two of the following three properties simultaneously: "
            "Consistency (every read gets the latest write), Availability (every "
            "request gets a response), and Partition Tolerance (the system "
            "continues operating despite network partitions)."
        ),
    },
    {
        "instruction": "Write a regular expression that matches a valid email address.",
        "input": "",
        "output": r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$",
    },
    {
        "instruction": "List three benefits of containerisation with Docker.",
        "input": "",
        "output": (
            "1. Consistency — applications run the same way in dev, staging, and production.\n"
            "2. Isolation — containers are sandboxed, reducing dependency conflicts.\n"
            "3. Portability — containers can run on any system with a Docker runtime."
        ),
    },
    {
        "instruction": "What is the difference between a stack and a queue?",
        "input": "",
        "output": (
            "A stack is a Last-In-First-Out (LIFO) data structure — the last "
            "element added is the first removed. A queue is First-In-First-Out "
            "(FIFO) — the first element added is the first removed."
        ),
    },
    {
        "instruction": "Explain what an API is to a non-technical person.",
        "input": "",
        "output": (
            "An API (Application Programming Interface) is like a waiter in a "
            "restaurant. You (the customer) tell the waiter what you want, the "
            "waiter takes your order to the kitchen (the system), and then brings "
            "back your food (the data). The API handles communication between "
            "you and the system so you don't need to know how the kitchen works."
        ),
    },
    {
        "instruction": "Write a bash one-liner to count the number of lines in all Python files in the current directory.",
        "input": "",
        "output": "find . -name '*.py' -exec cat {} + | wc -l",
    },
    {
        "instruction": "What is gradient descent?",
        "input": "",
        "output": (
            "Gradient descent is an optimisation algorithm used to minimise a "
            "loss function by iteratively updating model parameters in the "
            "direction of the steepest decrease (the negative gradient). The "
            "learning rate controls the step size of each update."
        ),
    },
    {
        "instruction": "Write a Python list comprehension that filters even numbers from a list.",
        "input": "numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]",
        "output": "evens = [n for n in numbers if n % 2 == 0]  # [2, 4, 6, 8, 10]",
    },
    {
        "instruction": "Explain the purpose of a .gitignore file.",
        "input": "",
        "output": (
            "A .gitignore file tells Git which files or directories to exclude "
            "from version control. Common entries include build artefacts, "
            "dependency folders (node_modules/), environment files (.env), and "
            "OS-generated files (.DS_Store)."
        ),
    },
    {
        "instruction": "Given a list of numbers, write Python code to find the second largest.",
        "input": "nums = [10, 5, 8, 20, 3]",
        "output": (
            "def second_largest(nums: list[int]) -> int:\n"
            "    unique = sorted(set(nums), reverse=True)\n"
            "    if len(unique) < 2:\n"
            "        raise ValueError('Need at least two distinct values')\n"
            "    return unique[1]\n\n"
            "print(second_largest([10, 5, 8, 20, 3]))  # 10"
        ),
    },
]


def main() -> None:
    output_path = pathlib.Path("custom_dataset.jsonl")

    with output_path.open("w", encoding="utf-8") as fh:
        for sample in SAMPLES:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")

    print(f"✅  Wrote {len(SAMPLES)} samples to {output_path.resolve()}")


if __name__ == "__main__":
    main()
