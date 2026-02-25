"""
H&M Product Assistant — Interactive REPL

Usage:
    python main.py

Type your question at the prompt and press Enter.
Type 'quit' or 'exit' (or press Ctrl+C) to stop.

Before running this for the first time, ingest the product data:
    python src/ingest.py
"""

from dotenv import load_dotenv

load_dotenv()

from src.agent import ask  # noqa: E402 — must come after load_dotenv


BANNER = """
╔══════════════════════════════════════════════════╗
║          H&M Product Assistant  🛍️              ║
║  Ask me about products or get recommendations!  ║
║  Type 'quit' or 'exit' to stop.                 ║
╚══════════════════════════════════════════════════╝
"""

EXAMPLE_QUERIES = [
    "Do you have black derby shoes?",
    "I need something warm and casual for around the house — what do you recommend?",
    "What are the new arrivals in mens footwear?",
    "How much do the pile-lined slippers cost?",
]


def main() -> None:
    print(BANNER)
    print("Example queries you can try:")
    for q in EXAMPLE_QUERIES:
        print(f"  • {q}")
    print()

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not query:
            continue

        if query.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break

        print("\nAssistant: ", end="", flush=True)
        try:
            answer = ask(query)
            print(answer)
        except Exception as exc:
            print(f"[Error] {exc}")

        print()


if __name__ == "__main__":
    main()
