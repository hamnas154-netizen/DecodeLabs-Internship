"""
Rule-Based AI Chatbot
-----------------------
A deterministic, dictionary-driven chatbot (Project 1: Control Flow & Logic).

The IPO Model:
1. INPUT    -> Capture raw text, sanitize it (lowercase + strip whitespace).
2. PROCESS  -> Look up the cleaned input in a dictionary "knowledge base"
               using the .get() method (O(1) lookup, with a fallback
               default instead of a long if-elif ladder).
3. OUTPUT   -> Print the matched response, or the fallback if no rule
               matched. Loop forever until the exit command is given.

Run it with:  python chatbot.py
"""

# Knowledge Base: a dictionary acts as our "logic skeleton".
# Keys are exact-match intents; values are the bot's responses.
# This is intentionally a dict (not if-elif) for O(1) lookup at any scale.
RESPONSES = {
    "hello": "Hi there! How can I help you today?",
    "hi": "Hello! What can I do for you?",
    "hey": "Hey! Good to see you.",
    "how are you": "I'm just a set of rules, but I'm running smoothly! How about you?",
    "what is your name": "I'm DecodeBot, a rule-based AI chatbot .",
    "who made you": "I was built as part of the DecodeLabs Industrial Training Kit.",
    "what can you do": "I can respond to greetings, answer a few basic questions, and say goodbye. I run on pure if-else logic, no machine learning yet!",
    "thank you": "You're welcome!",
    "thanks": "Anytime!",
    "help": "Try saying: hello, how are you, what is your name, what can you do, or bye.",
}

EXIT_COMMANDS = {"bye", "exit", "quit", "goodbye"}
FALLBACK_RESPONSE = "I do not understand that yet. Type 'help' to see what I can respond to."


def sanitize(raw_input):
    """Phase 1: Sanitization & Normalization.
    Lowercases and strips whitespace so 'Hello', 'hello ', and 'HELLO'
    all map to the same dictionary key."""
    return raw_input.lower().strip()


def get_response(clean_input):
    """Phase 2: Intent Matching.
    Uses dict.get() as an atomic lookup + fallback operation,
    avoiding a fragile if-elif ladder entirely."""
    return RESPONSES.get(clean_input, FALLBACK_RESPONSE)


def run_chatbot():
    """The Heartbeat: an infinite loop that stays alive until the
    user issues a kill command (bye/exit/quit/goodbye)."""
    print("=" * 55)
    print("   DecodeBot — Rule-Based AI Chatbot ")
    print("=" * 55)
    print("Type 'help' to see what I understand, or 'bye' to exit.\n")

    while True:
        raw_input_text = input("You: ")
        clean_input_text = sanitize(raw_input_text)

        if clean_input_text in EXIT_COMMANDS:
            print("Bot: Goodbye! Have a great day.")
            break

        if clean_input_text == "":
            print("Bot: ...I didn't catch that. Try typing something!")
            continue

        reply = get_response(clean_input_text)
        print(f"Bot: {reply}")


if __name__ == "__main__":
    run_chatbot()