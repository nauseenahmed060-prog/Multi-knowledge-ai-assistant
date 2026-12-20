"""Small conversation window for follow-up questions."""


def recent_context(messages, turns=2):
    """Keep the last few questions and answers to limit prompt length."""
    lines = []
    for message in messages[-turns * 2:]:
        if message["role"] == "user":
            lines.append("User: " + message["text"][:1000])
        elif message["role"] == "assistant":
            lines.append("Assistant: " + message["result"]["answer"][:2000])
    return "\n".join(lines)
