import random

SHORT_PROMPTS = [
    "What is the capital of France?",
    "Say hello in Japanese.",
    "Give me one synonym for happy.",
    "What is 17 times 23?",
    "Name a prime number greater than 100.",
    "Translate 'good morning' to Spanish.",
    "Who wrote Hamlet?",
    "What color is the sky on Mars?",
    "Write a haiku about rain.",
    "Define entropy in one sentence.",
    "Is 2027 a leap year?",
    "List three fruits.",
    "What does GPU stand for?",
    "Give me a random word.",
    "How many legs does a spider have?",
    "What is the boiling point of water in Kelvin?",
    "Explain recursion in ten words.",
    "Suggest a name for a cat.",
    "Convert 5 km to miles.",
    "What is the square root of 144?",
]

TOPICS = [
    "the history of the printing press", "how transformers process text",
    "the water cycle", "KV cache memory in LLM inference", "the French Revolution",
    "photosynthesis", "distributed databases", "black holes", "the stock market",
    "climate change", "the human immune system", "operating system schedulers",
    "renewable energy", "the Roman Empire", "quantum computing", "compilers",
]

INSTRUCTIONS = [
    "Summarize the following text in five bullet points.",
    "Read the document below and answer: what are the three main ideas?",
    "Rewrite the following passage in simpler language.",
    "Extract every named concept from the text below and explain each briefly.",
    "Write a critical review of the following essay.",
    "Translate the following text into French.",
    "Continue the following story for at least three paragraphs.",
]

FILLER_WORDS = (
    "system data model process memory token request batch latency throughput "
    "layer attention cache block schedule queue step value result method design "
    "example important because however therefore during between several often "
    "network signal energy structure history people theory change growth level "
    "analysis effect source pattern order sequence context output input stage"
).split()


def random_sentence(rng):
    n = rng.randint(8, 22)
    words = [rng.choice(FILLER_WORDS) for _ in range(n)]
    words[0] = words[0].capitalize()
    return " ".join(words) + "."


def random_paragraph(rng, topic):
    sents = [f"This section discusses {topic}."]
    sents += [random_sentence(rng) for _ in range(rng.randint(4, 9))]
    return " ".join(sents)


def make_short(rng):
    return rng.choice(SHORT_PROMPTS)


def make_medium(rng):
    topic = rng.choice(TOPICS)
    return f"Explain {topic} to a beginner. " + random_paragraph(rng, topic)


def make_long(rng, target_words=300):
    topic = rng.choice(TOPICS)
    parts = [rng.choice(INSTRUCTIONS), "", f"Document about {topic}:", ""]
    words = 0
    while words < target_words:
        p = random_paragraph(rng, topic)
        parts.append(p)
        words += len(p.split())
    return "\n\n".join(parts)


def any_prompt(rng: random.Random, total_prompt: int = 10):
    func = rng.choice([make_short, make_medium, make_long])
    return [ func(rng) for i in range(total_prompt) ]

