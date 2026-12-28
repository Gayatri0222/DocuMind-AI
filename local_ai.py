"""Built-in free engine: answers and summaries without any API key, account or credits.

It does not write new sentences. It picks the most relevant sentences that are already
in your documents, using the same embedding model that powers the search.
"""
from collections import Counter
import re

import numpy as np

from search import STOP_WORDS, keyword_score

MAX_ANSWER_SENTENCES = 3
MAX_SUMMARY_SENTENCES = 600  # keeps very long documents fast on a small free server

# Do not end a sentence after titles such as "Dr." or "Rs."
SENTENCE_END = re.compile(r"(?<=[.!?])(?<!\bDr\.)(?<!\bMr\.)(?<!\bMs\.)(?<!Mrs\.)(?<!\bSt\.)(?<!\bRs\.)(?<!\bNo\.)(?<!e\.g\.)(?<!i\.e\.)[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9])")
BULLET = re.compile(r"^\s*(?:[-•*▪●]|\d{1,2}[.)])\s+")
MONTHS = (r"January|February|March|April|May|June|July|August|September|October|November|December|"
          r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec")
FACT = re.compile(rf"\d|\b(?:{MONTHS})\b")
TAKEAWAY = re.compile(r"\b(must|should|key|important|require[sd]?|result[sd]?|conclude[sd]?|conclusion|"
                      r"recommend(?:s|ed)?|goal|aim|total|increase[sd]?|reduce[sd]?|saved?|entitled|only)\b",
                      re.IGNORECASE)
CONCEPT = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})(?:[ -](?:[A-Z][a-z]+|[A-Z]{2,}))+\b")
CATEGORIES = {
    "Employee handbook or policy": ("employee", "leave", "policy", "handbook", "salary", "holiday"),
    "Report": ("report", "findings", "results", "analysis", "performance", "study"),
    "Research paper": ("abstract", "methodology", "references", "literature", "hypothesis", "et al"),
    "Resume": ("experience", "education", "skills", "resume", "curriculum vitae", "internship"),
    "Legal document": ("agreement", "clause", "hereby", "party", "liability", "contract"),
    "Invoice or financial document": ("invoice", "amount due", "tax", "payment", "balance sheet", "revenue"),
    "Manual or guide": ("install", "step", "guide", "manual", "troubleshooting", "instructions"),
}
EXTRA_STOP_WORDS = STOP_WORDS | {
    "will", "all", "not", "may", "has", "have", "had", "each", "per", "they", "them", "than", "then",
    "also", "such", "other", "more", "most", "some", "into", "over", "after", "before", "must", "should",
    "was", "been", "being", "our", "your", "his", "her", "one", "two", "page", "within", "during",
    "only", "but", "if", "no", "so", "up", "out", "we", "he", "she", "use", "used", "using",
}


# ==================== SENTENCES ====================

def split_sentences(text):
    """Return (sentences, headings). PDF line wrapping is joined back together first."""
    blocks, current, headings = [], "", []

    def flush():
        nonlocal current
        if current:
            blocks.append(current)
        current = ""

    lines = text.split("\n")
    for position, raw in enumerate(lines):
        line = " ".join(raw.split())
        if not line or set(line) <= set("=-_*# "):
            flush()
            continue
        following = lines[position + 1].strip() if position + 1 < len(lines) else ""
        looks_like_title = (len(line) <= 60 and len(line.split()) <= 8 and line[-1] not in ".!?,;"
                            and line[0].isupper() | line[0].isdigit()
                            and (not following or following[0].isupper() or following[0].isdigit()
                                 or set(following) <= set("=-")))
        if looks_like_title and (not current or current[-1] in ".!?:"):
            flush()
            headings.append(BULLET.sub("", line).strip(" :#"))
            continue
        if BULLET.match(line):
            flush()
            line = BULLET.sub("", line)
        current = f"{current} {line}".strip()
    flush()

    sentences = []
    for block in blocks:
        for sentence in SENTENCE_END.split(block):
            sentence = sentence.strip()
            if 25 <= len(sentence) <= 500 and len(sentence.split()) >= 4:
                sentences.append(sentence)
    return sentences, headings


def as_markdown(sentence):
    """Stop document text from being interpreted as Markdown, HTML or images."""
    return re.sub(r"([\\`*_\[\]<>#|!~])", r"\\\1", sentence)


# ==================== ANSWERS ====================

def answer_from_sources(question, sources, embedder):
    """Choose the best sentences from the retrieved passages. Returns "" if none fit."""
    candidates = []  # (sentence, source number)
    for source in sources:
        for sentence in split_sentences(source["excerpt"])[0]:
            # Chunks can start or end mid-sentence: keep the complete copy only.
            if not sentence[0].isupper() and not sentence[0].isdigit():
                continue
            if any(sentence in kept for kept, _ in candidates):
                continue
            candidates = [(s, n) for s, n in candidates if s not in sentence]
            candidates.append((sentence, source["number"]))
    if not candidates:
        return ""

    vectors = embedder.encode([question] + [s for s, _ in candidates])
    similarity = vectors[1:] @ vectors[0]
    scores = [0.65 * float(sim) + 0.35 * keyword_score(question, text)
              for sim, (text, _) in zip(similarity, candidates)]
    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
    best = scores[order[0]]
    if best < 0.2:
        return ""
    chosen = [i for i in order[:MAX_ANSWER_SENTENCES] if scores[i] >= best * 0.7]
    lines = [f"- {as_markdown(candidates[i][0])} [{candidates[i][1]}]" for i in chosen]
    return "From your documents:\n\n" + "\n".join(lines)


# ==================== SUMMARIES ====================

def _words(text):
    return [w for w in re.findall(r"[a-z][a-z-]{2,}", text.lower()) if w not in EXTRA_STOP_WORDS]


def _unique(items, limit):
    seen, result = set(), []
    for item in items:
        if item and item.lower() not in seen:
            seen.add(item.lower())
            result.append(item)
    return result[:limit]


def _category(text):
    lowered = text.lower()
    scores = {name: sum(bool(re.search(rf"\b{re.escape(w)}", lowered)) for w in words)
              for name, words in CATEGORIES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "Unclear"


def summarize(pages, embedder):
    """Extractive summary in the same shape as the AI summary."""
    full_text = "\n".join(page["text"] for page in pages)
    sentences, headings = split_sentences(full_text)
    sentences = list(dict.fromkeys(sentences)) or [" ".join(full_text.split())[:500]]
    if len(sentences) > MAX_SUMMARY_SENTENCES:  # sample evenly across the whole document
        step = len(sentences) / MAX_SUMMARY_SENTENCES
        sentences = [sentences[int(i * step)] for i in range(MAX_SUMMARY_SENTENCES)]

    # A sentence is important if it is close to the "average meaning" of the document.
    vectors = embedder.encode(sentences)
    centre = vectors.mean(axis=0)
    centre /= np.linalg.norm(centre) or 1.0
    ranked, repeats = [], []
    for i in np.argsort(-(vectors @ centre)):
        i = int(i)
        if ranked and float(np.max(vectors[ranked] @ vectors[i])) > 0.88:
            repeats.append(i)  # says the same as a sentence already chosen
        else:
            ranked.append(i)

    def in_order(indexes):
        return [sentences[i] for i in sorted(indexes)]

    overview = in_order(ranked[:3])
    detail = in_order(ranked[:12])
    paragraphs = [" ".join(as_markdown(s) for s in detail[i:i + 4]) for i in range(0, len(detail), 4)]

    words = Counter(_words(full_text))
    topics = _unique(headings, 8) or [w.title() for w, _ in words.most_common(8)]
    concepts = Counter(m.group(0) for line in full_text.split("\n") for m in CONCEPT.finditer(line)
                       if m.group(0).split()[0].lower() not in EXTRA_STOP_WORDS and not m.group(0).isupper())
    important = _unique([c for c, n in concepts.most_common() if n > 1], 10) \
        or [w for w, _ in words.most_common(10)]

    takeaways = [i for i in ranked if TAKEAWAY.search(sentences[i])][:5] or ranked[:5]
    facts = [i for i in ranked if FACT.search(sentences[i])][:8]

    return {
        "category": _category(full_text),
        "overview": " ".join(as_markdown(s) for s in overview),
        "detailed_summary": "\n\n".join(paragraphs),
        "key_topics": topics,
        "important_concepts": important,
        "key_takeaways": [as_markdown(s) for s in in_order(takeaways)],
        "dates_and_facts": [as_markdown(s) for s in in_order(facts)],
        "warning": None,
    }
