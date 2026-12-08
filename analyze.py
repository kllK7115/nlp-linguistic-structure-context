"""Compare literal similarity and contextual interpretations of three utterances."""

import argparse
import csv
import re
from pathlib import Path

UTTERANCES = {
    "U1": "Please close the window.",
    "U2": "Can you close the window?",
    "U3": "It is cold in here.",
}
INTERPRETATIONS = {
    "I1": "The speaker states that the room temperature is low.",
    "I2": "The speaker asks whether the listener is able to close the window.",
    "I3": "The speaker wants the listener to close the window.",
}
CONTEXT = (
    "The window is open and the listener is sitting next to it. "
    "It is cold in here."
)
TEXT = (
    "Ahmed submitted his assignment late. Sara reopened it for him. "
    "Can you confirm that the new file is visible? The system shows the old version."
)
STOP = set("a an the i you it is can to in here that".split())


def terms(text):
    return set(re.findall(r"\b[a-z]+\b", text.lower())) - STOP


def jaccard(left, right):
    a, b = terms(left), terms(right)
    return len(a & b) / len(a | b) if a or b else 0.0


def rank(scores):
    highest = max(scores.values())
    return " | ".join(label for label, score in scores.items() if score == highest)


def compare(output, use_embeddings):
    output.mkdir(parents=True, exist_ok=True)
    utterances = {**UTTERANCES, "U3_with_context": CONTEXT}
    scores = [[jaccard(text, description) for description in INTERPRETATIONS.values()]
              for text in utterances.values()]
    methods = {"word_overlap": scores}
    if use_embeddings:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        left = model.encode(list(utterances.values()), normalize_embeddings=True)
        right = model.encode(list(INTERPRETATIONS.values()), normalize_embeddings=True)
        methods["embedding_cosine"] = (left @ right.T).tolist()

    with (output / "similarity.csv").open("w", encoding="utf-8", newline="") as handle:
        results = csv.writer(handle)
        results.writerow(["method", "utterance", *INTERPRETATIONS, "best"])
        for method, matrix in methods.items():
            for label, values in zip(utterances, matrix, strict=True):
                best = rank(dict(zip(INTERPRETATIONS, values, strict=True)))
                results.writerow([method, label, *(f"{v:.6f}" for v in values), best])

    sentences = re.findall(r"[^.!?]+[.!?]", TEXT)
    tokens = re.findall(r"\w+|[^\w\s]", TEXT)
    print(f"Illustrative message thread: {len(sentences)} sentences, {len(tokens)} tokens")
    if use_embeddings:
        import spacy
        from nltk.stem import PorterStemmer

        nlp = spacy.load("en_core_web_sm")
        stemmer = PorterStemmer()
        with (output / "syntax.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["word", "stem", "lemma", "pos", "head", "dependency"])
            for token in nlp("Sara reopened the assignment for Ahmed."):
                writer.writerow([token.text, stemmer.stem(token.text), token.lemma_,
                                 token.pos_, token.head.text, token.dep_])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--full", action="store_true", help="run embedding and syntax models")
    args = parser.parse_args()
    compare(args.output, args.full)
