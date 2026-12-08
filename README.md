# From Linguistic Structure to Context

**Project by Khalid**

Can two sentences be semantically similar yet convey different intentions? This NLP project compares sentence and word structure with interpretation in context. It uses classroom messages and a short dialogue about an open window.

## Sentence similarity and speaker intent

| Utterance | Best match in the recorded embedding run | Cosine similarity |
| --- | --- | ---: |
| Please close the window. | I3 · Request to close the window | 0.527831 |
| Can you close the window? | I2 · Question about ability | 0.663803 |
| It is cold in here. | I1 · Statement about temperature | 0.329861 |

If the window is open and the listener is next to it, “It is cold in here” can also function as an indirect request to close the window. The recorded model ranked the literal interpretation first when given the sentence alone. Cosine similarity is a ranking score and does not establish speaker intent.

In the offline word-overlap comparison, the sentence alone tied all three candidates at zero. Adding the window context ranked the request first. Shared words account for that change, so the comparison does not establish pragmatic understanding.

## Earlier stages of the pipeline

| Stage | Example | Output |
| --- | --- | --- |
| Segmentation and tokenization | A four-sentence message thread | 4 sentences and 29 tokens, including punctuation |
| Morphology | reopened · assignments · unhelpful | re- / open / -ed · assign / -ment / -s · un- / help / -ful |
| Stemming and lemmatization | studying | Porter stem **studi** and contextual lemma **study** |
| POS and dependency parsing | Sara reopened the assignment for Ahmed. | **reopened** is a verb and the root; **Sara** is its subject |
| Coreference | Ahmed contacted Omar after he uploaded the file. | **he** can refer to either Ahmed or Omar |

Morphology and coreference examples are annotated by hand. The optional model path computes POS tags, dependency relations, and lemmas.

## Run

Run the standard-library comparison for token counts and word overlap:

```bash
python analyze.py
```

The [word-overlap output](results/similarity.csv) includes the temperature sentence with and without explicit context. Ties are preserved. To run MiniLM embeddings and spaCy/NLTK syntax analysis as well:

```bash
python -m pip install spacy nltk sentence-transformers
python -m spacy download en_core_web_sm
python analyze.py --full --output results/full
```

The offline comparison was executed. The table uses [recorded MiniLM scores](results/reported_embeddings.csv) transcribed from the supplied project document. The optional model path requires external model downloads and was not rerun during this build.

[MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [spaCy linguistic features](https://spacy.io/usage/linguistic-features)
