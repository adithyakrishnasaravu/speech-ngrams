# speech-ngrams

Tokenizes presidential speech text, spell-checks every token against a reference dictionary using minimum edit distance, and returns ranked correction candidates.

## Overview

Raw political text contains abbreviations, hyphenated compounds, and non-standard spellings that standard tokenizers mishandle. This tool applies a regex-based tokenizer that correctly handles constructs like `U.S.A.`, `$12.40`, and `82%`, then checks each token against a dictionary using a dynamic-programming minimum edit distance implementation with early termination and length-difference pruning for efficiency.

## Tech Stack

- **Python 3** — core language
- `nltk.tokenize.regexp_tokenize` — regex-pattern tokenizer
- Minimum edit distance (Levenshtein variant) — insertion cost 1, deletion cost 1, substitution cost 2; O(n·m) DP with early-exit threshold pruning
- Input corpus: `ghwb_sou1.txt` (George H.W. Bush State of the Union address)
- Reference dictionary: `words.txt`

## Project Structure

```
speech-ngrams/
├── ngram_lm.py     # Tokenizer, min-edit-distance spell checker, and main driver
├── ghwb_sou1.txt   # George H.W. Bush State of the Union speech (input corpus)
└── words.txt       # Reference dictionary for spell checking
```

## Usage

```bash
pip install nltk

python ngram_lm.py ghwb_sou1.txt
```

Each token in the input file is printed with its top-3 spelling suggestions (empty list if already correct).

## Results / Output

For each token, the script outputs a list: `[]` if the token is in the dictionary, or up to three nearest words ranked by minimum edit distance. Correct words such as `"Congress"` return `[]`; a misspelling like `"Congrss"` returns suggestions like `['Congress', 'Comers', 'Congers']`.
