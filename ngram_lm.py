"""Tokenizer and spell-checker using minimum edit distance for NLP text processing."""

import sys
import re
from nltk.tokenize import regexp_tokenize


def tokenize(s):
    """Tokenize a string using a regex pattern covering common English text forms.

    Handles abbreviations (e.g. U.S.A.), hyphenated words, currency and
    percentages, ellipses, and standard punctuation tokens.

    Args:
        s: Input string to tokenize.

    Returns:
        List of token strings.
    """
    pattern = r'''(?x)              # set flag to allow verbose regexps
      (?:[A-Z]\.)+               # abbreviations, e.g. U.S.A.
    | \w+(?:-\w+)*               # words with optional internal hyphens
    | \$?\d+(?:\.\d+)?%?         # currency and percentages, e.g. $12.40, 82%
    | \.\.\.                     # ellipsis
    | [][.,;"'?():_'-]           # these are separate tokens; includes ], [
    '''
    tokens = regexp_tokenize(s, pattern)
    return tokens


def min_edit_distance(s1, s2, d1):
    """Compute the minimum edit distance between two strings with early termination.

    Uses insertion cost 1, deletion cost 1, and substitution cost 2. Aborts
    early if the current row's minimum already exceeds the threshold d1.

    Args:
        s1: Source string.
        s2: Target string.
        d1: Current best known distance; used as an early-exit threshold.

    Returns:
        Minimum edit distance as an integer, or d1+1 if the threshold is exceeded.
    """
    n = len(s1)
    m = len(s2)
    dp = [[0 for j in range(m + 1)] for i in range(n + 1)]
    dp[0][0] = 0
    insert_cost = 1
    delete_cost = 1
    substitute_cost = 2
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + delete_cost
    for j in range(1, m + 1):
        dp[0][j] = dp[0][j - 1] + insert_cost

    for i in range(1, n + 1):
        if min(dp[i - 1]) > d1:
            return d1 + 1
        for j in range(1, m + 1):
            sub_cost = 0 if s1[i - 1] == s2[j - 1] else substitute_cost
            dp[i][j] = min(
                dp[i - 1][j] + delete_cost,
                dp[i][j - 1] + insert_cost,
                dp[i - 1][j - 1] + sub_cost
            )
    return dp[n][m]


def spellcheck(w, correct_words):
    """Return spelling suggestions for a potentially misspelled word.

    If the word is found in the dictionary an empty list is returned. Otherwise
    up to three nearest words by minimum edit distance are returned.

    Args:
        w: Word string to check.
        correct_words: Set of correctly spelled words.

    Returns:
        Empty list if w is correctly spelled, or a list of up to 3 suggestions.
    """
    if w in correct_words:
        return []
    else:
        distances = []
        d1 = float('inf')
        for word in correct_words:
            if abs(len(w) - len(word)) > 2:
                continue
            distance = min_edit_distance(w, word, d1)
            d1 = min(distance, d1)
            distances.append((distance, word))
        distances.sort()
        suggestions = [distances[i][1] for i in range(min(3, len(distances)))]
        return suggestions


def load_dictionary(fname):
    """Load a set of correctly spelled words from a plain-text file.

    Args:
        fname: Path to a file containing one word per line (or whitespace-separated).

    Returns:
        Set of word strings.
    """
    with open(fname) as fp:
        correct_words = set(fp.read().split("\n"))
    return correct_words


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 ngram_lm.py filename")
        sys.exit(1)

    with open(sys.argv[1]) as fp:
        full_text = fp.read()

    tokens = tokenize(full_text)

    correct_words = load_dictionary("words.txt")
    for token in tokens:
        print(spellcheck(token, correct_words))


if __name__ == '__main__':
    main()
