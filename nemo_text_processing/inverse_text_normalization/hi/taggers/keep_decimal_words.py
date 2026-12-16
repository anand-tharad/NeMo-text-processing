"""Keep spoken decimals as words (export flag HI_ITN_KEEP_DECIMAL_WORDS=1).

The translation model garbles ITN digits ("मोर देन 2.1 और" -> "more than 2. and") but
translates the spoken words ("टू पॉइंट वन" -> "two point one"). With the flag, a phrase
  number words + पॉइंट/पॉइन्ट/प्वाइंट/पोइंट/दशमलव + number words
is passed through word by word as plain tokens, and no number rule may consume a
decimal marker word. Rationale: Deployment-Services-Setup nmt/README.md (Numbers in translation).
"""

import os

import pynini
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.hi.graph_utils import NEMO_SIGMA, NEMO_WHITE_SPACE
from nemo_text_processing.inverse_text_normalization.hi.taggers.transcript_numbers import (
    POINTS,
    spelling_key,
    transcript_spelling,
)
from nemo_text_processing.inverse_text_normalization.hi.utils import get_abs_path

ENV_FLAG = "HI_ITN_KEEP_DECIMAL_WORDS"


def enabled() -> bool:
    return os.environ.get(ENV_FLAG, "0").strip().lower() in ("1", "true", "yes", "on")


def _inputs(words):
    """Acceptor of every spelling that the transcript grammar reads as one of ``words``."""
    keys = pynini.union(*sorted({spelling_key(w) for w in words}))
    accepted = pynini.project(transcript_spelling() @ keys, "input")
    accepted = pynini.arcmap(accepted, map_type="rmweight")
    return pynini.determinize(accepted.rmepsilon()).minimize().arcsort()


def keep_decimal_words():
    """-> (span, no_point): span tags each word of a decimal phrase as its own name token;
    no_point accepts only inputs without a decimal marker (restricts the number classes)."""
    with open(get_abs_path("data/numbers/transcript_numbers.tsv"), encoding="utf-8") as lexicon:
        number_words = {line.rstrip("\n").split("\t")[2] for line in lexicon if line.strip()}
    number = _inputs(number_words)
    point = _inputs(POINTS.split())

    gap = pynini.closure(NEMO_WHITE_SPACE, 1)
    separator = pynini.cross(gap, '" } tokens { name: "')
    run = number + pynini.closure(separator + number)
    span = pynutil.insert('name: "') + run + separator + point + separator + run + pynutil.insert('"')

    contains_point = pynini.determinize((NEMO_SIGMA + point + NEMO_SIGMA).rmepsilon()).minimize()
    no_point = pynini.difference(NEMO_SIGMA, contains_point).optimize()
    return span.optimize(), no_point
