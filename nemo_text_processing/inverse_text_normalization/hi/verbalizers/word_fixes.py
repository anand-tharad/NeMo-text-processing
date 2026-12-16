# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fixed corrections of known ASR mishearings, from data/word_fixes/word_fixes.tsv.

Each row: heard<TAB>corrected[<TAB>context]. Rows apply in file order, whole
words only. context names a right context from RIGHT_CONTEXTS; empty means any.
"""

import pynini

from nemo_text_processing.inverse_text_normalization.hi.graph_utils import NEMO_SIGMA
from nemo_text_processing.inverse_text_normalization.hi.utils import get_abs_path

_PUNCT = pynini.union(",", ".", "!", "?", ":", ";", "।", "॥")
_WORD_END = pynini.union("[EOS]", " ", _PUNCT)
_LEFT = pynini.union("[BOS]", " ")


def _followed_by(*words):
    return " " + pynini.union(*words) + _WORD_END


RIGHT_CONTEXTS = {
    "": _WORD_END,
    "postposition": _followed_by("में", "से", "पर", "पे", "का", "की", "के", "को", "तक"),
    # नाई (barber) before a copula or at the end is a misheard नहीं
    "copula_or_end": pynini.union(_followed_by("है", "हैं", "था", "थी", "थे"), "[EOS]"),
}


def load_rows(path=None):
    rows = []
    with open(path or get_abs_path("data/word_fixes/word_fixes.tsv"), encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if not parts[0] or parts[0].startswith("#"):
                continue
            context = parts[2] if len(parts) > 2 else ""
            if context not in RIGHT_CONTEXTS:
                raise ValueError(f"word_fixes.tsv: unknown context {context!r}")
            rows.append((parts[0], parts[1], context))
    return rows


def word_fixes_fst(path=None):
    """One rewrite per run of rows sharing a context, composed in file order."""
    graph = None
    group, group_context = [], None
    rows = load_rows(path) + [(None, None, None)]
    for heard, corrected, context in rows:
        if group and context != group_context:
            rule = pynini.cdrewrite(
                pynini.union(*[pynini.cross(h, c) for h, c in group]),
                _LEFT,
                RIGHT_CONTEXTS[group_context],
                NEMO_SIGMA,
            )
            graph = rule if graph is None else graph @ rule
            group = []
        if heard is not None:
            group.append((heard, corrected))
            group_context = context
    return (graph if graph is not None else pynini.closure(NEMO_SIGMA)).optimize()
