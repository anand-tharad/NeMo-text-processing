"""Export the Hindi ITN grammars for the native Sparrowhawk runtime.

From the NeMo-text-processing fork root, activate the Pynini environment:

    conda activate hi-itn-dgx
    python -m nemo_text_processing.inverse_text_normalization.hi.export_sparrowhawk --output-dir /path/to/itn-grammars/hi

Point the deployment's asr.itn.grammar_dir at /path/to/itn-grammars.
The exporter writes classifier, verbalizer and output postprocessor FARs.
"""

from argparse import ArgumentParser
from pathlib import Path

import pynini

from nemo_text_processing.inverse_text_normalization.hi.taggers.tokenize_and_classify import ClassifyFst
from nemo_text_processing.inverse_text_normalization.hi.verbalizers.verbalize import VerbalizeFst
from nemo_text_processing.inverse_text_normalization.hi.verbalizers.verbalize_final import output_format


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    output_dir = parser.parse_args().output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Sparrowhawk handles the sentence token wrapper itself. Its verbalizer
    # archive accepts individual token classes, unlike VerbalizeFinalFst.
    archives = {
        "tokenize_and_classify": {"TOKENIZE_AND_CLASSIFY": ClassifyFst().fst},
        "verbalize": {"ALL": VerbalizeFst().fst, "REDUP": pynini.accep("REDUP")},
        "post_process": {"POSTPROCESSOR": output_format()},
    }
    for name, graphs in archives.items():
        with pynini.Far(str(output_dir / f"{name}.far"), mode="w") as archive:
            for rule, graph in sorted(graphs.items()):
                archive[rule] = graph


if __name__ == "__main__":
    main()
