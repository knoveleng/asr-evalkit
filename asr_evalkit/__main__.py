"""Entry point for ``python -m asr_evalkit``.

Allows running the CLI without installing the package::

    python -m asr_evalkit --help
    python -m asr_evalkit --list-evaluators
    python -m asr_evalkit --evaluator whisper --model openai/whisper-large-v3 ...
"""

from asr_evalkit.cli import main

main()
