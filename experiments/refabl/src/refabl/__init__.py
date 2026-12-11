"""Qwen refusal defense training and evaluation."""

from refabl import storage

# Runs on package import, before any submodule imports transformers/datasets.
storage.configure_hf_cache()


def main() -> None:
    from refabl.cli import main as cli_main

    cli_main()
