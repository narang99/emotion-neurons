"""Reproduction of "Open-Weight LLM Fine-Tuning Defenses are Susceptible to
Simple Attacks" (Kuo, Smith, Yadav; arXiv 2605.26526) on Qwen3-8B."""

from refabl import storage

# Runs on package import, before any submodule imports transformers/datasets.
storage.configure_hf_cache()


def main() -> None:
    from refabl.cli import main as cli_main

    cli_main()
