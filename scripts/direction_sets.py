"""Run a configured writer ranking."""

import sys

from emotion_neurons.config import DirectionSetRunConfig, load_run_config
from emotion_neurons.direction_set_run import run_direction_sets

if __name__ == "__main__":
    run_direction_sets(load_run_config(DirectionSetRunConfig, sys.argv[1:]))
