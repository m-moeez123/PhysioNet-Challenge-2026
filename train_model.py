#!/usr/bin/env python

# Do *not* edit this script. We will discard any changes.
# Entry point for training the Challenge model.
# Usage:  python train_model.py -d data -m model -v

import argparse
import sys

from helper_code import *
from team_code import train_model

def get_parser():
    description = 'Train the Challenge model.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-m', '--model_folder', type=str, required=True)
    parser.add_argument('-v', '--verbose', action='store_true')
    return parser

def run(args):
    train_model(args.data_folder, args.model_folder, args.verbose)

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
