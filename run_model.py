#!/usr/bin/env python

# Do *not* edit this script. We will discard any changes.
# Entry point for running (inference) the trained Challenge model.
# Usage:  python run_model.py -d data -m model -o outputs -v

import argparse
import os
import sys

from helper_code import *
from team_code import load_model, run_model

def get_parser():
    description = 'Run the trained Challenge model.'
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('-d', '--data_folder', type=str, required=True)
    parser.add_argument('-m', '--model_folder', type=str, required=True)
    parser.add_argument('-o', '--output_folder', type=str, required=True)
    parser.add_argument('-v', '--verbose', action='store_true')
    return parser

def run(args):
    # Load the trained model.
    if args.verbose:
        print('Loading the Challenge model...')

    model = load_model(args.model_folder, args.verbose)

    # Find the records.
    if args.verbose:
        print('Finding the Challenge data...')

    patient_data_file = os.path.join(args.data_folder, DEMOGRAPHICS_FILE)
    records = find_patients(patient_data_file)
    num_records = len(records)

    if num_records == 0:
        raise FileNotFoundError('No data were provided.')

    # Run the model on the records.
    if args.verbose:
        print('Running the Challenge model on the data...')

    results = {}
    for i, record in enumerate(records):
        if args.verbose:
            print(f'    {i+1}/{num_records}...')

        binary_output, probability_output = run_model(model, record, args.data_folder, args.verbose)
        record_id = record[HEADERS['bids_folder']]
        results[record_id] = (binary_output, probability_output)

    # Save the outputs.
    if args.verbose:
        print('Saving the Challenge outputs...')

    os.makedirs(args.output_folder, exist_ok=True)
    output_file = update_demographics_table(patient_data_file, args.output_folder, results)

    if args.verbose:
        print(f'Outputs saved to: {output_file}')
        print('Done.')

if __name__ == '__main__':
    run(get_parser().parse_args(sys.argv[1:]))
