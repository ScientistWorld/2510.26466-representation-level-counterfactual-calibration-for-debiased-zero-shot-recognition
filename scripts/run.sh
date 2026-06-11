#!/bin/bash
# Score the train/test split against all available final prediction artifacts.

set -e

cd /home/user

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py
