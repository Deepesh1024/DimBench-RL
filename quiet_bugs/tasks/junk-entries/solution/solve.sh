#!/bin/bash
# SOLUTION=2 picks a second correct solution, written another way
if [ "${SOLUTION:-1}" = 2 ]; then cp /solution/scoring_2.py /app/scoring.py; else cp /solution/scoring.py /app/scoring.py; fi
