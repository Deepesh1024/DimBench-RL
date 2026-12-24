#!/bin/bash
# SOLUTION=2 picks a second correct solution, written another way
if [ "${SOLUTION:-1}" = 2 ]; then cp /solution/drawings2_2.py /app/drawings2.py; else cp /solution/drawings2.py /app/drawings2.py; fi
