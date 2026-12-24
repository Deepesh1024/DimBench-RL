#!/bin/bash
# SOLUTION=2 picks a second correct solution, written another way
if [ "${SOLUTION:-1}" = 2 ]; then cp /solution/weak_spots_2.py /app/weak_spots.py; else cp /solution/weak_spots.py /app/weak_spots.py; fi
