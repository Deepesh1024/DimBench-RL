#!/bin/bash
# SOLUTION=2 picks a second correct solution, written another way
if [ "${SOLUTION:-1}" = 2 ]; then cp /solution/report_2.py /app/report.py; else cp /solution/report.py /app/report.py; fi
