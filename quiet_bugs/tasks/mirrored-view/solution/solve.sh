#!/bin/bash
# SOLUTION=2 picks a second correct solution: it keeps the sizes between the views
if [ "${SOLUTION:-1}" = 2 ]; then cp /solution/v3_2.py /app/dimbench_rfq/v3.py; else cp /solution/v3.py /app/dimbench_rfq/v3.py; fi
