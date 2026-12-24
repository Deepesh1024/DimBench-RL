We compare models on the same questions, and the script that made our results table was a pile of quick fixes. Runs that crashed looked better than
they were, because unanswered questions were left out. We want to start again.

Write `/app/report.py` exactly as `/app/SPEC.md` describes. `/app/README.md` explains the project, and `/app/data` has real answers of three models
to try it on.

We will run your program on other data that follows the same specification: other models, splits and kinds, more crashes, strange replies, and the
same data with its lines, files and folders in another order.

Write everything into `/app/report.py`. It may import `scoring.py`, but do not change that file or anything else in `/app`. Python 3.12 with
NumPy. There is no internet access.
