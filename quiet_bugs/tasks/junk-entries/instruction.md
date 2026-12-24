`/app/scoring.py` grades model replies, and it is too generous to replies with junk in them.

A hole table with one extra row should score lower than the same table without it. That works when the extra row is an object. But this reply
gets full marks:

```python
key   = '[{"kind": "plain", "count": 2, "dia": 6.6}]'
reply = '<answer>[{"kind": "plain", "count": 2, "dia": 6.6}, "see note 3"]</answer>'
score(reply, key, "records")   # 1.0, should be 0.5
```

And when the key is an empty list, a reply with only junk in it stops the program with an error. In training, one such reply ends the run.

Fix `/app/scoring.py` so that all of this holds:

1. Every entry of a list reply counts as an entry, also when it is of the wrong type. It matches nothing and costs as much as any other wrong
   entry. This goes for every scorer that compares a list with a list.
2. `score()` and `item_score()` return a finite number from 0 to 1 for any reply text and never raise an error. Models write very long numbers,
   very deep nesting and broken JSON.
3. One absurd value costs only that value. The rest of the reply is still scored as usual.
4. Replies that are scored correctly today keep exactly the same score, and the functions keep their names and arguments.

Change only `/app/scoring.py`. Python 3.12, standard library only. There is no internet access.
