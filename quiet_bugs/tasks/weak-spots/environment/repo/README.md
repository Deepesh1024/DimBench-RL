# Where does a model fail?

An average hides things. Our small model, trained on drawings of plates, got 32% of the `pitch` questions right ("what is the distance between
the first and the last hole?"). That looked like a model that is learning. In fact it had learned a rule that only works for some plates: on
those it was right most of the time, and on the others almost never. We only found it later, by hand.

`examples/trained_2b.jsonl` has the real results of that model, one line per question:

```json
{"id": "test-14", "kind": "pitch", "ok": false, "meta": {"holes": 4, "hole_dia": 12.5, "width": 180.0, "small_text": false}}
```

`examples/shuffled.jsonl` has the same questions with answers that are right or wrong by chance, so there is nothing to find in it.
