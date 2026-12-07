# Relation extraction (RE): architecture decisions and implementation instructions

Audience: an implementing agent (for example Claude Haiku) working on Partner 2's part of the project.
Source of requirements: `README.md` sections 3 to 6 and the TODO list in `notebooks/02_re.ipynb`.

Read this whole file once before you start. Then do the work packages (WP) in order. Do not skip the
acceptance checks. If a check fails, fix it before moving on. If something here contradicts the code,
stop and report the contradiction instead of guessing.

---

## Part A. Architecture decisions

Each decision has an id. Refer to ids in code comments and commit messages.

### ADR-1. Unit of prediction is a concept pair per abstract

- **Decision.** One example = `(pmid, chemical_mesh_id, disease_mesh_id)`. Label 1 if that pair is in
  `doc.relations`, else 0.
- **Why.** Gold relations are abstract-level and link MeSH ids, not mention spans (`docs/data_schema.md`).
  EDA section 8.2 shows every gold relation has both ids mentioned in the abstract, so every positive is
  reachable from the candidate set.
- **Consequence.** Mentions are only used to build the model input. Scoring is on id pairs.

### ADR-2. Candidates are all chemical x disease pairs in the abstract

- **Decision.** For every abstract take the set of real MeSH ids of Chemical mentions and the set for
  Disease mentions (composite mentions expand to all their ids; skip mentions with no id), then form the
  product. Do not restrict to same-sentence pairs.
- **Why.** README task 1. Restricting to same-sentence pairs would cap recall at about 70 to 76 percent
  (24 to 30 percent of gold relations are cross-sentence, EDA 8.3). Expected ratio is about 4 negatives per
  positive (EDA 8.4).
- **Consequence.** `same_sentence` is stored as a flag so results can be split by scope later.

### ADR-3. Sentence splitting reuses the EDA approach

- **Decision.** Copy the `pysbd` splitter with the regex fallback from `notebooks/00_eda_bc5cdr.ipynb`
  (section 8.3) into `src/re_data.py`. Do not import from the notebook.
- **Why.** The EDA numbers (24 to 30 percent cross-sentence) were computed with this splitter, so reusing it
  keeps the write-up consistent. `pysbd` is already in `requirements.txt`.

### ADR-4. Two baselines, no learning

- **Decision.** (a) Abstract co-occurrence: predict positive for every candidate. (b) Same-sentence
  co-occurrence: predict positive when the two concepts share at least one sentence.
- **Why.** README task 2. They bracket the problem: (a) gives recall 1.0 and precision about 0.2, (b) gives
  higher precision but recall capped by the cross-sentence share.

### ADR-5. Classifier is BiomedBERT with entity markers over the whole abstract

- **Decision.** Use `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` (same encoder as NER, already
  cached on the machine that ran NER). Insert marker tokens around every mention of the two concepts in the
  candidate pair. Classification head input = concatenation of three vectors: the `[CLS]` hidden state, the
  mean hidden state at all `[CHEM]` start-marker positions, the mean hidden state at all `[DIS]`
  start-marker positions. Linear layer to 2 classes.
- **Why.** README task 3 suggests BERT with entity markers over the abstract. Using the whole abstract keeps
  cross-sentence pairs reachable. Averaging over all mentions of a concept matches the concept-level label.
- **Markers.** Four new special tokens: `[CHEM]`, `[/CHEM]`, `[DIS]`, `[/DIS]`. Add them to the tokenizer and
  call `resize_token_embeddings`. Markers are inserted as text, with one space on each side.
- **Rejected.** Sentence-level classification (loses cross-sentence pairs). Graph or document-graph models
  (too heavy for this project). Typed punctuation markers without new tokens (pooling positions are harder to
  find reliably).

### ADR-6. Plain PyTorch training loop, not `transformers.Trainer`

- **Decision.** Write a short explicit loop in `src/re_model.py`.
- **Why.** `requirements.txt` pins very recent `transformers` and `accelerate`; Trainer arguments change
  between versions. A plain loop only depends on `AutoModel`, `AutoTokenizer` and
  `get_linear_schedule_with_warmup`, which are stable.

### ADR-7. Imbalance handling is a weighted loss plus a tuned threshold

- **Decision.** Cross-entropy with class weights `[1.0, n_neg / n_pos]` computed on the training split.
  After each epoch pick the probability threshold (grid 0.05 to 0.95, step 0.05) that maximises positive-class
  F1 on dev. Keep the checkpoint and threshold of the best dev F1. Apply that single threshold to test.
- **Why.** README task 4 asks for precision, recall and F1 on the positive class, not accuracy.
- **Rejected.** Down-sampling negatives (throws away data on a small corpus).

### ADR-8. Data splits

- **Decision.** Train on `train`, select epoch and threshold on `dev`, report once on `test`. Do not train on
  dev or test. Do not tune anything on test.
- **Why.** Clean evaluation. Final train+dev retraining is out of scope.

### ADR-9. Evaluation is micro P/R/F1 over (pmid, chemical_id, disease_id) triples

- **Decision.** Predicted positive set vs gold set from `doc.relations`. Reuse `prf` from `src/ner_eval.py`.
  Report overall, and recall split by `same_sentence` vs cross-sentence.
- **Why.** Same scoring style as NER (README section 4 points to `src/ner_eval.py`). For end-to-end, gold is
  always the gold relations of the processed file, so missing NER predictions lower recall automatically.

### ADR-10. End-to-end run uses the same model and threshold

- **Decision.** Generate candidates from `data/predictions/ner_test.jsonl` entities, score with the same
  checkpoint, use the same threshold as ADR-7, evaluate against gold relations of
  `data/processed/bc5cdr_test.jsonl`.
- **Why.** The gap between gold-entity and end-to-end F1 is the cascade finding (README section 5).

### ADR-11. Truncation: tail truncation in v1, measured

- **Decision.** Tokenise with `max_length=512, truncation=True`. If a pair loses all markers of a concept,
  that concept's pooling falls back to the `[CLS]` position. Count how many candidates are affected and print
  the number. Only if more than 2 percent of candidates are affected, implement the refinement in WP4 step 6.
- **Why.** Most abstracts fit in 512 subwords. Do the simple thing first and measure.

### ADR-12. Code lives in `src/`, notebook stays thin

- **Decision.** Logic goes in `src/re_*.py` with tests in `tests/test_re.py`. `notebooks/02_re.ipynb` only
  imports, calls functions, shows tables and plots, and holds the written interpretation.
- **Why.** Matches how the NER part is organised and keeps everything testable without downloading a model.

### ADR-13. Reproducibility and hygiene

- Seed 42 for `random`, `numpy`, `torch`. Sorted, deterministic candidate order.
- Never edit anything under `data/processed/`. Never commit `data/`, `models/`, `.venv/`, `*.pt`.
- Work on branch `partner2-re`. Run `ruff check` and `ruff format --check` before every commit.
- No new dependencies. Everything needed is in `requirements.txt` (`torch`, `transformers`, `pandas`,
  `numpy`, `scikit-learn`, `pysbd`, `matplotlib`, `pytest`). Note `nbformat` is not listed; do not rely on it.

### ADR-14. Sanity numbers to check against

These follow from EDA section 8 and let you catch bugs early (gold entities, all splits):

- Negatives per positive over all pairs: about 4.1 to 4.2.
- Abstract co-occurrence baseline: recall exactly 1.0, precision about 0.19 to 0.20, F1 about 0.32 to 0.33.
- Same-sentence baseline: recall at most about 0.70 to 0.76 (it cannot find cross-sentence positives),
  precision clearly higher than 0.20.
- Total gold relations about 3,116 across the three splits.

If your numbers are far from these, you have a bug. Do not "explain" a mismatch in the write-up.

---

## Part B. Target file layout

New files (create):

```
src/re_data.py            sentence splitting, candidates, marker insertion
src/re_baseline.py        the two co-occurrence baselines
src/re_model.py           dataset, model, training loop, scoring
src/re_eval.py            pair scoring, threshold search, scope split, cascade report
tests/test_re.py          unit tests, no model download
```

Edit (only these): `notebooks/02_re.ipynb`, `README.md` (small update at the end, WP9).

Generated, gitignored: `data/predictions/re_*`, `models/re_biomedbert/`.

Do not touch: `data/processed/*`, `src/bc5cdr_io.py`, `src/ner_*.py`, `src/normalize.py`,
`notebooks/00_*.ipynb`, `notebooks/01_*.ipynb`, existing tests.

Existing API you will use (do not change it):

```python
from src.bc5cdr_io import Document, Entity, Relation, NO_MESH_ID, load_jsonl, save_jsonl
# Document: pmid, title, abstract, entities: list[Entity], relations: list[Relation], .text property
# Entity (frozen): start, end (exclusive, offsets into doc.text), text, type ("Chemical"|"Disease"),
#                  mesh_ids: tuple[str, ...]  ->  ("-1",) in Python objects when no id
# Relation (frozen): chemical_id, disease_id, type="CID"
from src.ner_eval import prf   # prf(tp, fp, fn) -> {"precision","recall","f1","tp","fp","fn"}
from src.ner_data import ENTITY_TYPES  # ("Chemical", "Disease")
```

Important: `load_jsonl` turns an empty `mesh_ids` list back into `("-1",)`. Always test ids with
`mid != NO_MESH_ID`.

---

## Part C. Work packages

General rules for every WP:

1. Run commands from the project root (`/Users/jstamaria/nlp/nlp` or the clone folder).
2. Use `python -m pytest`, never plain `pytest`.
3. Every public function gets a one-line docstring and type hints, in the style of `src/ner_eval.py`.
4. After each WP: run the listed check, then `ruff check src tests` and `ruff format src tests`.
5. Commit after each WP with a short message, for example `Add RE candidate generation (ADR-2)`.

### WP0. Branch and environment check

1. `git checkout -b partner2-re`
2. Confirm data exists: `ls data/processed/` shows `bc5cdr_train.jsonl`, `bc5cdr_dev.jsonl`,
   `bc5cdr_test.jsonl`. If missing, follow `README.md` section 2 (download, unzip, prepare).
3. `python -m pytest -q` passes (22 tests).
4. Check for NER predictions: `ls data/predictions/`. If `ner_dev.jsonl` and `ner_test.jsonl` are missing, do
   not fabricate them. Continue with WP1 to WP7 and stop before WP8; tell the user the two files are needed.

**Acceptance:** branch exists, tests green, you know whether the NER prediction files exist.

### WP1. `src/re_data.py`: sentences and candidates

Contents, in this order.

1. Imports: `re`, `itertools.product`, `dataclasses`, and from `src.bc5cdr_io` the names listed above.
2. `sentence_spans(text: str) -> list[tuple[int, int]]` and `sentence_index(spans, offset) -> int`.
   Copy the pysbd-with-regex-fallback logic from the EDA notebook (section 8.3 code cell). Keep the
   `warnings.catch_warnings()` guard around `import pysbd`. Expose `SPLITTER` (`"pysbd"` or `"regex"`).
   If spans are empty return `[(0, len(text))]`.
3. Dataclass:

```python
@dataclass(frozen=True)
class Candidate:
    pmid: str
    chemical_id: str
    disease_id: str
    label: int                       # 1 if in doc.relations else 0
    same_sentence: bool              # concepts share at least one sentence
    chem_spans: tuple[tuple[int, int], ...]   # all mention spans of the chemical id, sorted
    dis_spans: tuple[tuple[int, int], ...]    # all mention spans of the disease id, sorted
```

4. `generate_candidates(doc: Document) -> list[Candidate]`:
   - Build two dicts `chem_mentions: dict[str, set[tuple[int,int]]]` and `dis_mentions` mapping a real MeSH
     id to the set of `(start, end)` spans of mentions carrying it. Loop over `doc.entities`; for each
     `mid in e.mesh_ids` with `mid != NO_MESH_ID`, add to the dict that matches `e.type`.
   - `spans = sentence_spans(doc.text)`. A concept's sentence set is
     `{sentence_index(spans, s) for s, _ in mention_spans}`.
   - `gold = {(r.chemical_id, r.disease_id) for r in doc.relations}`.
   - For `c, d in product(sorted(chem_mentions), sorted(dis_mentions))`: create a `Candidate` with
     `label=int((c, d) in gold)`, `same_sentence=bool(sent_c & sent_d)`, spans sorted tuples.
   - Return the list (deterministic order from the sorted product).
5. `generate_all(docs: list[Document]) -> list[tuple[Document, Candidate]]`: flat list pairing each
   candidate with its document, preserving document order.
6. `mark_text(text, chem_spans, dis_spans) -> str`:

```python
def mark_text(text, chem_spans, dis_spans):
    """Insert [CHEM]..[/CHEM] and [DIS]..[/DIS] around mentions (ADR-5)."""
    items = [(s, e, "CHEM") for s, e in chem_spans] + [(s, e, "DIS") for s, e in dis_spans]
    items.sort(key=lambda x: (x[0], -(x[1] - x[0])))   # by start, longer first
    kept, last_end = [], -1
    for s, e, role in items:          # drop any span that overlaps an already kept one
        if s >= last_end:
            kept.append((s, e, role))
            last_end = e
    out = text
    for s, e, role in reversed(kept):  # right to left so earlier offsets stay valid
        out = out[:s] + f"[{role}] " + out[s:e] + f" [/{role}]" + out[e:]
    return out
```

7. `class_balance(cands: list[Candidate]) -> dict`: returns `{"n": ..., "pos": ..., "neg": ..., "neg_per_pos": ...}`.

**Acceptance (put these in `tests/test_re.py` in WP7, but run them now in a scratch cell):**
- For train, dev, test: `neg_per_pos` about 4.1 to 4.2 (ADR-14).
- Sum of `label` over all candidates in a split equals the number of distinct
  `(pmid, chemical_id, disease_id)` gold relations in that split (EDA 8.2 says all are reachable).
- `mark_text("Aspirin caused ulcers.", [(0, 7)], [(15, 21)])` returns
  `"[CHEM] Aspirin [/CHEM] caused [DIS] ulcers [/DIS]."`

### WP2. `src/re_eval.py`: scoring

1. `gold_triples(docs) -> set[tuple[str, str, str]]`: `{(d.pmid, r.chemical_id, r.disease_id) ...}`.
2. `pair_scores(gold_docs, predicted: set[tuple[str, str, str]]) -> dict`: compute
   `tp = len(gold & predicted)`, `fp = len(predicted - gold)`, `fn = len(gold - predicted)`, return
   `prf(tp, fp, fn)`. Only count predictions whose pmid is in the gold docs.
3. `predicted_triples(cands, scores, threshold) -> set`: triples of candidates with `score >= threshold`.
   `cands` is the list of `Candidate`; `scores` a same-length sequence of floats.
4. `best_threshold(cands, scores, gold_docs, grid=None) -> tuple[float, dict]`: default grid is
   `[i / 20 for i in range(1, 20)]` (0.05 to 0.95). For each threshold compute `pair_scores`; return the
   threshold with the highest F1 and its score dict. Ties: take the larger threshold.
5. `scope_recall(gold_docs, cands, predicted) -> dict`: for gold triples that are positive candidates,
   split by `Candidate.same_sentence`; return `{"same_sentence": {"gold": n, "found": n, "recall": r},
   "cross_sentence": {...}}`. Gold triples with no candidate (only possible in end-to-end) go in a third key
   `"not_a_candidate"` with just a count.
6. `cascade_report(gold_docs, pred_docs, cands, predicted) -> "pandas.DataFrame"` for ADR-10. Build the
   predicted-document concept sets per pmid (real ids only, by type). Classify every gold triple:
   - `"found"`: in `predicted`.
   - `"missed: chemical id not predicted"`, `"missed: disease id not predicted"`,
     `"missed: both ids not predicted"`: the id is absent from the predicted-entity concepts of that type.
   - `"missed: classifier"`: both ids predicted but pair not in `predicted`.
   Then classify every predicted triple not in gold:
   - `"false positive: wrong pair (both concepts gold)"`: both ids appear among the gold concepts of that
     abstract.
   - `"false positive: NER or normalisation concept"`: at least one id is not a gold concept of that abstract.
   Return a DataFrame with columns `category`, `count`, `share` (share within gold-missed or within
   false positives, state which in a column `group` with values `"gold"` and `"predicted"`).

**Acceptance:** tested in WP7 with hand-made toy documents.

### WP3. `src/re_baseline.py`: baselines

1. `predict_abstract_cooccurrence(cands) -> set[tuple]`: all triples (ADR-4a).
2. `predict_same_sentence(cands) -> set[tuple]`: triples with `same_sentence` True (ADR-4b).
3. `run_baselines(gold_docs, cands) -> dict[str, dict]`: returns
   `{"abstract co-occurrence": pair_scores(...), "same-sentence co-occurrence": pair_scores(...)}`.

**Acceptance:** on gold-entity train/dev/test the numbers match ADR-14.

### WP4. `src/re_model.py`: dataset, model, training

Imports: `random`, `numpy`, `torch`, `torch.nn`, `transformers.AutoModel`, `AutoTokenizer`,
`get_linear_schedule_with_warmup`, and from `src.re_data` / `src.re_eval`.

Constants:

```python
MODEL_NAME = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract"
MARKER_TOKENS = ["[CHEM]", "[/CHEM]", "[DIS]", "[/DIS]"]
MAX_LENGTH = 512
SEED = 42
```

Steps:

1. `set_seed(seed=SEED)`: seed `random`, `numpy`, `torch`, and `torch.cuda` if available.
2. `pick_device() -> torch.device`: cuda, else mps, else cpu. Print a loud warning for cpu (training takes
   hours on cpu; use the smoke-test option).
3. `load_tokenizer(model_name=MODEL_NAME)`: `AutoTokenizer.from_pretrained`, then
   `add_special_tokens({"additional_special_tokens": MARKER_TOKENS})`.
4. `class REDataset(torch.utils.data.Dataset)`:
   - `__init__(self, pairs, tokenizer, max_length=MAX_LENGTH)` where `pairs` is the list of
     `(Document, Candidate)` from `generate_all`.
   - For each pair: `marked = mark_text(doc.text, cand.chem_spans, cand.dis_spans)`;
     `enc = tokenizer(marked, truncation=True, max_length=max_length)`;
     `ids = enc["input_ids"]`.
   - `chem_start_id = tokenizer.convert_tokens_to_ids("[CHEM]")`, same for `[DIS]`.
   - Positions: `chem_pos = [i for i, t in enumerate(ids) if t == chem_start_id]`; same for dis. If a list is
     empty, use `[0]` (the `[CLS]` position) and increment a counter `self.n_lost_markers`.
   - Store `input_ids`, `chem_pos`, `dis_pos`, `label`.
   - `__len__`, `__getitem__` returning a dict of those four.
   - Property `lost_marker_rate` = `n_lost_markers / len(self)` (ADR-11).
5. `make_collate(pad_token_id)` returns a function that pads a batch to its longest sequence and returns a
   dict of tensors: `input_ids` (B, L), `attention_mask` (B, L), `chem_mask` (B, L) float with 1.0 at chem
   positions, `dis_mask` (B, L) likewise, `labels` (B,) long.
6. Refinement, only if `lost_marker_rate > 0.02`: before tokenising, if the token count exceeds
   `max_length`, drop whole sentences (use `sentence_spans`) that contain no marker, starting from the end of
   the abstract, until it fits; then tokenise. Re-measure and report the new rate.
7. `class MarkerClassifier(nn.Module)`:
   - `__init__(self, vocab_size, model_name=MODEL_NAME, dropout=0.1)`: `self.encoder =
     AutoModel.from_pretrained(model_name)`; `self.encoder.resize_token_embeddings(vocab_size)`;
     `h = self.encoder.config.hidden_size`; `self.drop = nn.Dropout(dropout)`;
     `self.head = nn.Linear(3 * h, 2)`.
   - `forward(self, input_ids, attention_mask, chem_mask, dis_mask)`: get
     `hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state`;
     `cls = hidden[:, 0]`;
     `chem = (hidden * chem_mask.unsqueeze(-1)).sum(1) / chem_mask.sum(1, keepdim=True).clamp(min=1)`;
     `dis` likewise; `logits = self.head(self.drop(torch.cat([cls, chem, dis], dim=-1)))`.
8. `predict_scores(model, dataset, tokenizer, device, batch_size=32) -> np.ndarray`: eval mode,
   `torch.no_grad()`, sequential `DataLoader`, return `softmax(logits)[:, 1]` as a float array in dataset
   order.
9. `train_re(train_pairs, dev_pairs, dev_docs, tokenizer, *, epochs=5, batch_size=8, lr=2e-5,
   weight_decay=0.01, warmup_ratio=0.1, out_dir="models/re_biomedbert", max_length=MAX_LENGTH) ->
   tuple[MarkerClassifier, float, list[dict]]`:
   - `set_seed()`, `device = pick_device()`, build `REDataset` for train and dev, `DataLoader` for train with
     `shuffle=True` and the collate function.
   - Class weights `torch.tensor([1.0, n_neg / n_pos])` from the training labels, moved to the device;
     `loss_fn = nn.CrossEntropyLoss(weight=weights)`.
   - `AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)`; linear warmup schedule with
     `total_steps = epochs * len(loader)`; gradient clipping at 1.0.
   - Each epoch: train, then `scores = predict_scores(...)` on dev, then
     `thr, sc = best_threshold(dev_cands, scores, dev_docs)`. Append
     `{"epoch", "train_loss", "dev_threshold", "dev_p", "dev_r", "dev_f1"}` to `history` and print it.
   - If dev F1 is the best so far: save `model.state_dict()` to `out_dir/best.pt`, save the tokenizer with
     `tokenizer.save_pretrained(out_dir)`, and write `{"threshold": thr, "dev_f1": ...}` to
     `out_dir/threshold.json`.
   - At the end reload `best.pt` into the model and return `(model, best_threshold, history)`.
10. `load_re_model(out_dir="models/re_biomedbert") -> tuple[MarkerClassifier, tokenizer, float]`: read the
    tokenizer, build `MarkerClassifier(len(tokenizer))`, load `best.pt` with `map_location`, read the
    threshold from `threshold.json`.

Smoke test before any real training (no GPU needed): run `train_re` with the first 20 train documents, the
first 10 dev documents, `epochs=1`, `max_length=128`, `out_dir` pointing to the scratchpad or a temporary
folder. It must finish and print one history row. Do not report smoke-test numbers as results.

**Acceptance:** smoke test finishes; `lost_marker_rate` is printed for full train and dev at `max_length=512`.

### WP5. Run training (needs a GPU; otherwise stop and tell the user)

1. In `notebooks/02_re.ipynb` add cells (see WP9 for layout) that call `train_re` on the full train and dev
   data. Expect about 5 to 15 minutes on a single consumer GPU.
2. Save the history DataFrame to `reports/re_training_history.csv`.

**Acceptance:** `models/re_biomedbert/best.pt`, `threshold.json` and the tokenizer files exist; dev F1 is
printed; dev F1 is well above the same-sentence baseline F1 on dev. If it is not, check ADR-14 numbers,
the label alignment in `REDataset`, and that class weights were applied, before changing hyperparameters.

### WP6. Gold-entity evaluation (README task 4)

1. Load `load_re_model()`, build test candidates with `generate_all(test_docs)`, score with
   `predict_scores`, then `predicted_triples(cands, scores, threshold)` using the saved dev threshold.
2. Table with rows: abstract co-occurrence, same-sentence co-occurrence, BiomedBERT markers; columns:
   precision, recall, F1, tp, fp, fn. Evaluate on test; also show dev for reference.
3. Table from `scope_recall` for the model and for the same-sentence baseline.
4. Save candidate scores to `data/predictions/re_scores_gold_test.csv` with columns
   `pmid, chemical_id, disease_id, label, same_sentence, score`. Save predicted relations as documents
   (entities from gold, relations from predictions) with `save_jsonl(docs, "test",
   "data/predictions/re_gold_test.jsonl")`; for that, build new `Document` objects and fill `relations`
   with `Relation(chemical_id, disease_id)` for predicted triples.

**Acceptance:** all rows present; model F1 > same-sentence F1 on test; the numbers are the ones printed,
not rounded by hand.

### WP7. Unit tests: `tests/test_re.py`

No model download. Use tiny hand-built `Document`/`Entity` objects like `tests/test_ner.py`. Required tests:

1. `test_mark_text_inserts_markers` (the example in WP1) and `test_mark_text_drops_overlap`.
2. `test_generate_candidates_product_and_labels`: a doc with 2 chemicals, 2 diseases, 1 gold relation gives
   4 candidates with exactly one label 1.
3. `test_candidates_skip_missing_ids`: an entity with `("-1",)` produces no candidate; a composite entity with
   two ids produces candidates for both.
4. `test_same_sentence_flag`: two sentences, a pair split across them has `same_sentence False`, a pair in one
   sentence has `True`.
5. `test_pair_scores_and_threshold`: toy triples, check tp/fp/fn and that `best_threshold` returns the
   expected value.
6. `test_baselines`: abstract co-occurrence recall is 1.0 when all gold pairs are candidates; same-sentence
   never predicts a cross-sentence pair.
7. `test_cascade_report_categories`: a toy case that produces each of the five missed/false-positive
   categories at least once.
8. `test_collate_masks`: with a `FakeTokenizer` style stub, `chem_mask`/`dis_mask` have ones only at marker
   positions and fall back to position 0 when markers are absent. Skip this test with
   `pytest.importorskip("torch")` if torch is missing.

**Acceptance:** `python -m pytest -q` passes (22 old tests plus the new ones); `ruff check src tests` and
`ruff format --check src tests` are clean.

### WP8. End-to-end run (README task 5; needs the two NER prediction files)

1. If `data/predictions/ner_test.jsonl` is missing, stop and tell the user (ask for the file or to run
   `notebooks/01_ner.ipynb`). Never create fake predictions.
2. `pred_test = load_jsonl("data/predictions/ner_test.jsonl")`; `gold_test = load_jsonl(
   "data/processed/bc5cdr_test.jsonl")`. Check that both have the same set of pmids; if not, report it.
3. `cands = generate_all(pred_test)` (labels are all 0 here and are not used for scoring), score with the
   same model, predicted triples with the same saved threshold (ADR-10), evaluate with
   `pair_scores(gold_test, predicted)`.
4. Table: gold-entity F1 vs end-to-end F1 (P, R, F1), and the drop in each.
5. Save `data/predictions/re_scores_e2e_test.csv` (same columns; `label` column is 0 and should be dropped
   or renamed to `unused`).

**Acceptance:** end-to-end F1 is below gold-entity F1. If it is higher, you have a bug (probably gold
entities were loaded by mistake); fix it.

### WP9. Error analysis and notebook (README tasks 6 and 7)

Notebook layout for `notebooks/02_re.ipynb`. Keep the existing first two markdown cells; replace the TODO
cell with a checked-off version at the end. Use markdown cells to state, before each code cell, the
question and procedure, and after it the interpretation, in the same style as the EDA notebook. Editing
method: the `NotebookEdit` tool, or edit the JSON with Python's `json` module. Do not install `nbformat`.

Sections:

1. Setup and imports; set seed; print `SPLITTER`.
2. Candidates (ADR-2): `class_balance` table for the three splits; compare with ADR-14.
3. Baselines (WP3) on gold entities.
4. Training (WP5); training-history table and a line plot of dev F1 per epoch (save to
   `reports/figures/re_dev_f1.png`).
5. Gold-entity evaluation (WP6).
6. End-to-end evaluation (WP8).
7. Error analysis:
   - Scope: recall for same-sentence vs cross-sentence positives (from `scope_recall`), for baseline and
     model. State how much of the model's missed recall is cross-sentence.
   - Cascade table from `cascade_report` (ADR-10). Report the share of missed relations caused by missing
     NER or normalisation vs by the classifier.
   - Examples: print 10 false positives and 10 false negatives from gold-entity test, each with the pmid,
     the two MeSH ids, the mention strings, the score, and the sentence(s) that contain the mentions
     (use `sentence_spans`). Do this once, read them, and write 3 to 5 concrete observations (for example
     negation, hypotheses, "treated with" vs "induced by", cross-sentence coreference). Only describe
     patterns visible in the printed examples.
   - Optional if time: a bar chart of F1 by baseline, model, end-to-end (`reports/figures/re_f1_comparison.png`).
8. Write-up notes (below).
9. Final checklist cell: the TODO items ticked.

#### Write-up notes (README task 7)

Add a markdown section with bullet drafts for: Related work (RE side), section 4.3 (method), section 5.2
(results and error analysis). Rules:

- Fill every number from the printed tables only. Do not round beyond two decimals. Do not invent figures.
- Do not invent citations or paper titles. Where a reference is needed write `[CITATION NEEDED]`. Only cite a
  paper after the user has confirmed it exists.
- 4.3 should state ADR-1, 2, 5, 7, 8 in plain prose. 5.2 should contain the gold-entity table, the
  end-to-end table, the scope breakdown, the cascade breakdown and the observations.

Finally update `README.md`: in the project layout add the new files; in the table row for Partner 2 keep
the notebook link; add one short sentence on how to run training and evaluation. Commit.

**Acceptance for the whole task (definition of done):**
- All WPs done in order; tests and ruff green; notebook runs top to bottom without error after a kernel
  restart (`Run All`).
- Notebook contains: candidate stats, two baselines, trained model, gold-entity table, end-to-end table,
  scope table, cascade table, 20 examples with observations, write-up bullets.
- Nothing from `data/`, `models/` or `*.pt` is staged (`git status` shows only code, docs, notebook,
  figures and `reports/re_training_history.csv`).

---

## Part D. Pitfalls checklist (read before coding)

- Offsets are into `doc.text` (`title + " " + abstract`), never into `doc.abstract`.
- `Entity.end` is exclusive. `mark_text` slicing relies on that.
- After `load_jsonl`, "no id" is `("-1",)`. Compare with `NO_MESH_ID`.
- A composite mention carries several ids; each id gets the same span.
- Do not generate chemical x chemical or disease x disease pairs.
- Candidates from predicted entities have `label` 0 by construction. Never score against them; score against
  gold relations from the processed file.
- Run Python as `python -m pytest` and `python -m ...` from the project root, or `src` imports fail.
- The new marker tokens change the vocabulary size. Always resize embeddings, and always rebuild the model
  with `len(tokenizer)` (after adding the markers) before loading `best.pt`.
- Choose the threshold on dev only. Reusing it on test is intended.
- If something unexpected shows up (a failing check, a count far from ADR-14, a missing file), stop and report
  it with the exact command and output. Do not work around it silently.
- Data handling: the corpus is public PubMed text, but do not paste long abstracts into the write-up. Quote
  short snippets only.
