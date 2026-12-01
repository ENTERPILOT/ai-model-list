# Working on this repository

`models.json` and `models.min.json` are generated. Never edit them by hand:
change the inputs under `registry/curated/` or the code under `pipeline/`, then
rebuild.

Curating the data is the main job here. The routine, the file formats and the
rules for verifying a provider are in [docs/curation.md](docs/curation.md).

```bash
python scripts/build_registry.py --report-md tmp/build/report.md   # add --no-fetch to reuse snapshots
python scripts/validate.py
python scripts/audit_registry.py
python -m pytest -q
```

- A price, limit or date goes into a curated file only when it was read on the
  provider's own page. Record the page in `source_url` or `pricing_urls` and
  the day in `verified_at`.
- Prefer a general fix in the pipeline over many overrides when a whole class
  of entries is wrong.
- Add or update tests for pipeline changes.
- Use Conventional Commits for commit subjects and PR titles.
