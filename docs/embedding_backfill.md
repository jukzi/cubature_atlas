# Existing-rule embedding metadata backfill

`tools/embedding_known.jsonl.gz` is a portable, deterministic gzip/JSONL
snapshot of measured fixed-upper-node subset searches. It contains only the
canonical repository path, exact upper core hash, SHA-256 of the existing
successful proof file, domain, and lower-degree metadata. It does not contain
machine-specific paths or transient diagnostics. The initial snapshot excludes
Newton–Cotes records, which are handled by a separate exact-decimal backfill
rather than Float64 serialization. When repacking the ordinary snapshot, use
`--exclude-nc` if the new reports include those records. The `no_reduction` status
means only that the budgeted fixed-node search found no smaller companion;
`unavailable` reports no defensible count. Only a `found` companion with a
valid shared-node certificate can be offered as a verified embedded pair.

The `Apply measured embedded-rule metadata` workflow runs one job and opens
one metadata-only PR per domain in sequence. It skips domains already having an
open backfill PR. The workflow never publishes changes to main, runs joint
proof searches, or changes any existing strict upper proof. It checks every
unchanged non-embedding byte before opening a PR; ordinary PR CI verifies
claimed embedded certificates independently. A changed upper core or proof
sidecar makes a record stale, so it is skipped rather than applied to a
possibly different rule. The pack step only consolidates measured evidence and
checks claimed certificate input binding; the apply step independently checks
lower moments and support before changing anything.

## Reproduce or continue the backfill

```bash
# Measure a bounded batch of existing rules (does not write rules).
python tools/add_embedding.py --domain triangle --dry-run --seconds 120 --report triangle-scan.jsonl

# Retry resource-limited scans. Use --force with explicitly selected files
# when trying a different search on a previously completed scan.
python tools/add_embedding.py --domain triangle --dry-run --retry-unavailable --seconds 120 --report triangle-retry.jsonl

# Seek certificates in bounded batches separate from the metadata workflow.
python tools/add_embedding.py --apply-report triangle-scan.jsonl --dry-run --certify --seconds 120 --report triangle-proof.jsonl

# Consolidate the existing known results and new reports, rechecking exact
# upper and proof inputs. The strongest currently bound result is retained.
python tools/embedding_backfill.py pack tools/embedding_known.jsonl.gz triangle-scan.jsonl triangle-retry.jsonl triangle-proof.jsonl

# Preview/apply one domain, then inspect the metadata-only diff.
python tools/embedding_backfill.py apply --domain triangle --dry-run
python tools/embedding_backfill.py apply --domain triangle
python tools/embedding_backfill.py verify-diff
```

A changed rule should be remeasured rather than forcing old metadata onto it.
Do not interpret the count in `no_reduction` as a global optimality proof.
For expensive or unresolved numerical companions, retry with more available
memory and time, or use the joint numerical search in `code/embedded_search.py`
to find a smaller pair with shared positions. The workflow intentionally does
not repeatedly attempt thousands of costly proofs.
