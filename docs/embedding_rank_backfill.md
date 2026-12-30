# Extended embedded-rule rank backfill

`tools/embedding_known_rank.jsonl.gz` is a delta to the initial known-data
snapshot: 1,093 exact matching rule records, with 1,033 numerical no-reduction
observations and 60 smaller numerical companions, including 14 bound strict
certificates. The first retry measured 950 previously unavailable rules; 16
retired paths were excluded. The subsequent bounded retry measured 146 rules
(117 numerical no-reduction observations and 29 companions) and omitted
already-covered/equal or dominated observations from the delta.

Examples of strict positive companions include the degree-15 cube equal-weight
rule (728 upper nodes, 560 degree-13 companion nodes), the nine published
Prestin–Roşca sphere rules with upper degrees 4–20, a cone rule (degree 13,
560 upper nodes, 364 degree-11 companion nodes), and a tesseract rule (degree 11,
2536 upper nodes, 1320 degree-9 companion nodes). All claimed certificates must
be independently verified by normal PR CI. A numerical no-reduction result does
not certify impossibility of a smaller rule after moving nodes or permit a
globally minimal claim.

The follow-up workflow is deliberately **manual-only**, uses the same CI
concurrency group as the initial embedding backfill, and refuses to apply
anything if any initial domain PR remains open. Run
[Apply extended embedding rank backfill](https://github.com/jukzi/cubature_atlas/actions/workflows/embedding-rank-backfill.yml)
only after the initial metadata batch has resolved. This does not trigger on
merge and does not compete with the original workflow. Each new PR changes
only metadata on matching existing rule files for a single domain; neither
coordinates, upper weights, source provenance, nor existing strict proof files
are changed. Original known data is left intact.

If main has changed since the observations were computed, the application tool
skips the stale core/proof binding. Recompute that rule rather than overriding
the mismatch. Additional rank retry reports can be packed separately with
`tools/embedding_backfill.py pack` after verifying their source revision.

A third bounded retry reduced 22 previously unavailable fixed-node supports using positive QR-tableau pivots. Exact tensor Legendre interval equations certify the degree-10 tesseract rule with 3136 upper and 495 degree-8 companion nodes (lower stored residual 1.126e-16). The other 21 remain numerical candidates; the unchanged strict joint proof still governs publication.
