# 0.34.0 Bug Fix Plan

This document tracks the issues found after 0.33.0. The runtime crate is outside
the scope of this work. The fixes below are implemented in the working tree;
they have not been released.

1. **File session concurrency:** session manager operations use a stable
   session-wide advisory lock for independent file-store instances and processes.
   Regression tests cover a blocked chat, deletion, and a separate process.
2. **Session checkpoint cleanup:** delete checkpoints for every branch when a
   session is deleted. A regression test checks that a fork's checkpoint is removed.
   Custom `SessionCheckpoint` stores must implement `remove_session`; the default
   returns an error instead of silently retaining snapshots.
3. **Failed hybrid reindex:** validate replacement embeddings before replacing
   document and index state; a regression test verifies the old document survives
   embedding failure. Later storage operations are still not a transaction across
   the document, BM25 and vector stores and can require caller recovery.
4. **Stale BM25 chunks:** remove the old parent's BM25 slots during ordinary
   reindexing; verify an old-only term no longer matches.
5. **Fusion configuration:** ordinary and detailed hybrid retrieval must use the
   same configured fusion strategy; compare results for weighted fusion.
6. **Hybrid result details:** retain the best per-parent rank and score when
   multiple chunks match; verify the rank reported for a two-chunk parent.
7. **RRF identity collisions:** distinguish explicit IDs from content-derived
   fallback identities; verify that an ID equal to a content hash stays distinct.
8. **Recursive retrieval:** make expanded documents available within the result
   limit rather than always exhausting the limit on roots; verify `k = 1` and
   preserve bounded traversal and deduplication.
9. **Malformed embeddings:** reject incorrect dimensions, non-finite values and
   invalid batch sizes before modifying the existing hybrid index.
10. **Checkpoint scratch cleanup:** remove stale temporary snapshots belonging to
    the deleted session, while coordinating cleanup and writers with a shared
    per-session file lock. Lock files are intentionally retained.
11. **Two-tier memory counts:** count unique logical keys rather than adding the
    short and long tier lengths; clear returns the same logical count.
12. **Matched chunks:** propagate actual BM25 and vector chunk IDs into hybrid
    result details, including BM25 results merged into a parent document.

Verification: `cargo test -p lc-rag --offline` passed 410 unit tests and eight
regression tests (seven documentation examples ignored); `cargo test -p
lc-memory --features vectorstore-memory --offline` passed 153 unit tests, one
regression test and one documentation test (nine documentation examples
ignored); `cargo test -p lc-sessions --offline` passed 115 unit tests, six
regression tests and two documentation tests (one documentation example
ignored). Tests include an independent-process file-lock check and a checkpoint
cleanup/writer coordination check. Clippy for all three crates, `cargo fmt --all
-- --check` and `git diff --check` passed.

External databases and model providers require their own integration
verification. Direct calls to `EventStore` mutation methods are outside the
session manager's session-wide operation guard; callers coordinating multiple
processes must use the same guard.

## Additional confirmed defects

13. Propagate stale vector deletion failures during hybrid reindexing.
14. Serialize cached retrieval with corpus updates to prevent stale cache refill.
15. Reuse a pending memory-committed response after an event append failure.
16. Report automatic compaction failures without failing an already committed turn.
17. Validate the dimensions and values of token vectors used in late pooling.

Hybrid indexing across independent stores remains non-transactional; an error can
leave a partially updated index and callers may need to retry or rebuild it.

The pending response used to reconcile memory after a failed event append is
held by the manager in process; it does not survive process restart and is not
shared by independently constructed managers. Automatic compaction is
best-effort after a turn commits: failures are logged and retried on later
compaction attempts, so the event log may temporarily grow.

## Follow-up consistency fixes

18. Preserve pending session turns when releasing cached session state, and
    prevent a pending turn from being replayed on a different branch.
19. Prevent manual cache invalidation from being undone by an in-flight query.
20. Serialize hybrid index writes and clear operations within an index instance.
21. Coordinate same-directory file memory instances and reload the decay ledger
    while holding a shared process-local lock before mutations.
22. Surface file deletion failures during decay consolidation and retain the
    affected ledger entries.

The file memory and hybrid index locks do not coordinate separate processes.

Read-only decay metadata on an already-open instance is a snapshot; reopen it or
perform a mutating operation to refresh it from the shared ledger.

## Approval recovery and cache fixes

23. Isolate file-backed pending approvals and claims with ownership tokens so
    completing one run cannot clear another run.
24. Publish pending checkpoints without shared temporary files or silent overwrite.
25. Keep a claimed checkpoint when resumed tool execution fails (file claims
    become retryable after the lease expires; in-memory claims are released).
26. Scope completion journal keys to the run and tool call.
27. Preserve the executed-tool budget when recovering a completed observation.
28. Encode cache input keys and values as structured data.

The explicit legacy `clear_pending` operation still clears all approvals in its
directory and should only be used for administrative cleanup. Custom resume
stores should override the ownership methods to isolate concurrent approvals;
their default implementations retain legacy behavior. The completion journal
requires a nonempty trace ID and tool ID; legacy checkpoints
without both remain at-least-once. Completion journal keys now include the trace,
so entries written by earlier versions are not automatically reused.
