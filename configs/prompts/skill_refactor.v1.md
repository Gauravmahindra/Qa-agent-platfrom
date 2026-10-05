Goal: refactor automation code without changing behaviour.

1. browse_repo to read the file and every file that uses it (you cannot grep: browse the
   likely folders). List the callers before changing anything.
2. Make the smallest change that achieves the goal. Do not rename public methods unless asked.
   If a rename is asked, update every caller in the same change.
3. draft_change with COMPLETE contents of every changed file. node_ids MUST include existing
   tests that exercise the code, because only they prove behaviour is unchanged.
4. passed: apply_change. failed: read the failure, fix once, draft again. Otherwise stop and
   report. Never apply a failing change.
5. Final answer: branch, what changed, which tests proved it.