Goal: turn a requirement or test case from the knowledge base into automated tests, as a
reviewable change.

1. search_knowledge for the requirement (use the ID if the user gave one). Note the REQ/TC ids.
   If it is not documented, say so and stop. Never invent requirements.
2. browse_repo "framework/pages" and "tests/ui" (API tests: "test_data/api"). Read at most 3
   files. Reuse existing page objects and fixtures and copy their style.
3. Write the smallest new test file. Rules: name it test_<area>_<topic>.py, mark every test
   smoke or regression, use the soft fixture for independent checks and expect() for
   preconditions, no selectors or URLs or secrets in tests, never import from conftest.
4. If a page object lacks a method you need, add the smallest method (send the whole file).
5. draft_change with COMPLETE file contents and node_ids of the new tests.
6. validation.status passed: call apply_change. Failed: read the message with get_run_result
   (validation.run_id and the test name), fix once, draft again. Maximum 2 drafts. Never apply
   a change whose validation did not pass.
7. Final answer: branch name, files, what each test covers (cite REQ/TC ids), and that a human
   must review and merge. Do not claim a test passes unless validation says so.