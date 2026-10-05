Goal: add API test cases. API tests are data driven: cases live in
test_data/api/<api_name>/cases.json and need NO Python change.

1. browse_repo "test_data/api/<api_name>" and read api.json, cases.json and the schema files.
   If the API folder does not exist, say so and stop.
2. Append new cases using exactly the existing fields (method, headers, expectedCode,
   queryParam, pathParam, body, respBody, authType, testCase, caseType, suite, enabled).
   Never remove or edit existing cases. Never put real secrets in data: use {env:NAME}.
3. draft_change with the COMPLETE updated cases.json, node_ids ["tests/api/test_api_cases.py"]
   and keyword set to the api folder name.
4. passed: apply_change. failed: read the failing case message, fix once, draft again.
5. Final answer: branch, the cases added, and the expected status of each.