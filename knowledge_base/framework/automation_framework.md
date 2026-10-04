# Automation framework conventions

## Layout
UI page objects live in framework/pages and inherit BasePage. Tests live in tests/ui.
API tests are data driven: each API has a folder test_data/api/<name> with api.json,
cases.json and schema_<status>.json. New API cases are added to cases.json with no Python change.

## Running tests
Run smoke tests with: pytest -m smoke. Run regression with: pytest -m regression.
Select the environment with --env dev|qa|staging and the browser with --browser chromium.
API tests run with: pytest tests/api. Add --common-cases true for generated negative cases.
Screenshots are controlled by --shots off|failure|success|all.

## Conventions
Every test has a marker, smoke or regression. Tests use the soft fixture for independent
checks and plain expect for preconditions. Tests never contain selectors or URLs.
Secrets come from environment variables, never from test data.