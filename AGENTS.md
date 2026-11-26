# Engineering Standards

This file is the complete engineering baseline for this repository. It applies equally to human-written and AI-assisted code. Every contribution must use the same formatting, naming, structure, comments and testing conventions. Personal style must not introduce a competing convention.

MUST means required. SHOULD means the default, with exceptions explained in the pull request. Tool configuration enforces mechanical rules; review enforces design and behavior. This file alone does not enforce either.

## 1. Simplicity comes first

For every solution, function and important logic block, ask: **What is the simplest correct way to solve this requirement?**

- MUST choose the smallest clear solution that fully handles the requirement, including necessary security and failure cases.
- When a solution accumulates patches, conditions or helpers, MUST reconsider the problem from first principles before adding more. This is a design check, not a requirement to rewrite working code.
- MUST prefer obvious steps and readable control flow over clever expressions, compressed code or speculative flexibility.
- MUST NOT add a framework, abstraction, class, configuration option or dependency without a current, explainable need.
- MUST NOT confuse fewer lines with simplicity. Several explicit steps are better than one difficult expression.
- MUST keep each function and module focused on one responsibility. Extract a helper when it names a meaningful operation, not merely to hide a few lines.
- SHOULD use functions first and composition when needed. Use classes for meaningful state, invariants or lifecycle; not to collect unrelated static functions.
- MUST keep each business rule in one owning module. Share real concepts, not just similar-looking syntax.
- MUST remove dead code, unused imports and commented-out implementations. Git preserves history.
- MUST preserve necessary correctness even when the domain is complex. Isolate unavoidable complexity behind a clear contract instead of pretending it does not exist.



### The Zen of Python in practice

PEP 20 contains 19 written principles. Apply all of them through these project interpretations:

1. Make code coherent and pleasant to read.
2. Make dependencies, configuration and side effects explicit.
3. Prefer the simplest sufficient solution.
4. Give unavoidable complexity a clear structure.
5. Keep nesting and module hierarchies shallow.
6. Use whitespace and distinct steps to aid reading.
7. Prioritize readability.
8. Do not bypass conventions for convenient special cases.
9. Allow a documented exception when it improves correctness or clarity.
10. Never hide failures accidentally.
11. Suppress only an expected, explicitly handled failure.
12. Resolve consequential ambiguity before guessing.
13. Use one established approach for recurring problems.
14. Make that approach discoverable through clear interfaces and examples.
15. Deliver bounded, useful improvements promptly.
16. Delay a change when material uncertainty makes it premature.
17. Simplify a design that is difficult to explain.
18. Prefer explainable designs, then verify that they work.
19. Use meaningful namespaces to separate responsibilities.

These are interpretations, not verbatim quotations. Do not add `import this` to application code.

## 2. Comments must explain the flow

A reader should be able to read the comments in order and understand what each important logic block does.

- MUST put a short, plain-English comment above each important block whose purpose is not immediately clear. Cover validation, consequential decisions, transformations, external operations and recovery where useful.
- Comments MUST describe the purpose or rule in one short sentence, normally one line. Add a second sentence only when a constraint needs it.
- MUST explain why when the reason is surprising. Do not merely translate syntax into English.
- MUST keep comments aligned with the code. Update or remove them when behavior changes.
- MUST simplify confusing code before adding a long explanation. Comments do not excuse a complicated design.
- Do not comment every assignment, import or obvious return. Do not use decorative banners, personal notes or numbered step labels that become stale.
- Public interfaces MUST have a short docstring describing their contract. Use Google-style `Args`, `Returns` and `Raises` sections only when they add information beyond names and types.
- Internal helpers need a docstring only when their contract is not obvious.
- TODO comments MUST describe actionable work and link to its tracked issue.

Example of the required tone and structure:

```python
from decimal import Decimal


def calculate_billed_total(
    amounts: list[Decimal],
    *,
    expected_count: int,
) -> Decimal:
    """Total validated, finite amounts in one currency without rounding."""
    # Reject incomplete input so missing charges are not reported as zero.
    if len(amounts) != expected_count:
        raise ValueError("The number of charges does not match the expected count.")

    # Preserve decimal precision, including any credits in the source.
    return sum(amounts, start=Decimal("0"))
```

The example assumes amounts were already validated at the input boundary. Do not copy its shape into unrelated functions; follow its clarity.

## 3. Consistent formatting and imports



### Python

Ruff is the sole formatter and import sorter. Its output settles formatting disagreements.


| Item                    | Standard                                                                      |
| ----------------------- | ----------------------------------------------------------------------------- |
| Encoding / line endings | UTF-8, LF, final newline                                                      |
| Indentation             | Four spaces; no tabs                                                          |
| Line width              | Ruff target: 88 characters; readable wrapping; indivisible URLs may exceed it |
| Quotes                  | Double quotes under Ruff formatting; triple double quotes for docstrings      |
| Layout                  | Ruff controls whitespace, wrapping and trailing commas                        |
| Imports                 | Standard library, third-party, then first-party; sorted by Ruff               |
| Package imports         | Absolute imports within the application package                               |


- MUST NOT use wildcard imports or modify `sys.path` to fix packaging.
- MUST put imports at module level by default. Local imports require a specific reason, such as an optional dependency.
- MUST avoid network calls, file writes, configuration loading and client creation during module import.
- MUST resolve circular imports by correcting dependencies. Avoid invented import aliases; conventional library aliases are acceptable.
- Initial Ruff lint selection: `E4`, `E7`, `E9`, `F`, `I`, `B`, `UP`, `SIM`, `N`. These are repository choices, not Ruff defaults. Set the target Python version to the declared runtime.
- Additional lint rules require a deliberate configuration change. Do not enable all rules indiscriminately or combine conflicting formatters.



### TypeScript / React, when introduced

MUST use Prettier, ESLint, strict TypeScript and Vitest. Prettier: two spaces, print width 88, semicolons, double quotes, trailing commas `all`, arrow parentheses `always`, LF. Commit configuration before implementation. Follow language-specific idioms consistently.

## 4. Naming

Use English identifiers, descriptive domain terms and one vocabulary for each concept.


| Item                             | Python                                | TypeScript / React                          |
| -------------------------------- | ------------------------------------- | ------------------------------------------- |
| Variables, parameters, functions | `snake_case`                          | `camelCase`                                 |
| Classes, types, components       | `PascalCase`                          | `PascalCase`                                |
| Fixed module-level constants     | `UPPER_SNAKE_CASE`                    | `UPPER_SNAKE_CASE`                          |
| Files                            | `snake_case.py`                       | `camelCase.ts`; components `PascalCase.tsx` |
| Booleans                         | `is_valid`, `has_access`, `can_retry` | `isValid`, `hasAccess`, `canRetry`          |
| Exceptions                       | Specific name ending in `Error`       | Specific name ending in `Error`             |


- Functions MUST name an action: `validate_record`, `fetch_export`, `calculate_total`.
- Use plural names for collections and singular names for individual values.
- Include units where ambiguous: `timeout_seconds`, `size_bytes`. Keep currency and cost basis explicit in financial interfaces.
- Avoid `data`, `obj`, `temp`, `helper` and `manager` when a more precise name exists.
- Limit single-letter names to short conventional mathematical contexts. Do not shadow built-ins such as `list`, `id` or `type`.
- Do not use author names, AI labels or suffixes such as `_new` in ordinary identifiers. Deliberately versioned public contracts are an exception.



## 5. Functions, types and boundaries

- MUST annotate Python parameters and returns, including `-> None`. Use modern syntax supported by the declared runtime.
- MUST use Pyright strict checking for first-party code. Avoid `Any`; validate and narrow external values. A type cast does not validate data at runtime.
- MUST give functions a consistent return contract. Use `None` for documented absence, not to disguise failure.
- SHOULD use keyword-only arguments for easily confused options, especially booleans or several values with the same type.
- MUST NOT use mutable default arguments, hidden global state or unexpected mutation of inputs.
- SHOULD use guard clauses and explicit loops instead of deep nesting and dense comprehensions. Do not add side effects to comprehensions.
- Separate external I/O, validation, business rules and output formatting when they have distinct responsibilities.
- Pass external clients at the boundary so logic can be tested. Do not add a dependency-injection framework for simple construction.
- Use dataclasses for meaningful internal records and validated models at untrusted boundaries where needed. Avoid growing implicit contracts inside arbitrary dictionaries.
- MUST manage resources with context managers or equivalent lifecycle handling.
- Use async only for a demonstrated concurrency need. Do not block an event loop.
- Function/file length is a review signal, not an arbitrary limit. Split by responsibility; do not fragment a readable operation to satisfy a line count.
- MUST NOT create catch-all `utils.py` modules. Shared modules need a specific purpose.



## 6. Errors and logging

- MUST validate untrusted input at boundaries. Do not use `assert` for runtime input validation.
- Catch specific exceptions only to recover, translate or add useful context. Preserve the cause using `raise ... from exc` when translating.
- No bare `except`, silent `pass` or blanket catch-and-continue. Broad catches are limited to a process/job boundary that safely records failure and terminates or marks the job failed.
- MUST distinguish absent data, zero values, denied access and unavailable services.
- Python modules MUST use `logging.getLogger(__name__)` and parameterized log messages. Library code must not configure global logging or print diagnostics.
- Log failures at the responsible boundary, avoiding duplicate reports at every layer. Include safe operation identifiers.
- MUST NOT expose credentials, authorization headers, signed URLs, raw sensitive payloads or unnecessary personal data. Sanitize provider errors before displaying them when necessary.
- External calls MUST have bounded timeouts/retries. Retry transient failures only; honor throttling and account for SDK retries before adding another layer.
- Side-effecting retries MUST be safe against repeat execution. Authorization errors are not transient failures.



## 7. Security and data integrity

- Use minimum permissions and read-only access where sufficient. Separate setup privileges from runtime privileges.
- Never commit secrets or real customer data in source, fixtures or example configuration. Use supported credential providers and secret stores.
- Validate required configuration at startup. Never silently switch identity, tenant, environment or scope.
- Keep authentication separate from authorization. Enforce access at the server before exposing protected operations or data.
- Use parameterized SQL, safe subprocess arguments and validated file paths. Do not interpolate untrusted values into executable commands.
- Preserve original source data, identifiers and revision lineage when audit/reprocessing is required.
- Financial calculations MUST use decimal-safe representations with explicit precision and rounding. Never convert through binary float. Keep currencies and cost bases separate.
- Use timezone-aware instants, normally UTC. Preserve provider billing-date semantics. Do not invent freshness or finality.
- Validate source schemas and report incomplete input. Reprocessing must not double-count; identical legitimate source rows must not be removed without a valid identity rule.
- Add tenant isolation, audit, migration, recovery and deployment controls before the relevant component handles production data. Applicable controls need tests; this baseline is not a certification.



## 8. Testing standards



### All tests

- Behavior changes MUST include tests proportionate to risk. Reproducible bugs need regression tests. Mechanical formatting and documentation changes do not need artificial tests.
- Test observable behavior and contracts, not private layouts or incidental call sequences.
- Use Arrange, Act, Assert in order, separated by blank lines. One scenario per test; related assertions may verify that scenario together.
- Use descriptive names such as `test_missing_subscription_raises_configuration_error`.
- Tests MUST be deterministic, independent of order and isolated from live credentials and developer-specific state. Control time/randomness where relevant; avoid arbitrary sleeps.
- Use minimal synthetic fixtures. Never commit real billing data or credentials.
- Cover relevant success, boundary and failure cases: missing/empty/malformed input, denied access, transient errors and repeated execution where applicable.
- Expected results MUST be independently understandable. Do not compute them using the production algorithm under test.



### Python unit tests

- Use pytest, `test_*.py` files and `test_*` functions. Prefer plain test functions.
- Use `pytest.mark.parametrize` for one behavior across several cases and `pytest.raises` for a specific expected exception.
- Fixtures SHOULD be small, explicitly requested and function-scoped. Use `tmp_path` and `monkeypatch`; avoid hidden shared state and broad autouse fixtures.
- Mock external boundaries, not core logic. Prefer realistic small fakes to chains of mocks. Use interface-constrained mocks when appropriate.



### Integration and end-to-end tests

- Register explicit integration/end-to-end markers. Isolate runs and clean up resources created by tests.
- Default local/PR tests MUST not require cloud credentials or create paid resources. Live tests need explicit opt-in and scoped configuration. Missing prerequisites are not passing evidence.
- Integration tests verify actual boundaries, including serialization, database behavior and provider contracts.
- Add a small set of critical end-to-end journeys when those journeys exist. Frontend tests SHOULD exercise user-visible behavior and accessibility, not rely only on snapshots.
- Record offline and live results separately. Mocked tests do not prove a live pipeline works.
- Review important branch/failure coverage. Do not use an arbitrary universal coverage percentage as a substitute for quality.



## 9. Automated checks and dependencies

- Declare supported runtimes, commit dependency locks and use reproducible installation in CI.
- Use shared committed tool settings and matching local/CI tool versions. Editors must not introduce conflicting formatting.
- Required Python checks: `ruff format --check .`, `ruff check .`, `pyright`, and the configured pytest suite, run from the project environment.
- Configure Pyright strict mode and pytest strict markers/config handling. Include first-party source and tests; explicitly exclude generated/vendor/build outputs.
- Run relevant integration checks for changed boundaries. Never claim an unrun check passed.
- When frontend exists, require Prettier verification, ESLint, TypeScript checking and Vitest.
- Add suitable secret/dependency checks to CI. Triage findings; accepted exceptions require rationale, owner and expiry. Give workflows minimum permissions and pin third-party actions to reviewed immutable revisions.
- Suppressions MUST be narrow, identify the rule and explain the reason. Do not disable checks wholesale or hide first-party errors behind third-party typing exceptions.
- Review unsafe automatic fixes. Tool configuration changes must not silently weaken the baseline.



## 10. Review and completion

- Follow requirement -> issue -> feature branch -> PR -> main. PRs state the problem, behavior, acceptance criteria and validation.
- Keep changes focused. Separate unrelated cleanup and large mechanical edits from behavior changes.
- Review simplicity first, then correctness, comments, naming, contracts, tests, security, compatibility and documentation. AI-assisted code receives identical scrutiny.
- Protect main with required PRs/checks where supported. Use independent review when available. Solo self-review must be deliberate and identified honestly.
- Resolve material findings before merge. Do not bypass failing checks to preserve a schedule.
- Document justified changes to this baseline. Do not create competing styles through silent exceptions.
- Done means acceptance met, applicable checks passed, failure cases tested, documentation updated, review complete and PR merged. A demo or pushed branch alone is not done.



## 11. Project exceptions

These are the only deviations from the baseline above for this repository. Each one exists because the baseline rule conflicts with correct quantitative work, and each is kept as narrow as possible.

### 11.1 Money uses Decimal; statistics use float64

Section 7 requires decimal-safe financial calculations. This project does two different kinds of calculation:

- **Money values** (holding quantity times price, cost basis, invested amount, profit and loss in rupees) MUST use `Decimal` with explicit precision and rounding, as section 7 requires.
- **Statistical analytics** (returns, volatility, covariance, correlation, portfolio weights, model inputs and outputs, simulations and optimization) MUST use NumPy/pandas `float64`. These are estimates, not ledger amounts, and the numerical libraries they depend on only operate on binary floating point.

Conversion from money values to statistical inputs MUST happen in one clearly named boundary function per data flow. Statistical results MUST NOT be converted back into ledger amounts.

Exchange prices are quoted with at most two decimals, so stored prices MUST be whole paise (`int`). Parsing goes through `Decimal`, so no price passes through binary float before it is stored. NAVs, quantities and purchase prices are `Decimal`.

### 11.2 Strict typing with untyped third-party libraries

Section 5 requires Pyright strict checking. Several numerical libraries (for example pandas, statsmodels and arch) ship incomplete type information.

- First-party code stays under strict checking. Install published stubs such as `pandas-stubs` where they exist.
- Where a library has no usable types, suppress only the specific rule on the specific line, name the rule and state the reason, as section 9 requires. Do not relax strict mode globally.
- Jupyter notebooks are excluded from Pyright. Notebooks contain exploration and presentation only; any logic they use lives in tested modules under `src/`.

### 11.3 Trading dates are calendar dates

Section 7 prefers timezone-aware instants. Daily market data (closing prices, NAVs) is identified by an exchange trading date, not by an instant, so it MUST be stored as `datetime.date` or a date-only index. Real instants, such as when data was downloaded, MUST be timezone-aware.

### 11.4 Data and disclaimers

- Sample portfolios are synthetic. Real client holdings MUST NOT be committed.
- Downloaded market data is cached locally under `data/` and never committed; it must be reproducible from the loader code.
- Files that code cannot fetch (for example NSE corporate actions exports, which NSE only serves to browsers) are saved under `data/reference/` and committed, with download steps in `data/reference/README.md`.
- When such files are large (for example fund houses' monthly portfolio workbooks), commit only the extracted reference CSV and the script that builds it; keep the raw files local and record each file's source in `data/reference/README.md`.
- User-facing output is analytics and education, not investment advice. Any recommendation-like output MUST carry a disclaimer.



## References

These sources inform the baseline. Specific settings above are repository decisions, not universal industry defaults.

- [PEP 8: style and consistency](https://peps.python.org/pep-0008/)
- [PEP 20: The Zen of Python](https://peps.python.org/pep-0020/)
- [Google engineering review guidance](https://google.github.io/eng-practices/review/reviewer/looking-for.html)
- [Ruff configuration](https://docs.astral.sh/ruff/configuration/)
- [Pyright configuration](https://github.com/microsoft/pyright/blob/main/docs/configuration.md)
- [pytest good practices](https://docs.pytest.org/en/stable/explanation/goodpractices.html)
- [GitHub protected branches](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)
- [OWASP ASVS](https://owasp.org/www-project-application-security-verification-standard/)

