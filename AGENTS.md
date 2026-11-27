# Engineering Standards

How code in this repository is written, checked and reviewed. The same rules
apply whether a person or an AI assistant writes the code: one style for
formatting, naming, comments, structure and tests.

**MUST** is a requirement. **SHOULD** is the default; a pull request that
departs from it says why. Ruff, Pyright and pytest enforce the mechanical
rules; review enforces design and behavior.

## 1. Keep it simple

Before writing a function or module, ask what the simplest correct solution is.

- MUST pick the smallest clear design that fully meets the requirement,
  including its failure cases.
- When fixes pile up as extra conditions and helpers, MUST step back and
  rethink the design before adding more.
- MUST prefer plain, step-by-step code over clever one-liners. Fewer lines is
  not the goal; being easy to follow is.
- MUST NOT add a framework, class, configuration option or dependency without
  a present need that can be explained.
- MUST give each function and module one job. Extract a helper only when it
  names a real operation.
- SHOULD write functions first. Use a class when it holds state or an
  invariant worth protecting, not to group unrelated functions.
- MUST keep each rule in one place: the module that owns it.
- MUST delete dead code, unused imports and commented-out code. Git keeps the
  history.
- When a problem is genuinely complex (statistics, finance), MUST keep the
  complexity behind a clear interface rather than hide or skip it.

Python's own guidance, PEP 20, sums up the spirit: readability counts,
explicit beats implicit, errors should not pass silently, and a design that
is hard to explain is probably a bad one.

## 2. Comments explain the flow

Reading only the comments of a function should tell a reader what its main
steps do.

- MUST put a short comment above each important block whose purpose is not
  obvious: validation, a decision, a transformation, a call to an outside
  service, recovery from a failure.
- Comments MUST be one short sentence, two at most, about the purpose or the
  rule, not a restatement of the code.
- MUST explain *why* when the reason would surprise a reader.
- MUST update or delete a comment when the code it describes changes.
- If code needs a long comment, MUST first try to make the code simpler.
- No comments on obvious lines, decorative banners, personal notes or
  numbered steps.
- Public functions and classes MUST have a short docstring stating their
  contract. Use Google-style `Args`, `Returns` and `Raises` sections only when
  they add something the names and types do not.
- A TODO MUST describe the work and link to an issue.

Example of the expected style:

```python
def portfolio_value(
    quantities: dict[str, Decimal], prices: dict[str, Decimal]
) -> Decimal:
    """Market value of the holdings at the given prices, in rupees."""
    # A holding without a price would silently count as zero, so refuse it.
    missing = sorted(set(quantities) - set(prices))
    if missing:
        raise ValueError(f"No price for: {missing}")

    return sum(
        (quantity * prices[symbol] for symbol, quantity in quantities.items()),
        start=Decimal("0"),
    )
```

## 3. Formatting and imports

Ruff formats the code and sorts the imports; its output ends any argument.

| Item | Standard |
| --- | --- |
| Files | UTF-8, LF line endings, final newline |
| Indentation | Four spaces |
| Line length | 88 characters; long URLs may exceed it |
| Strings | Double quotes; triple double quotes for docstrings |
| Imports | Standard library, then third-party, then `portfolio_intel`; absolute imports |

- MUST NOT use wildcard imports or edit `sys.path`.
- Imports go at the top of the module. An import inside a function needs a
  reason, such as an optional dependency.
- Importing a module MUST NOT download data, write files, read configuration
  or create clients.
- MUST fix a circular import by fixing the dependency, not by working around it.
- Lint rules: `E4`, `E7`, `E9`, `F`, `I`, `B`, `UP`, `SIM`, `N`, with the
  target set to the project's Python version. Adding rules is a deliberate
  change to `pyproject.toml`.

## 4. Naming

English names, chosen from the domain, with one word per concept.

| Item | Style | Example |
| --- | --- | --- |
| Variables, functions, parameters | `snake_case` | `market_value_inr` |
| Classes | `PascalCase` | `BenchmarkComparison` |
| Constants | `UPPER_SNAKE_CASE` | `TRADING_DAYS_PER_YEAR` |
| Modules | `snake_case.py` | `look_through.py` |
| Booleans | `is_`, `has_`, `can_` | `is_disclosed` |
| Exceptions | ending in `Error` | `MissingHistoryError` |

- Functions are named for what they do: `parse_bhavcopy`, `compare_with_benchmark`.
- Collections take plural names; single items take singular names.
- MUST include units or currency where they could be unclear: `timeout_seconds`,
  `price_paise`, `cost_basis_inr`.
- Avoid vague names (`data`, `obj`, `temp`, `helper`, `manager`) when a
  precise one exists, and do not shadow built-ins such as `list` or `type`.
- No author names, AI labels or `_new` suffixes in names.

## 5. Functions, types and boundaries

- MUST annotate every parameter and return value, including `-> None`.
- MUST pass Pyright in strict mode. Avoid `Any`; check values from files and
  web services before using them. A cast does not check anything.
- A function MUST always return the same kind of result. `None` means a
  documented absence, never a hidden failure.
- SHOULD make options that are easy to mix up (several flags or numbers of
  the same type) keyword-only.
- MUST NOT use mutable default arguments, hidden global state, or change an
  argument the caller did not expect to change.
- SHOULD prefer early returns and plain loops over deep nesting and long
  comprehensions; comprehensions have no side effects.
- Keep downloading, validation, calculation and presentation in separate
  functions when they are separate concerns.
- Pass HTTP clients and models in as arguments, so tests can use fakes.
- Use dataclasses for internal records and Pydantic models at the API
  boundary, rather than loosely shaped dictionaries.
- MUST close files, sessions and other resources with context managers.
- Use async only where concurrency is actually needed.
- Length is a hint, not a limit: split a function when it does two things.
- MUST NOT create a catch-all `utils.py`; every module has a specific purpose.

## 6. Errors and logging

- MUST validate everything that comes from outside (uploaded CSVs, downloaded
  files, API requests) where it enters. Do not use `assert` for this.
- Catch a specific exception only to recover from it, translate it or add
  context, and keep the cause with `raise ... from exc`.
- No bare `except`, no silent `pass`, no catch-everything-and-continue. A
  broad catch is allowed only at the outermost layer, which reports the
  failure.
- MUST keep "no data", "zero", "not allowed" and "service unavailable"
  distinguishable.
- Modules log with `logging.getLogger(__name__)` and `%`-style arguments.
  Library code never configures logging or prints.
- Log a failure once, where it is handled.
- MUST NOT log or display API keys, authorization headers or personal data.
- Every network call MUST have a timeout and a bounded number of retries.
  Retry only temporary failures, respect rate limits, and never retry an
  authorization error.

## 7. Security and data integrity

- Use the least access that works; read-only where possible.
- MUST NOT commit secrets or real investor data. Keys such as
  `GROQ_API_KEY` come from the environment.
- Check required configuration at startup and fail clearly if it is missing.
- Use safe subprocess arguments and validated file paths; never build
  commands from user input.
- Keep original source files and identifiers so any result can be traced back
  to the data it came from.
- Money MUST be calculated in `Decimal` with explicit precision and rounding,
  never through binary float (see 11.1 for statistics).
- Real instants MUST be timezone-aware, normally UTC (see 11.3 for trading
  dates). Do not claim data is fresher or more final than it is.
- MUST check that source files have the expected columns and report
  incomplete data. Reprocessing MUST NOT double-count, and genuinely
  identical rows MUST NOT be dropped without a rule that says why.
- The API has no authentication and is for local use. Before it serves more
  than one machine it needs authentication, access control and rate limits.

## 8. Testing

### All tests

- A change in behavior MUST come with tests in proportion to its risk. A
  fixed bug gets a test that would have caught it. Formatting and
  documentation changes need no tests.
- Test what a function promises, not how it does it.
- Arrange, act, assert, separated by blank lines; one scenario per test.
- Name tests for the scenario: `test_missing_nav_raises_format_error`.
- Tests MUST be deterministic and independent of order, the network, real
  credentials and the developer's machine. Fix random seeds and dates; no
  sleeps.
- Use small synthetic data. Never commit real holdings or keys.
- Cover success, edge and failure cases: empty, missing and malformed input,
  unavailable services, and running twice where it matters.
- Expected values MUST be worked out independently, not with the code under
  test.

### Python tests

- pytest, with `test_*.py` files and plain `test_*` functions.
- `pytest.mark.parametrize` for one behavior over several inputs;
  `pytest.raises` for an expected exception.
- Small, function-scoped fixtures requested explicitly; `tmp_path` and
  `monkeypatch` where needed; no broad autouse fixtures.
- Fake the outside world (HTTP, the language model), not the logic. A small
  fake class is better than a chain of mocks.

### Live checks

- Tests that call NSE, mfapi.in, AMFI or Groq carry the `integration` marker
  and run only when asked for (`-m integration`). The default run needs no
  network or keys.
- A skipped live check is not a passing one. Report offline and live results
  separately.

## 9. Automated checks and dependencies

- The Python version is declared in `pyproject.toml`, dependencies are locked
  in `uv.lock`, and CI installs with `uv sync --locked`.
- Required checks, locally and in CI: `ruff format --check .`, `ruff check .`,
  `pyright` and `pytest`.
- Pyright runs in strict mode over `src` and `tests`; pytest uses strict
  markers and configuration. Notebooks, data and build outputs are excluded.
- Never claim a check passed without running it.
- CI has minimal permissions, and third-party actions are pinned to a commit.
- A suppression MUST be narrow, name the rule and give the reason. Never
  disable a check wholesale.
- Review automatic fixes before accepting them, and never weaken a tool
  setting without saying so.

## 10. Review and completion

- Work flows from an issue, to a branch, to a pull request, to `main`. A pull
  request states the problem, the new behavior and how it was validated.
- Keep each pull request to one change; separate cleanups from behavior
  changes.
- Review in this order: simplicity, correctness, comments and names,
  contracts, tests, security, documentation. AI-written code gets the same
  review.
- `main` changes only through pull requests with passing checks. Self-review
  is stated as such.
- Done means: the requirement is met, checks pass, failure cases are tested,
  documentation is updated and the pull request is merged.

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

