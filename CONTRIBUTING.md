# Contributing to Scrapling

Thank you for your interest in contributing to Scrapling! 

Everyone is welcome to contribute to Scrapling. 

Minor changes are more likely to be included promptly. Adding unit tests for new features or test cases for bugs you've fixed helps us ensure that the Pull Request (PR) is acceptable.

There are many ways to contribute to Scrapling. Here are some of them:

- Report bugs and request features using the [GitHub issues](https://github.com/D4Vinci/Scrapling/issues). Please follow the issue template to help us resolve your issue quickly.
- Blog about Scrapling. Tell the world how you’re using Scrapling. This will help newcomers with more examples and increase the Scrapling project's visibility.
- Join the [Discord community](https://discord.gg/EMgGbDceNQ) and share your ideas on how to improve Scrapling. We’re always open to suggestions.
- If you are not a developer, perhaps you would like to help with reviewing the translation of the [documentation](https://github.com/D4Vinci/Scrapling/tree/dev/docs)? We are not aiming to add new languages right now.

## Making a Pull Request
To ensure that your PR gets accepted, please make sure that your PR is based on the latest changes from the dev branch and that it satisfies the following requirements:

- **The PR must be made against the [**dev**](https://github.com/D4Vinci/Scrapling/tree/dev) branch of Scrapling. We will reject any PR made against the main branch.**
- **The code should pass all available tests. We use tox with GitHub's CI to run the current tests on all supported Python versions for every code-related commit.**
- **The code should pass all code quality checks like `mypy` and `pyright`. We are using GitHub's CI to enforce code style checks as well.**
- **Read our [AI Contribution Policy](AI_POLICY.md) before submitting. Any contribution made with AI assistance must disclose that in the PR or issue.**
- **Make your changes, keep the code clean with an explanation of any part that might be vague, and remember to create a separate virtual environment for this project.**
- If you are adding a new feature, please add tests for it.
- If you are fixing a bug, please add code with the PR that reproduces the bug.
- Spider platform templates are welcome when the platform exposes a uniform structure across many independent domains; single-site scrapers never belong in the library.
- Please follow the rules and coding style rules we explain below.
- Make sure there's already no other PR that solves the issue unless you think your PR is better. In that case, you should state why it's better.
- Try to avoid changing our design choices or open a discussion about it first. A general rule of thumb: too much hand-holding is bad, since most of our users are developers.


## Finding work

If you have decided to make a contribution to Scrapling, but you do not know what to contribute, here are some ways to find pending work:

- Check out the [contribution](https://github.com/D4Vinci/Scrapling/contribute) GitHub page, which lists open issues tagged as `good first issue`. These issues provide a good starting point.
- There are also the [help wanted](https://github.com/D4Vinci/Scrapling/issues?q=is%3Aissue%20label%3A%22help%20wanted%22%20state%3Aopen) issues, but know that some may require familiarity with the Scrapling codebase first. You can also target any other issue, as long as it isn't tagged `invalid`, `wontfix`, or similar.
- If you enjoy writing automated tests, you can work on increasing our test coverage. Currently, the test coverage is around 90–92%.
- Join the [Discord community](https://discord.gg/EMgGbDceNQ) and ask questions in the `#help` channel.

## Coding style
Please follow these coding conventions as we do when writing code for Scrapling:
- We use [pre-commit](https://pre-commit.com/) to automatically address simple code issues before every commit, so please install it and run `pre-commit install` to set it up. This will install hooks to run [ruff](https://docs.astral.sh/ruff/), [bandit](https://github.com/PyCQA/bandit), and [vermin](https://github.com/netromdk/vermin) on every commit. We are currently using a workflow to automatically run these tools on every PR, so if your code doesn't pass these checks, the PR will be rejected.
- We use type hints for better code clarity and [pyright](https://github.com/microsoft/pyright)/[mypy](https://github.com/python/mypy) for static type checking. If your code isn't acceptable to those tools, your PR won't pass the code quality rule.
- We use the conventional commit message format as [here](https://gist.github.com/qoomon/5dfcdf8eec66a051ecd85625518cfd13#types), so for example, we use the following prefixes for commit messages:
   
   | Prefix      | When to use it           |
   |-------------|--------------------------|
   | `feat:`     | New feature added        |
   | `fix:`      | Bug fix                  |
   | `docs:`     | Documentation change/add |
   | `test:`     | Tests                    |
   | `refactor:` | Code refactoring         |
   | `chore:`    | Maintenance tasks        |
    
    Then include the change details in the commit message body/description.

   Example:
   ```
   feat: add `adaptive` for similar elements
   
   - Added find_similar() method
   - Implemented pattern matching
   - Added tests and documentation
   ```

> Please don’t put your name in the code you contribute; git provides enough metadata to identify the author of the code.

## Development

### Getting started

1. Fork the repository and clone your fork:
   ```bash
   git clone https://github.com/<your-username>/Scrapling.git
   cd Scrapling
   git checkout dev
   ```

2. Install [uv](https://docs.astral.sh/uv/) 0.14.0. The project requires this exact version (`required-version` in `pyproject.toml`), so other versions refuse to run here:
   ```bash
   pipx install "uv==0.14.0"
   # or the standalone installer (macOS/Linux):
   curl -LsSf https://astral.sh/uv/0.14.0/install.sh | sh
   ```
   If your standalone installation is a different version, run `uv self update 0.14.0`. Don't install uv into the project's `.venv`, because `uv sync` removes packages that aren't part of the selected profile.

3. Create a development environment from `uv.lock` with all extras and the test, code quality, and tox/pre-commit tools. Scrapling itself is installed in editable mode. The lock covers Python 3.10 to 3.13; add `--python 3.13`, for example, to choose a version:
   ```bash
   uv sync --locked --all-extras --group test --group quality --group tox --no-default-groups
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

4. Install browser dependencies:
   ```bash
   scrapling install
   ```

5. Set up pre-commit hooks:
   ```bash
   pre-commit install
   ```

### Dependency management

`uv.lock` records the exact versions used for development and CI on Python 3.10, 3.11, 3.12, and 3.13. It doesn't change what Scrapling's users install: the version ranges in `[project]` stay as they are, and the tools listed in `[dependency-groups]` aren't part of the published package.

Each profile below matches a CI job or task. `uv sync` makes `.venv` match the chosen profile, so switching profiles installs and removes packages. To keep several side by side, set `UV_PROJECT_ENVIRONMENT` (for example, `UV_PROJECT_ENVIRONMENT=.venv-quality`).

| Profile      | Install command                                                              | Used for                                  |
|--------------|------------------------------------------------------------------------------|-------------------------------------------|
| Test         | `uv sync --locked --extra ai --extra shell --group test --no-default-groups` | `Development tests` workflow              |
| Code quality | `uv sync --locked --all-extras --group quality --no-default-groups`          | `Code Quality` workflow                   |
| Tox          | `uv sync --locked --only-group tox --no-default-groups --no-install-project` | `Tests` workflow and running tox locally  |
| Build        | `uv sync --locked --only-group build --no-default-groups --no-install-project` | `uv build --no-build-isolation`         |

A plain `uv build` also works: its isolated build environment uses the same pinned build tools (`build-constraint-dependencies` in `pyproject.toml`).

With the code quality profile (or the development environment above), you can run the same checks as the `Code Quality` workflow, which uses Python 3.10:
```bash
bandit -r -c .bandit.yml scrapling/
ruff check scrapling/
ruff format --check scrapling/
vermin -t=3.10- --violations --eval-annotations --no-tips scrapling/
mypy scrapling/
pyright scrapling/
```

**Checking and updating the lockfile**

- `uv lock --check` verifies that `uv.lock` matches `pyproject.toml`. The `Tests`, `Development tests`, and `Code Quality` workflows run it and fail if it doesn't.
- After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock` with your change. Unaffected packages keep their locked versions.
- Upgrade deliberately, one package at a time: `uv lock --upgrade-package <name>`, then review the `uv.lock` diff and run the tests and quality checks. Don't run a blanket `uv lock --upgrade` as part of an unrelated change.
- To move to a new uv version, update `required-version` in `pyproject.toml`, `UV_VERSION` in those three workflows, and this guide together.
- `tests/requirements.txt` is a legacy compatibility file; CI doesn't install from it. Until it's removed, keep the requirements it shares with the `test` dependency group consistent.

**What the lock doesn't cover:** pre-commit hook environments (pre-commit builds them from `.pre-commit-config.yaml`), operating system packages (such as those added by `playwright install-deps`), browser binaries, and CI runner images, including the Python patch release. The lock makes the Python dependencies repeatable, not the whole system.

### Tips

Setting the scrapling logging level to `debug` makes it easier to know what's happening in the background.
```python
import logging
logging.getLogger("scrapling").setLevel(logging.DEBUG)
```
Bonus: You can install the beta of the upcoming update from the dev branch as follows
```commandline
pip3 install git+https://github.com/D4Vinci/Scrapling.git@dev
```

## Tests
Scrapling includes a comprehensive test suite you can run with pytest. First, set up the environment from [Getting started](#getting-started) (or the test profile from [Dependency management](#dependency-management)), which includes the required `pytest` plugins. Then, running the tests will result in an output like this:
   ```bash
   $ pytest tests -m "not asyncio and not browser" -n auto
   =============================== test session starts ===============================
   platform darwin -- Python 3.13.8, pytest-8.4.2, pluggy-1.6.0 -- /Users/<redacted>/.venv/bin/python3.13
   cachedir: .pytest_cache
   rootdir: /Users/<redacted>/scrapling
   configfile: pytest.ini
   plugins: asyncio-1.2.0, anyio-4.11.0, xdist-3.8.0, httpbin-2.1.0, cov-7.0.0
   asyncio: mode=Mode.STRICT, asyncio_default_fixture_loop_scope=function, asyncio_default_test_loop_scope=function
   10 workers [515 items]
   scheduling tests via LoadScheduling

   ...<shortened>...

   =============================== 271 passed in 52.68s ==============================
   ```
Here, `-n auto` runs tests in parallel across multiple processes to increase speed.

**Note:** Run browser and async tests sequentially to avoid conflicts. To run the other tests in parallel and these groups separately:
```bash
# Non-browser tests (parallel)
pytest tests/ -m "not asyncio and not browser" -n auto

# Browser tests (sequential)
pytest tests/ -m "browser"
pytest tests/ -m "asyncio and not browser"
```

To run the full suite the way the `Tests` workflow does, including the browser tests, use tox. Every tox environment is installed from `uv.lock`:
```bash
uv sync --locked --only-group tox --no-default-groups --no-install-project  # Skip if you followed "Getting started"
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
tox -e py311 --notest                                              # Create .tox/py311
.tox/py311/bin/python -m playwright install --with-deps chromium   # On Windows: .tox\py311\Scripts\python
tox -e py311                                                       # Browser, asyncio, then parallel tests
```

Bonus: You can also see the test coverage with the `pytest` plugin below
```bash
pytest --cov=scrapling tests/
```

## Building Documentation
Documentation is built using [Zensical](https://zensical.org/). You can build it locally using the following commands:
```bash
pip install zensical
pip install -r docs/requirements.txt
for config in zensical.yml zensical.*.yml; do
    zensical build --clean --config-file "$config" || exit 1
done
zensical serve --config-file zensical.yml
```
