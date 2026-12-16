# Contributing Guidelines

This repository is the maintained reference implementation of the Atari Benchmark.

We welcome bug reports and narrowly scoped fixes, but changes to benchmark semantics, scoring, defaults, environment handling, or the public agent interface require maintainer agreement before implementation.

The repository is intentionally simple and structured as a script-style benchmark rather than a packaged library.

---

## Issues

When opening an issue, please indicate whether it is a bug report, feature request, or question.

For bug reports, include enough information to reproduce the issue when possible, including the relevant environment, command, configuration, and error output.

Maintainer response times may vary.

---

## Pull Requests

We welcome:

- Bug fixes
- Small, testable improvements
- Minor documentation updates

We generally do **not** accept:

- Major refactors
- Large architectural changes
- API redesigns
- Subsystem rewrites

Please keep pull requests focused on a single change and reasonably small enough to review and test.

For substantial changes or anything that may alter benchmark behavior, open an issue before starting the work.

---

## Testing

Contributors are responsible for testing their changes before submitting a pull request.

Where applicable, include the command or procedure used to test the change in the pull request description. Changes to benchmark behavior should include enough information for maintainers to reproduce and evaluate the result.

---

## Development Setup

Python 3.10 or newer is required.

Create and activate a Python virtual environment before installing development dependencies:

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements-dev.txt

Development tools are configured via pyproject.toml and .pre-commit-config.yaml.

No git hooks are required to contribute.

---

## Formatting and Linting

With the development environment activated, run the repository formatting script before submitting a pull request:

    ./scripts/format_code.sh

This script runs the formatting and linting pipeline defined by the repository.

Pull requests should not introduce formatting or lint errors. Maintainers may request formatting fixes before review.

---

## Code Review

All contributions must go through GitHub pull requests.

Submissions should:

- be small and easy to review
- focus on a single change or improvement
- include tests or examples if applicable

---

## Contributor License Agreement (CLA)

This project does **not** require a CLA.

By submitting a pull request you agree that your contribution may be distributed under the repository's Apache 2.0 license.
