Contributing to FIRM3D
======================

We welcome contributions to FIRM3D! This document provides guidelines for contributing to the project.

Quick Start
-----------

1. **Set up development environment**:

   .. code-block:: bash

      pip install -e ".[dev]"
      pre-commit install

2. **Run tests and checks**:

   .. code-block:: bash

      ruff check --fix .
      ruff format .
      python -m unittest discover tests/
      cd docs && make html

Code Style
----------

We use `ruff <https://github.com/astral-sh/ruff>`_ for automated code formatting and linting.

**Key Commands:**

- ``ruff check .`` - Check for style issues
- ``ruff check --fix .`` - Auto-fix issues
- ``ruff format .`` - Format code

**Configuration:**
The project includes a ``pyproject.toml`` file with ruff configuration that excludes ``thirdparty/`` directories and ignores physics-specific conventions (E731, E741, E722).

**Pre-commit Hooks:**
Install with ``pre-commit install`` to automatically run code quality checks before each commit.

**Note:** Ruff linting checks are configured as **informational only** and will not block commits. This allows you to commit your work while still having access to linting feedback. You can address linting issues at your convenience.

Development Workflow
--------------------

1. **Create a feature branch or fork** for your changes
2. **Make your changes** following the style guidelines
3. **Test locally** before pushing:

   .. code-block:: bash

      ruff check --fix .
      ruff format .
      python -m unittest discover tests/
      cd docs && make html

4. **Commit your changes**: Pre-commit hooks will run automatically but won't block commits
5. **Optional: Address linting issues** when convenient:

   .. code-block:: bash

      # Check for linting issues
      ruff check .

      # Auto-fix what can be fixed
      ruff check --fix .

      # Format code
      ruff format .

6. **Push and monitor CI**: Check GitHub Actions for automated tests
7. **Submit a pull request**

Perlmutter GPU CI
-----------------

Apply the ``GPU CI`` label to a pull request to run the GPU suite and compare
timings with the base branch.

* **Branches in this repository** run again on subsequent pushes while the
  label is present. Pushes to ``master`` also run the GPU suite.
* **Forks targeting master** use the label once. A maintainer with write
  access should review the changes and confirm the latest commit is still
  the one they reviewed before applying the label. This authorizes the PR
  head at the instant the label is applied. GitHub removes the label
  automatically. Review and reapply it to test a new commit or retry.

Only authorize code you trust to run under the NERSC runner's account.
Review build scripts, dependencies, tests and examples as well as the
implementation. The self-hosted runner and its environment are shared.

For a fork, GitHub checks the labeler's permissions and verifies the PR is
still open at the same commit before scheduling work on Perlmutter. If the
head has changed, the request fails. Once verified, the checkout is pinned
to that SHA. The test harness and comparison baseline come from ``master``.

Follow **Perlmutter GPU CI (fork)** on the PR to see the run summary and
timings. Fork runs skip Codecov and use a read-only GitHub token on
Perlmutter. If the check never appears, look for the label request and
verification steps under **Actions**.
