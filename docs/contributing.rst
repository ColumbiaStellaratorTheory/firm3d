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

Perlmutter GPU CI for forks
---------------------------

For a fork PR targeting ``master``, a maintainer with write access can apply
``GPU CI`` once per reviewed commit. Verify the current head before labeling.
Treat approval as granting **full access to the shared NERSC account and
its persistent GitHub Actions runner**. Changes to the runner can affect
later jobs and expose their credentials.

Review build scripts, dependencies, submodules, tests and examples. Reviewed
forks use the same ``firm3d-ci`` environment as branches in this repository.
Their code can access the network and modify shared files and packages.

GitHub removes the label and checks that the PR is still at the labeled SHA.
The workflow tests GitHub's merge of that commit with ``master`` and compares
it with the same ``master`` parent. If the merge is unavailable or stale, the
workflow stops before submitting a job. Check the PR and reapply the label
to retry or after reviewing a new push.

Follow **Perlmutter GPU CI (fork)** on the PR for results and timings.
