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

For branches in this repository, apply the ``GPU CI`` label to run GPU tests
and compare timings with the base branch. Further pushes run automatically
while the label is present. Pushes to ``master`` also run the GPU suite.

For a fork PR targeting ``master``, a maintainer with write access can run
one reviewed commit. The label alone does not start a Perlmutter job for a fork.

1. Review the full changes at the PR's current head, including build scripts,
   dependencies, tests and examples. Only proceed if you trust that code to
   run under the NERSC runner's account. The runner and its environment are
   shared, and a read-only GitHub token does not isolate the build.
2. Open **Actions → Perlmutter GPU CI → Run workflow**. Select ``master``,
   enter the PR number and the full 40-character head SHA you reviewed,
   then click **Run workflow**. To use the GitHub CLI instead, substitute
   those same values in the command below.

   .. code-block:: bash

      gh workflow run perlmutter-ci.yml --repo ColumbiaStellaratorTheory/firm3d \
        --ref master -f pr_number=PR_NUMBER -f head_sha=REVIEWED_HEAD_SHA

3. Check the run summary for timings against the dispatch's ``master`` commit.
   The run tests the exact fork head using the CI scripts from ``master``.
   It does not post a PR comment, create a check on the fork commit or
   upload coverage to Codecov. Review and dispatch again for new commits.

GitHub verifies the PR is open and still points to the supplied SHA before
the Perlmutter job starts. If the contributor pushes during a run, the
checkout stays pinned to the reviewed commit.
