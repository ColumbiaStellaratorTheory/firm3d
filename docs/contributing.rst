Contributing to FIRM3D
======================

We welcome contributions to FIRM3D! This document provides guidelines for contributing to the project.

FIRM3D uses the GNU Lesser General Public License version 3 (LGPL-3.0-only).
Please preserve copyright and license notices when incorporating third-party code.

Quick Start
-----------

1. **Set up a development environment**. Follow the compiler and MPI
   prerequisites in :doc:`installation`. Install GSL for the symplectic tests.
   From the repository root, run

   .. code-block:: bash

      python -m pip install -e ".[dev,docs]" pre-commit
      pre-commit install

2. **Run tests and checks**:

   .. code-block:: bash

      ruff check --fix .
      ruff format .
      python -m unittest discover tests/
      cd docs && make html

Building Python packages
------------------------

To test the distribution locally, start with a clean checkout and run

.. code-block:: bash

   git submodule update --init
   python -m pip install build twine
   python -m build
   python -m twine check --strict dist/*
   test_env=$(mktemp -d)
   python -m venv "$test_env"
   "$test_env/bin/python" -m pip install dist/*.whl
   "$test_env/bin/python" -I tests/test_installation.py

The build creates a source archive, then builds a wheel from that archive.
Building from the archive checks that it contains the C++ sources, headers,
and build files needed outside a Git checkout.

The **Python packages** workflow checks a Python 3.11 wheel on Linux x86-64
and macOS arm64 for packaging changes. A manual run builds the full Python
matrix in ``pyproject.toml`` and saves the tested CPU wheels and source
archive as artifacts. Publishing is a separate manual step.

Publishing a release
--------------------

The **Publish to PyPI** workflow uses
`PyPI Trusted Publishing <https://docs.pypi.org/trusted-publishers/>`_.
The GitHub publisher for ``firm3d`` must match the owner
``ColumbiaStellaratorTheory``, repository ``firm3d``, workflow
``publish.yml``, and environment ``pypi``. Restrict that environment to
the ``master`` branch. The first upload creates the project through a
`pending publisher <https://pypi.org/manage/account/publishing/>`_.

1. Set ``project.version`` in ``pyproject.toml`` and merge the release
   commit into ``master``. Tag that commit with the corresponding
   ``vX.Y.Z`` tag and push the tag.
2. Run **Python packages** on the tag. For example, to build 2.0.0, run

   .. code-block:: bash

      gh workflow run packages.yml --ref v2.0.0

3. Wait for the source archive and both wheel jobs to pass. Copy the
   numeric run ID from the end of the GitHub Actions run URL.
4. Run **Publish to PyPI** from ``master``. Enter the version without
   the leading ``v`` and the build run ID. Leave the upload box unchecked
   to verify the tag, build, and files. Review the checksums in the
   workflow summary, then repeat with the box checked to publish the
   same artifacts. PyPI does not allow overwriting uploaded filenames.
5. Install the release in a clean environment and run the verification
   in :doc:`installation`. Check that the installed version matches the tag.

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
