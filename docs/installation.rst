Installation
============

Install with pip
----------------

Install the `PyPI release <https://pypi.org/project/firm3d/>`_ in a new
virtual environment. Python 3.11 is a good starting point.

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install firm3d

Pip installs a prebuilt CPU wheel when available for your platform.
The wheel builds target CPython 3.10–3.14 on Linux x86-64 and Apple
Silicon macOS. They include the compiled ``firm3dpp`` extension and
the default particle tracer. For Jupyter, run
``python -m pip install "firm3d[notebooks]"``.

FIRM3D requires Python 3.9 or newer. If there is no compatible wheel,
pip builds from the source archive. For compiler prerequisites or to
enable CUDA, MPI, GSL, or OpenMP, see `Build from source`_.

Verify the installation
-----------------------

Run this check in the same environment. It imports the compiled extension
and evaluates an analytic magnetic field at a point where the field
strength is 1.1 T.

.. code-block:: bash

   python -m pip check
   python - <<'PY'
   import numpy as np
   import firm3dpp
   from firm3d.field.boozermagneticfield import BoozerAnalytic

   field = BoozerAnalytic(etabar=0.1, B0=1, N=0, G0=1, psi0=1, iota0=0.4)
   field.set_points(np.array([[0.5, 0.0, 0.0]]))
   np.testing.assert_allclose(field.modB(), [[1.1]])
   print("FIRM3D", firm3dpp.__version__, "passed the field check")
   PY

Build from source
-----------------

Use a fresh environment with a C++17 compiler and Python development
headers. On Ubuntu 24.04, run
``sudo apt install git build-essential python3-dev python3-venv``.
On macOS, ``xcode-select --install`` provides Git and Apple Clang.
If there is no compatible
`booz_xform wheel <https://pypi.org/project/booz-xform/>`_, install
the NetCDF C development files as well (``libnetcdf-dev`` on Ubuntu).

Install the development libraries for any `Optional features`_ first.
To compile the PyPI release with these libraries, run

.. code-block:: bash

   python -m pip install --no-cache-dir --no-binary=firm3d firm3d

For the latest development version, install directly from GitHub
with Git available on your path.

.. code-block:: bash

   python -m pip install "git+https://github.com/ColumbiaStellaratorTheory/firm3d.git"

Pip fetches the pinned submodules for Git installs. The PyPI source
archive includes these headers. GitHub's automatic ZIP omits them.
Pip supplies the build tools and Boost headers, then compiles the native
extension. To limit memory use, run ``export CMAKE_BUILD_PARALLEL_LEVEL=2``
before installing.

Install from a checkout
-----------------------

For the examples or to modify FIRM3D, clone the repository and run pip
from its root in an activated environment.

.. code-block:: bash

   git clone --recurse-submodules https://github.com/ColumbiaStellaratorTheory/firm3d.git
   cd firm3d
   python -m pip install .

For an editable installation, use ``python -m pip install -e .`` in the
last step. Python edits take effect on the next import. Repeat the install
after changing C++ or CUDA code. Use ``python -m pip install -e ".[notebooks]"``
to include Jupyter. See :doc:`contributing` for test dependencies.

Optional features
-----------------

Install the development files for any optional libraries **before**
running pip. Use ``python -m pip install -v .`` from the checkout to see
which libraries CMake detects.

* **GSL** enables the symplectic solver. Install ``libgsl-dev`` on Ubuntu
  or ``gsl`` from conda-forge.
* **MPI** requires MPI headers and libraries for parallel interpolation.
  Install an MPI implementation (for example, ``libopenmpi-dev`` on Ubuntu),
  then run ``python -m pip install ".[mpi]"`` to include ``mpi4py``. Use the
  same MPI implementation for the C++ extension and ``mpi4py``.
* **OpenMP** is enabled when CMake finds compiler and runtime support.
* **CUDA** bindings are built when CMake finds ``nvcc`` and the host C++
  compiler can include ``cuda_runtime.h``. If conda compilers cannot see a
  system toolkit under ``/usr/include``, try
  ``CC=gcc CXX=g++ python -m pip install .``. To disable CUDA explicitly,
  run ``CMAKE_ARGS="-DUSE_CUDA=OFF" python -m pip install .``.

Platform-specific conda scripts
-------------------------------

For an existing conda setup, the following scripts create a separate
environment and prompt for its name or path. Run them from the **parent**
of the ``firm3d`` checkout. The macOS and Perlmutter scripts add conda-forge
to your configured channels.

macOS
~~~~~

The macOS script also builds an editable copy of ``booz_xform`` from a
sibling checkout. If you only need the standard CPU build, the pip
installation above handles this dependency automatically.

.. code-block:: bash

   git clone https://github.com/hiddenSymmetries/booz_xform.git
   bash firm3d/install/macOS/install_firm3d_osx.sh

Perlmutter (NERSC)
~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   bash firm3d/install/perlmutter/install_firm3d_perlmutter.sh

Landau (Columbia)
~~~~~~~~~~~~~~~~~

The Landau script builds FIRM3D with the system GCC and the CUDA and MPI
tools from the ``nvhpc/26.9`` module. It uses conda-forge without changing
your configured channels.

.. code-block:: bash

   bash firm3d/install/landau/install_firm3d_landau.sh

After installation, load the module and activate the environment. Replace
``firm3d-gcc`` with the name or path you entered when prompted.

.. code-block:: bash

   module load nvhpc/26.9
   conda activate firm3d-gcc
