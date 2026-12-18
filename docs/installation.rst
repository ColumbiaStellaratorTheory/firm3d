Installation
============

Install with pip
----------------

On Linux or macOS, use Python 3.11, Git, and a C++17 compiler for the
simplest setup. On Ubuntu 24.04 you can install the prerequisites with
``sudo apt install git build-essential python3-dev python3-venv``.
On macOS, ``xcode-select --install`` provides Git and Apple Clang.

Create a virtual environment and install the current development version
from GitHub. You can run these commands outside a checkout.

.. code-block:: bash

   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install "git+https://github.com/ColumbiaStellaratorTheory/firm3d.git"

Pip fetches the pinned Git submodules, installs the Python dependencies
and build tools, and compiles the ``firm3dpp`` extension. This can take
several minutes. A normal pip build supplies Boost headers if no suitable
system installation is available. To limit memory use during compilation,
run ``export CMAKE_BUILD_PARALLEL_LEVEL=2`` before running pip.

FIRM3D requires Python 3.9 or newer. On platforms without a compatible
`booz_xform wheel <https://pypi.org/project/booz-xform/>`_, install
the NetCDF C development files before building
(``libnetcdf-dev`` on Ubuntu). FIRM3D is currently installed from GitHub
or a local distribution file. The automatic GitHub ZIP archive omits
the required submodules.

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

If you already have a FIRM3D wheel or source distribution, pass its path
to ``python -m pip install``. A compatible wheel skips compilation. The CPU
wheels built by this project omit CUDA, MPI, GSL, and OpenMP. Build from
source for these features.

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
of the ``firm3d`` checkout. Both scripts add conda-forge to your channels.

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
