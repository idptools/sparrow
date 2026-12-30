Installation
============

sparrow runs on **Python 3.10+** and is **pure Python**, so there is nothing in it to
compile. The sections below cover setting up an isolated environment and installing
sparrow directly from GitHub with either ``pip`` or ``uv``.

.. note::
   One of sparrow's dependencies, metapredict, has a small C extension. If there is no
   ready-made version of it for your computer and version of Python, ``pip`` builds one,
   which needs a C compiler.

.. contents:: On this page
   :local:
   :depth: 2

1. Create a virtual environment (recommended)
---------------------------------------------

Installing into an isolated environment keeps sparrow and its dependencies from
interfering with other projects. Use either the built-in ``venv`` (with
``pip``) or `uv <https://docs.astral.sh/uv/>`_ (a fast drop-in replacement).

With ``venv`` + ``pip``
^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   # create the environment
   python -m venv sparrow-env

   # activate it
   source sparrow-env/bin/activate        # macOS / Linux
   # sparrow-env\Scripts\activate         # Windows (PowerShell/cmd)

   # make sure pip is current
   python -m pip install --upgrade pip

With ``uv``
^^^^^^^^^^^

.. code-block:: bash

   # create and activate
   uv venv sparrow-env
   source sparrow-env/bin/activate        # macOS / Linux
   # sparrow-env\Scripts\activate         # Windows

``uv`` can also manage the environment for you transparently; in that case use
``uv pip install ...`` in place of ``pip install ...`` below.

2. Install sparrow
------------------

Install from GitHub
^^^^^^^^^^^^^^^^^^^

sparrow is currently installed directly from the repository:

.. code-block:: bash

   # with pip
   pip install git+https://github.com/idptools/sparrow.git

   # with uv
   uv pip install git+https://github.com/idptools/sparrow.git

To install a specific version instead, append its tag, as listed on the
`tags page <https://github.com/idptools/sparrow/tags>`_.

.. code-block:: bash

   pip install git+https://github.com/idptools/sparrow.git@<tag>

sparrow takes its version from these tags when it is built, so
``sparrow.__version__`` tells you which one you have; between releases it also
names the commit. This documentation was built from sparrow |release|.

.. warning::
   sparrow is installed as ``idptools-sparrow`` and imported as ``sparrow``. The
   ``sparrow`` on PyPI is an unrelated package. If you have any package that is
   installed under the name ``sparrow``, remove it first, along with
   ``idptools-sparrow`` if you have that too::

       pip uninstall sparrow idptools-sparrow        # or: uv pip uninstall ...

   Both use the same folder, so with the two installed Python may run the wrong
   one. ``pip`` stops with a message if it finds the other. ``uv`` cannot check
   before it installs, so there sparrow warns you when you import it instead. The
   exception is an editable install (``-e``) with ``uv``: the other package is
   still what gets imported, so remove it first, or look at ``sparrow.__file__``
   afterwards.

Install for development
^^^^^^^^^^^^^^^^^^^^^^^

If you want to work on sparrow itself, clone it and install in editable mode:

.. code-block:: bash

   git clone https://github.com/idptools/sparrow.git
   cd sparrow
   pip install -e ".[test]"       # or ".[dev]" to add pre-commit as well

   # run the test suite, from the top of the repository
   pytest sparrow/tests

3. Verify the installation
--------------------------

.. code-block:: bash

   python -c "import sparrow; print(sparrow.__version__)"

.. code-block:: python

   from sparrow import Protein

   p = Protein("MEEEKKKKSSSTTTDDD")
   print(p.FCR, p.NCPR, p.kappa)

If those run without error, sparrow is installed correctly.

Dependencies
------------

Everything sparrow needs is installed with it, including PyTorch, which runs the
deep-learning predictors. The two exceptions are below.

pLDDT2
^^^^^^

``predictor.pLDDT2()`` is a network trained with PARROT 2, which has not been released
yet. To use it, install PARROT 2 from its branch, which needs Python 3.11 or newer:

.. code-block:: bash

   pip install "git+https://github.com/idptools/parrot.git@parrot2"

Every other predictor, including ``pLDDT()``, works without it.

Multiple sequence alignment
^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~sparrow.sequence_analysis.alignment.SequenceAlignment` aligns
sequences with `pyFAMSA <https://github.com/althonos/pyfamsa>`_, which sparrow
installs only if you ask for its ``alignment`` extra:

.. code-block:: bash

   pip install "idptools-sparrow[alignment] @ git+https://github.com/idptools/sparrow.git"

   # or, in a clone
   pip install -e ".[alignment]"

Nothing else in sparrow needs pyFAMSA. Without it, importing
``sparrow.sequence_analysis.alignment`` raises an error saying how to install
it. The ``test`` extra includes it, so the test suite covers alignment too.

Next steps
----------

* New to sparrow? See :doc:`../examples` for worked, runnable
  walkthroughs.
* Looking for a specific call? Everything you can do with a protein is in
  :doc:`../protein/index`, and with many in :doc:`../batch/index`.
