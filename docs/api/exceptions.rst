``sparrow.sparrow_exceptions``
==============================

.. automodule:: sparrow.sparrow_exceptions
   :no-members:
   :no-inherited-members:

Exceptions
----------

.. autoexception:: sparrow.sparrow_exceptions.SparrowException
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.ProteinException
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.PatterningException
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.CalculationException
   :no-inherited-members:

The predictors have one of their own,
:class:`~sparrow.predictors.batch_predictor.InvalidSequenceException`, for a sequence a
network cannot read.

Warnings
--------

A warning is not an error: the call still returns a result, but the warning tells you
something you should know before using it. They share a base class, so you can silence
them as a group::

    import warnings
    from sparrow.sparrow_exceptions import SparrowWarning

    warnings.filterwarnings("ignore", category=SparrowWarning)

.. autoexception:: sparrow.sparrow_exceptions.SparrowWarning
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.BackgroundQualityWarning
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.ClusteringQualityWarning
   :no-inherited-members:

.. autoexception:: sparrow.sparrow_exceptions.NullModelWarning
   :no-inherited-members:
