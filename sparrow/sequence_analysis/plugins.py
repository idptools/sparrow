"""Plugin infrastructure for Sparrow sequence analysis.

This module provides a lightweight dynamic plugin discovery and execution
mechanism used by Sparrow to run community contributed sequence analysis
routines. Plugins are simple subclasses of :class:`BasePlugin` that
implement a single :meth:`BasePlugin.calculate` method. They are discovered
at runtime from the ``sparrow.sequence_analysis.community_plugins.contributed``
namespace and exposed as attributes on :class:`PluginManager` instances.

Typical usage
-------------
>>> from sparrow import Protein
>>> plugins = Protein("MEEEKKKKSSSTTTDDD").plugin     # this protein's PluginManager
>>> result = plugins.MultiplicativeFCR()              # call a plugin with no args
>>> result2 = plugins.MultiplicativeFCR(factor=3.0)   # call a plugin with args (cached)

Caching
-------
Results of plugin executions are memoized per plugin + arguments so repeated
calls with identical arguments are O(1) after the first computation.

Notes
-----
* Accessing an unknown attribute raises ``AttributeError`` listing available plugins.
* Autocompletion is improved via ``__dir__`` which returns discovered plugin names.

"""

from __future__ import annotations

import importlib
import inspect
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from sparrow.tools.utilities import copy_of

if TYPE_CHECKING:  # pragma: no cover - only for type checking
    from sparrow import Protein

__all__ = ["PluginWrapper", "PluginManager", "BasePlugin"]

# The module every contributed plugin is in
_CONTRIBUTED_MODULE = "sparrow.sequence_analysis.community_plugins.contributed"


def _contributed_plugins():
    """Import the contributed plugins.

    Returns
    -------
    dict[str, type]
        Each plugin class defined in the contributed module, by its name.

    Raises
    ------
    ModuleNotFoundError
        If the module needs a package that is not installed.
    """
    try:
        module = importlib.import_module(_CONTRIBUTED_MODULE)
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            f"sparrow's plugins could not be loaded: {_CONTRIBUTED_MODULE} needs {error.name!r}, which is not "
            "installed.",
            name=error.name,
        ) from error
    return {
        name: obj
        for name, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, BasePlugin) and obj.__module__ == _CONTRIBUTED_MODULE
    }


class PluginWrapper:
    """Callable wrapper adding argument-aware result caching for a plugin.

    The wrapper caches results keyed by the positional argument tuple and a
    frozenset of keyword argument items to avoid repeated calculations for
    identical invocations of the underlying plugin's ``calculate`` method.

    Parameters
    ----------
    name : str
        Canonical plugin name (class name).
    cache_dict : dict[str, dict[tuple, Any]]
        Shared memoization dictionary managed by :class:`PluginManager`.
    plugin_instance : BasePlugin
        Instantiated plugin object providing ``calculate``.

    Notes
    -----
    The cache key is constructed as ``(args, frozenset(kwargs.items()))``. If
    any argument value is unhashable, the call is computed without caching.
    """

    def __init__(self, name, cache_dict, plugin_instance):
        self.name = name
        self.cache_dict = cache_dict
        self.plugin_instance = plugin_instance

    def __call__(self, *args, **kwargs):
        """Execute the wrapped plugin with memoization.

        Parameters
        ----------
        *args
            Positional arguments forwarded to ``calculate``.
        **kwargs
            Keyword arguments forwarded to ``calculate``.

        Returns
        -------
        Any
            Result returned by the plugin's ``calculate`` method. It is cached,
            and each call hands back a copy, so changing it cannot change what a
            later call returns.
        """
        # Create hashable cache key for args and kwargs. If any argument value is
        # unhashable (e.g. a numpy array, list, or dict) fall back to computing
        # the result directly without memoization rather than crashing.
        try:
            cache_key = (args, frozenset(kwargs.items()))
        except TypeError:
            return self.plugin_instance.calculate(*args, **kwargs)

        # Check if the result is cached
        if cache_key not in self.cache_dict[self.name]:
            self.cache_dict[self.name][cache_key] = self.plugin_instance.calculate(*args, **kwargs)

        return copy_of(self.cache_dict[self.name][cache_key])


class PluginManager:
    """Discover, load, cache, and expose community contributed plugins.

    A :class:`PluginManager` instance behaves as a dynamic attribute container
    where each attribute access corresponding to a discovered plugin name
    returns a callable :class:`PluginWrapper`. Invoking that callable executes
    the plugin's :meth:`BasePlugin.calculate` method with transparent caching
    keyed by arguments.

    Parameters
    ----------
    protein_obj : Protein
        Protein object whose sequence (and related metadata) plugin analyses
        will operate on.

    Attributes
    ----------
    _available_plugins : list[str]
        Names of all plugin classes discovered under the contributed namespace.
    _PluginManager__protein_obj : Protein
        Stored protein instance (private attribute).
    _PluginManager__precomputed : dict[str, dict[tuple, Any]]
        Nested dictionary mapping plugin name to cached results keyed by the
        argument signature tuple used in :class:`PluginWrapper`.
    _PluginManager__plugins : dict[str, BasePlugin]
        Loaded plugin instances keyed by name.

    Notes
    -----
    * Discovery happens once at initialization.
    * Attribute access for an undiscovered plugin raises ``AttributeError`` with
      a helpful list of available plugins.
    * Autocompletion in interactive environments is aided by overriding
      ``__dir__`` to include discovered plugin names.
    """

    def __init__(self, protein_obj: "Protein"):
        """Initialize the manager and eagerly discover available plugins.

        Parameters
        ----------
        protein_obj : Protein
            Protein instance passed to each plugin upon first access.

        Raises
        ------
        ModuleNotFoundError
            If the contributed plugins need a package that is not installed.
        """
        self.__protein_obj = protein_obj
        # Memoization for both args and no-args results
        self.__precomputed = defaultdict(dict)
        self.__plugins = {}

        self._available_plugins = self._discover_plugins()

    def _discover_plugins(self):
        """Return a list of contributed plugin class names.

        Discovery is limited to classes that:
        * Reside directly in the contributed plugins module; and
        * Subclass :class:`BasePlugin`.

        Returns
        -------
        list[str]
            Sorted list of discovered plugin class names (may be empty).
        """
        return list(_contributed_plugins())

    def __getattr__(self, name: str):
        """Lazily load a plugin and return its callable wrapper.

        Parameters
        ----------
        name : str
            Plugin class name to access.

        Returns
        -------
        PluginWrapper
            Wrapper that dispatches to the plugin's ``calculate`` and caches results.

        Raises
        ------
        AttributeError
            If there is no plugin of that name.
        """
        # Python gets here only for a name this object does not have, so one that
        # starts with an underscore is never a plugin. copy and pickle ask for some
        # before the object has any of its attributes, self.__plugins included, and
        # looking for it here would then come straight back to this method for ever
        if name.startswith("_"):
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

        if name not in self.__plugins:
            plugin_class = _contributed_plugins().get(name)
            if plugin_class is None:
                raise AttributeError(
                    f"Plugin '{name}' not found. Available plugins are: {list(self._available_plugins)}"
                )
            self.__plugins[name] = plugin_class(protein=self.__protein_obj)

        plugin_instance = self.__plugins[name]

        return PluginWrapper(name, self.__precomputed, plugin_instance)

    def __dir__(self):
        """Return default attributes plus dynamically discovered plugin names."""
        return super().__dir__() + self._available_plugins


class BasePlugin(ABC):
    """Abstract base class for all contributed plugins.

    Subclasses must implement :meth:`calculate`, operating on the provided
    protein object's sequence to return an analysis result.

    Parameters
    ----------
    protein : Protein
        Protein instance supplied by :class:`PluginManager`.
    """

    def __init__(self, protein: "Protein"):
        self.__protein_obj = protein

    @abstractmethod
    def calculate(self) -> Any:
        """Run the plugin's analysis logic.

        Returns
        -------
        Any
            Result of the contributed analysis (type is plugin-specific).
        """
        pass

    @property
    def protein(self):
        """Return the protein instance associated with this plugin."""
        return self.__protein_obj
