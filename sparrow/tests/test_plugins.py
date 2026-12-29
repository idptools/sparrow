import copy
import pickle

import pytest

from sparrow.protein import Protein
from sparrow.sequence_analysis import plugins
from sparrow.sequence_analysis.plugins import BasePlugin


@pytest.fixture
def protein():
    sequence = "LLERYIPKHQKCLTSAQRSSIDPLDIEDVYQHKKPKFSSKSHIWHVYNENSNRQKLEHVKVNKGSKASLFINKEDVYEYYQKDPKNTKFGKSKHKQSTLDQIYSTGLRKGNLHNVKDPNTNVPKGIGRRKTQHKRTQVDDVDCNPRKILAVSPSRRINRLVTYQQHIPETHNDLPEELCEPSSLTLSSLRNGLDSSTEACSVSKEKHIQNLDLSDSQEVQCLELESVDQTEAVSFPGLLLHKEIKLPVVTTDKQPHTLQEQHHVLYKSHENSNLV"
    return Protein(sequence)


def test_multiplicative_fcr_plugin(protein):
    plugin_manager = protein.plugin
    double_fcr_result = plugin_manager.MultiplicativeFCR()
    expected_result = 2.0 * protein.FCR
    assert pytest.approx(double_fcr_result, 0.000001) == expected_result


def test_plugin_manager_cache(protein):
    plugin_manager = protein.plugin
    first_result = plugin_manager.MultiplicativeFCR()
    second_result = plugin_manager.MultiplicativeFCR()
    assert first_result == second_result


def test_invalid_plugin(protein):
    plugin_manager = protein.plugin
    with pytest.raises(AttributeError):
        plugin_manager.NonExistentPlugin


def test_multiple_plugins(protein):
    class TripleFCR(BasePlugin):
        def calculate(self, factor=3.0):
            return factor * self.protein.FCR

    class QuadrupleFCR(BasePlugin):
        def calculate(self, factor=4.0):
            return factor * self.protein.FCR

    plugin_manager = protein.plugin
    # plugin_manager._PluginManager__plugins is a dictionary that stores plugins.
    # we can add a new plugin to it by assigning a new key-value pair to it.
    plugin_manager._PluginManager__plugins["TripleFCR"] = TripleFCR(protein)
    plugin_manager._PluginManager__plugins["QuadrupleFCR"] = QuadrupleFCR(protein)

    # Testing TripleFCR plugin
    triple_fcr_result = plugin_manager.TripleFCR(factor=3.0)
    expected_triple_result = 3.0 * protein.FCR
    assert pytest.approx(triple_fcr_result, 0.000001) == expected_triple_result

    # Testing QuadrupleFCR plugin
    quadruple_fcr_result = plugin_manager.QuadrupleFCR(factor=4.0)
    expected_quadruple_result = 4.0 * protein.FCR
    assert pytest.approx(quadruple_fcr_result, 0.000001) == expected_quadruple_result


def test_base_plugin_initialization(protein):
    class TestPlugin(BasePlugin):
        def calculate(self):
            return protein.FCR

    plugin = TestPlugin(protein)
    assert plugin.protein == protein


def test_base_plugin_abstract_method(protein):
    with pytest.raises(TypeError):
        BasePlugin(protein)


@pytest.mark.parametrize(
    "copy_protein", [copy.copy, copy.deepcopy, lambda protein: pickle.loads(pickle.dumps(protein))]
)
def test_a_protein_can_be_copied_and_pickled_after_its_plugins_are_used(protein, copy_protein):
    double_fcr = protein.plugin.MultiplicativeFCR()
    copied = copy_protein(protein)
    assert copied.sequence == protein.sequence
    assert copied.plugin.MultiplicativeFCR() == double_fcr
    assert copied.plugin.MultiplicativeFCR(factor=3.0) == pytest.approx(3.0 * protein.FCR)


@pytest.mark.parametrize("name", ["__name__", "_repr_html_", "_missing", "annotations", "BasePlugin", "NoSuchPlugin"])
def test_a_name_that_is_not_a_plugin_is_not_an_attribute(protein, name):
    assert not hasattr(protein.plugin, name)


def test_a_package_the_plugins_need_is_named_when_missing(protein, tmp_path, monkeypatch):
    (tmp_path / "plugins_needing_a_package.py").write_text("import a_package_nobody_has\n")
    monkeypatch.syspath_prepend(tmp_path)
    monkeypatch.setattr(plugins, "_CONTRIBUTED_MODULE", "plugins_needing_a_package")
    with pytest.raises(ModuleNotFoundError, match="needs 'a_package_nobody_has'"):
        protein.plugin
