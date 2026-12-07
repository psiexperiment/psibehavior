'''
The NAFC and SDT analyses add each trial on psi's control-dispatcher thread
(trial_end), but their results drive tables, plots and labels, which may
only change on the GUI thread: changing them from another thread can
corrupt memory and crash psi.
'''
from types import SimpleNamespace
import threading

import enaml
from enaml.qt.QtWidgets import QApplication

with enaml.imports():
    from psibehavior.paradigms.nafc_analysis import (
        NAFCAnalysisPlugin, save_results,
    )
    from psibehavior.paradigms.sdt_analysis import SDTAnalysisPlugin


def nafc_trial(level, correct, subtype=None):
    return {'level': level, 'correct': correct, 'trial_subtype': subtype}


def sdt_trial(trial_type, correct, level=None):
    return {'trial_type': trial_type, 'trial_subtype': None,
            'correct': correct, 'reaction_time': 0.5, 'level': level}


def on_another_thread(fn, *args):
    thread = threading.Thread(target=fn, args=args)
    thread.start()
    thread.join()


def add_trial_on_another_thread(plugin, trial):
    on_another_thread(plugin.append_data,
                      SimpleNamespace(parameters={'result': trial}))


def test_nafc_results_change_on_the_gui_thread():
    plugin = NAFCAnalysisPlugin(grouping=['level'])
    plugin.data = [nafc_trial(40, True)]
    first = plugin.results
    add_trial_on_another_thread(plugin, nafc_trial(40, False))
    # Not until the GUI thread gets to it...
    assert plugin.results is first
    QApplication.processEvents()
    # ...and then with both trials.
    assert plugin.results['n_trials'].tolist() == [2]


def test_sdt_results_change_on_the_gui_thread():
    plugin = SDTAnalysisPlugin(grouping=['level', 'trial_type'],
                               fa_mode='overall')
    plugin.data = [sdt_trial('target', True, 40), sdt_trial('reference', True)]
    plugin.update_results()
    assert plugin.fa == 0
    add_trial_on_another_thread(plugin, sdt_trial('reference', False))
    assert plugin.fa == 0
    QApplication.processEvents()
    assert plugin.fa == 0.5
    assert plugin.results is not None


def test_compute_results_sets_nothing():
    plugin = NAFCAnalysisPlugin()
    plugin.data = [nafc_trial(40, True)]
    plugin.grouping = ['level']
    QApplication.processEvents()
    results = plugin.results
    computed = plugin.compute_results(limit=0, include_repeats=True)
    assert computed['n_trials'].tolist() == [1]
    assert plugin.results is results


def test_nafc_saves_every_trial_at_experiment_end():
    # save_results runs at experiment_end, on the control dispatcher. It
    # saves every trial, repeats included, whatever the panel shows, even
    # before `results` has caught up on the GUI thread.
    plugin = NAFCAnalysisPlugin(grouping=['level'], limit=1,
                                include_repeats=False)
    plugin.data = [nafc_trial(40, True), nafc_trial(40, False, 'repeat'),
                   nafc_trial(40, True)]
    QApplication.processEvents()
    saved = []
    sink = SimpleNamespace(
        save_dataframe=lambda name, df, index: saved.append(df))
    plugins = {
        'psi.data': SimpleNamespace(find_sink=lambda name: sink),
        'nafc_analysis': plugin,
    }
    workbench = SimpleNamespace(get_plugin=plugins.__getitem__)

    on_another_thread(save_results, workbench, 'nafc_analysis')
    assert [df['n_trials'].tolist() for df in saved] == [[3]]
    # The panel then shows what was saved.
    assert plugin.limit == 1
    QApplication.processEvents()
    assert plugin.limit == 0
    assert plugin.include_repeats
    assert plugin.results['n_trials'].tolist() == [3]
