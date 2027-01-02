# -*- coding: utf-8 -*-
"""Menus and toolbar of the main window"""
from ._icons import get_icon
from ._preprocess import STEPS
from PySide6.QtCore import QSize
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import QDockWidget, QMessageBox
import strid

_ABOUT = """<b>strid {version}</b><br>
System identification of structures from vibration measurements.<br><br>
The menus write commands to the console, where the variable
<code>project</code> holds everything which is shown. The same commands can
be used in a script.<br><br>
<a href="https://github.com/gunnstein/strid">github.com/gunnstein/strid</a>
"""


def make_menus(window):
    """Add the menus and the toolbar to the main window

    Returns the actions by name, some of them are enabled by the window.
    """
    actions = {}

    def add(menu, name, text, tip, function, shortcut=None, icon=None):
        action = QAction(text, window)
        if shortcut is not None:
            action.setShortcut(shortcut)
        if icon is not None:
            action.setIcon(get_icon(icon, window.palette()))
        action.setToolTip("<b>{0}</b><br>{1}".format(
            text.replace("&", "").rstrip("."), tip))
        action.setStatusTip(tip)
        action.triggered.connect(lambda checked=False: function())
        menu.addAction(action)
        actions[name] = action
        return action

    def add_menu(title):
        menu = window.menuBar().addMenu(title)
        window.menus[title.replace("&", "")] = menu
        return menu

    # The menus by title. Old versions of PySide6 delete a menu which is
    # found by QAction.menu, so they are kept.
    window.menus = {}
    # The letters of the menus are not those of the panels (Alt+D is the
    # panel Data), and Alt+F is used by the console
    menu = add_menu("F&ile")
    add(menu, "new", "&New project", "Start with an empty project",
        window.new_project, QKeySequence.StandardKey.New, "new")
    add(menu, "open", "&Open...", "Open a project file, or run a script",
        window.select_file, QKeySequence.StandardKey.Open, "open")
    recent = menu.addMenu("Open re&cent")
    recent.aboutToShow.connect(lambda: window.fill_recent(recent))
    add(menu, "save", "&Save", "Save the project to its file",
        window.save_project, QKeySequence.StandardKey.Save, "save")
    add(menu, "save_as", "Save &as...", "Save the project to a new file",
        lambda: window.save_project(ask=True), "Ctrl+Shift+S")
    menu.addSeparator()
    add(menu, "import", "&Import data...",
        "Read measurements from a text file, NumPy, MATLAB or Excel",
        window.import_data, "Ctrl+Shift+I", "import")
    menu.addSeparator()
    add(menu, "save_figure", "Save &figure...",
        "Save the figure of the panel in front as PNG, SVG or PDF",
        window.save_figure)
    add(menu, "save_modes", "Save table of &modes...",
        "Save the picked modes of the identification as CSV or Excel",
        window.stabilization.save_table)
    add(menu, "report", "Save &report...",
        "Save a report with the data, the preprocessing, the stabilization "
        "diagrams, the modes and the comparisons as HTML or PDF",
        window.save_report, icon="report")
    add(menu, "script", "Save session as scri&pt...",
        "Save a Python script which repeats the session with plain strid "
        "and gives the same modes, with the raw data beside it",
        window.save_script, icon="script")
    menu.addSeparator()
    add(menu, "settings", "Se&ttings...",
        "Default values and other choices which are kept between the "
        "sessions", window.open_settings, icon="settings")
    add(menu, "extensions", "&Extensions...",
        "The installed extensions, and the installation of others from a "
        "folder", window.open_extensions)
    add(menu, "log", "Show &log file", "What was run in this and earlier "
        "sessions, with parameters, time and errors", window.show_log,
        icon="log")
    add(menu, "exit", "E&xit", "Close the program", window.close,
        QKeySequence.StandardKey.Quit)

    menu = add_menu("&Edit")
    add(menu, "undo", "&Undo", "Take back the last change of the project",
        lambda: window.run_command("project.undo()"),
        QKeySequence.StandardKey.Undo, "undo")
    add(menu, "redo", "&Redo", "Do the change which was undone again",
        lambda: window.run_command("project.redo()"),
        QKeySequence.StandardKey.Redo, "redo")

    menu = add_menu("D&ata")
    menu.addAction(actions["import"])
    steps = menu.addMenu("Add &preprocessing step")
    steps.setIcon(get_icon("preprocess", window.palette()))
    letters = set()
    for key, kind in STEPS.items():
        # A letter of its own to choose the step with
        title = kind.title
        for i, letter in enumerate(title.lower()):
            if letter.isalpha() and letter not in letters:
                letters.add(letter)
                title = title[:i] + "&" + title[i:]
                break
        action = steps.addAction(
            title + ("..." if kind.parameters else ""),
            lambda key=key: window.add_step(key))
        action.setStatusTip(kind.doc)
    actions["steps"] = steps.menuAction()
    actions["steps"].setToolTip(
        "<b>Add preprocessing step</b><br>The steps change the data which "
        "is used, in the order of the list. The raw data is kept.")

    add(menu, "copy_steps", "Copy &steps to all recordings",
        "Use the preprocessing of the recording which is shown for all the "
        "other recordings", lambda: window.copy_to_all("copy_steps"))
    add(menu, "copy_channels", "Copy &channels to all recordings",
        "Use the names, units, kinds and positions of the channels of the "
        "recording which is shown for all the other recordings. They must "
        "have the same number of channels, in the same order.",
        lambda: window.copy_to_all("copy_channels"))
    menu.addSeparator()
    add(menu, "decay", "Damping from &free decay...",
        "Find the frequency and the damping ratio of a mode from the "
        "response after the loading has stopped",
        window.open_decay_dialog)

    menu = add_menu("Ide&ntification")
    add(menu, "identify", "&New identification...",
        "Choose the method, the model orders and the parameters",
        window.open_identification_dialog, "Ctrl+Shift+N", "identify")
    add(menu, "change", "&Change...",
        "Change the settings of the identification which is shown",
        lambda: window.open_identification_dialog(change=True), icon="edit")
    add(menu, "run", "&Run", "Run the identification which is shown, in the "
        "background", window.run_current, "F5", "run")
    add(menu, "run_all", "Run &all outdated",
        "Run the identifications which have not been run, or where the data "
        "or settings were changed", lambda: window.run_command("gui.run()"))
    add(menu, "suggest", "&Suggest modes...",
        "Suggest modes from groups of stable poles in the stabilization "
        "diagram, and pick those you approve",
        window.stabilization.open_suggest_dialog)
    add(menu, "copy_identification", "Copy to all recor&dings",
        "Make the identification which is shown for each of the other "
        "recordings, with the same settings",
        lambda: window.copy_identification())
    add(menu, "pick_same", "&Pick the same modes in the others",
        "Look for the picked modes of the identification which is shown in "
        "all the other identifications, and give them the same names",
        lambda: window.pick_same())
    add(menu, "cancel", "Canc&el", "Stop the work in the background",
        lambda: window.jobs.cancel_all(wait=False))

    menu = add_menu("M&ode shapes")
    add(menu, "load_model", "&Load spatial model...",
        "Read the geometry to show the mode shapes on, from a JSON file "
        "written by strid.spatial.SpatialModel.save",
        window.modes.load_spatial_model, icon="view_3d")
    add(menu, "use_model", "&Use spatial model from the console...",
        "Use a strid.spatial.SpatialModel which is a variable of the "
        "console", window.choose_spatial_model)
    add(menu, "sensors", "&Channels of the sensors...",
        "Choose the channel which each sensor of the spatial model "
        "measures", window.modes.open_sensor_dialog)
    add(menu, "save_model", "&Save spatial model as JSON...",
        "Save the spatial model in a format which is safe to share",
        window.modes.save_spatial_model)
    menu.addSeparator()
    add(menu, "save_shape", "Save &table of the mode shape...",
        "Save the components of the mode shape as CSV or Excel",
        window.modes.save_table)
    add(menu, "merge", "&Merge recordings with moved sensors...",
        "Merge the mode shapes of identifications which share some sensors, "
        "when the other sensors were moved between the recordings",
        window.merge_modes)
    add(menu, "load_reference", "Load modes to c&ompare with...",
        "Read modes from a JSON or CSV file, e.g. from a finite element "
        "model, and compare them with the picked modes",
        window.load_reference, icon="compare")
    add(menu, "save_picked", "Save &picked modes...",
        "Save the picked modes of the identification as a JSON or CSV "
        "file, which other programs and strid.load_modes can read",
        window.save_modes)
    add(menu, "save_animation", "Save &animation...",
        "Save one period of the vibration as a GIF, or the view as a "
        "picture", window.modes.save_animation)

    menu = add_menu("&View")
    for dock in window.findChildren(QDockWidget):
        menu.addAction(dock.toggleViewAction())
    menu.addSeparator()
    add(menu, "reset_layout", "&Reset layout",
        "Place the panels as they were the first time", window.reset_layout)
    window.panels_menu = menu

    menu = add_menu("&Help")
    add(menu, "guide", "&Guide", "Open the guide in the browser",
        window.show_guide, QKeySequence.StandardKey.HelpContents)
    add(menu, "example", "&Example data",
        "Add simulated measurements of a shear frame, to try the program",
        window.add_example)
    add(menu, "example_load", "Example data with the &load",
        "The same, with the load on each floor as inputs, to try the "
        "methods which use a measured load",
        lambda: window.add_example(load=True))
    add(menu, "about", "&About strid", "The version of the program",
        lambda: QMessageBox.about(window, "About strid", _ABOUT.format(
            version=strid.__version__)))

    bar = window.addToolBar("Main")
    bar.setObjectName("Main")
    bar.setIconSize(QSize(22, 22))
    for group in (("new", "open", "save"), ("undo", "redo"),
                  ("import", "steps", "identify", "run")):
        for name in group:
            bar.addAction(actions[name])
        bar.addSeparator()
    button = bar.widgetForAction(actions["steps"])
    button.setPopupMode(button.ToolButtonPopupMode.InstantPopup)
    return actions
