# -*- coding: utf-8 -*-
"""Report of a project as one HTML file, without Qt

The figures are inside the file, such that it can be sent as it is.
"""
import base64
import html
import io
import os
import time
import numpy as np
import strid
from . import _figures
from ._compare import HEADERS
from ._identify import METHODS, find_mean_phase
from ._scene import Scene
from ._tables import format_range

__all__ = ["make_report", "save_report"]

_STYLE = """
body { font-family: "Segoe UI", Helvetica, Arial, sans-serif; color: #222;
       max-width: 960px; margin: 2em auto; padding: 0 1em; line-height: 1.45; }
h1 { font-size: 1.7em; margin-bottom: .1em; }
h2 { font-size: 1.3em; border-bottom: 1px solid #ccc; padding-bottom: .15em;
     margin-top: 1.8em; }
h3 { font-size: 1.05em; margin-top: 1.4em; }
table { border-collapse: collapse; margin: .6em 0; font-size: .9em; }
th, td { border: 1px solid #ccc; padding: .2em .6em; text-align: right;
         white-space: nowrap; }
th { background: #f0f0f0; }
td.text, th.text { text-align: left; white-space: normal; }
img { max-width: 100%; }
p.meta, p.note { color: #666; font-size: .9em; }
p.warning { color: #a04800; }
"""


def _escape(value):
    return html.escape(str(value))


def _make_table(headers, rows, styles=None, text_columns=(0,)):
    """HTML of a table, where the numbers are written with the styles"""
    # The head is repeated when the table continues on a new page
    lines = ["<table>", "<thead><tr>" + "".join(
        '<th{0}>{1}</th>'.format(
            ' class="text"' if i in text_columns else "", _escape(header))
        for i, header in enumerate(headers)) + "</tr></thead>", "<tbody>"]
    for row in rows:
        cells = []
        for i, value in enumerate(row):
            if value is None:
                text = ""
            elif styles is not None and styles[i] is not None:
                text = styles[i].format(value)
            else:
                text = str(value)
            cells.append("<td{0}>{1}</td>".format(
                ' class="text"' if i in text_columns else "", _escape(text)))
        lines.append("<tr>" + "".join(cells) + "</tr>")
    return "\n".join(lines + ["</tbody>", "</table>"])


def _make_figure(draw, size=(9., 4.2), dpi=110):
    """HTML of a figure, which is drawn by the function"""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    with np.errstate(divide="ignore", invalid="ignore"):
        draw(figure)
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi)
    return ('<p class="figure"><img data-inches="{0:g} {1:g}" alt="" '
            'src="data:image/png;base64,{2}"></p>').format(
        size[0], size[1],
        base64.b64encode(buffer.getvalue()).decode("ascii"))


def _format_complex(value):
    """Amplitude and phase angle, which is shorter than the two parts"""
    return "{0:.3f} ∠ {1:z.0f}°".format(
        abs(value), np.degrees(np.angle(value)) + 0.)


def _describe_recording(project, recording, nperseg):
    out = ["<h3>{0}</h3>".format(_escape(recording.name))]
    data, fs = recording.process()
    source = ""
    if recording.source is not None and recording.source.get("path"):
        source = " Read from {0}.".format(
            _escape(os.path.basename(recording.source["path"])))
    out.append(
        "<p>{0} channels, {1} samples at {2:g} Hz ({3:.1f} s).{4}</p>".format(
            len(recording.channels), recording.data.shape[1], recording.fs,
            recording.duration, source))
    for warning in recording.check():
        out.append('<p class="warning">Warning: {0}</p>'.format(
            _escape(warning)))
    rows = []
    for channel in recording.channels:
        rows.append((
            channel.name, channel.unit, channel.kind,
            "yes" if channel.reference else "",
            "yes" if channel.enabled else "no",
            "" if channel.position is None else ", ".join(
                "{0:g}".format(x) for x in channel.position),
            "" if channel.direction is None else ", ".join(
                "{0:g}".format(x) for x in channel.direction)))
    headers = ["Channel", "Unit", "Kind", "Reference", "In use", "Position",
               "Direction"]
    # Without the columns which are empty
    used = [i for i in range(7) if i == 0 or any(row[i] for row in rows)]
    out.append(_make_table(
        [headers[i] for i in used], [[row[i] for i in used] for row in rows],
        text_columns=range(7)))
    steps = [step for step in recording.steps if step.enabled]
    if steps:
        out.append("<p>Preprocessing, in this order:</p><ol>")
        out += ["<li>{0}</li>".format(_escape(step.describe()))
                for step in steps]
        out.append("</ol><p>After the preprocessing: {0} samples at {1:g} "
                   "Hz.</p>".format(data.shape[1], fs))
    else:
        out.append("<p>No preprocessing.</p>")
    if recording.find_indices("output"):
        # Room for the names of the channels, which are on their own lines
        count = len(recording.find_indices("output"))
        out.append(_make_figure(lambda figure: _figures.draw_time_series(
            figure, recording), (9., max(3.2, 1. + .14*count))))
        if np.isfinite(recording.y).all():
            out.append(_make_figure(
                lambda figure: _figures.draw_singular_values(
                    figure, recording, nperseg=nperseg), (9., 3.2)))
            out.append('<p class="note">Singular values of the power '
                       "spectral density matrix of the outputs after the "
                       "preprocessing.</p>")
    return out


def _find_scenes(project, name):
    """The picked modes on the spatial model, or on the sensor positions"""
    scenes, titles = [], []
    modes, _, sensors = project.find_picked(name)
    for picked in modes:
        try:
            if project.spatial_model is not None:
                scene = Scene.from_model(project.spatial_model)
                scene.set_shape(project.find_sensor_shape(name, picked.name))
            else:
                scene = Scene.from_channels(sensors)
                if scene is None:
                    return [], []
                scene.set_shape(project.find_shape(name, picked.name)[0])
        except ValueError:  # The channels do not fit the model
            return [], []
        scenes.append(scene)
        titles.append("{0}, {1:.3f} Hz".format(picked.name, picked.mode.f))
    return scenes, titles


def _describe_identification(project, item, nperseg, background):
    method = METHODS[item.method]
    out = ["<h3>{0}</h3>".format(_escape(item.name)),
           "<p>{0} of the recording {1}. Model orders: {2}.".format(
               _escape(method.title), _escape(item.recording),
               _escape(item.describe_orders()))]
    parameters = dict(method.defaults, **item.parameters)
    labels = {p.name: p.label for p in method.parameters}
    if parameters:
        out.append(" " + ", ".join("{0}: {1}".format(
            _escape(labels.get(key, key)), _escape(value))
            for key, value in parameters.items()) + ".")
    recording = project.recordings.get(item.recording)
    if recording is not None and item.method != "plscf-frf":
        try:
            references = recording.find_references(item.references)
        except ValueError:
            references = None
        outputs = recording.find_indices("output")
        if references is not None:
            out.append(" References: {0}.".format(_escape(", ".join(
                recording.channels[outputs[i]].name for i in references))))
    out.append("</p>")
    if item.result is None:
        out.append("<p>The identification is not run.</p>")
        return out
    if recording is not None and item.is_outdated(recording):
        out.append('<p class="warning">Warning: the data or the settings '
                   "were changed after the identification was run.</p>")
    tol = item.tolerances
    out.append(
        "<p>A pole is stable when it differs from a pole of the model order "
        "below by less than {0:g} % in frequency, {1:g} % in damping and "
        "{2:g} % in MAC. Run time {3:.1f} s.</p>".format(
            100*tol["f"], 100*tol["xi"], 100*tol["mac"],
            item.result.elapsed))
    out.append(_make_figure(lambda figure: _figures.draw_stabilization(
        figure, item, recording, background, nperseg), (9., 4.6)))
    if not item.picked:
        out.append("<p>No modes are picked.</p>")
        return out
    return out + _describe_modes(project, item.name)


def _describe_modes(project, name):
    """Tables of the modes of an identification or a reference, and figures"""
    out, rows = [], []
    modes = project.find_picked(name)[0]
    item = project.identifications.get(name)
    for picked in modes:
        mode = picked.mode
        xi = [] if item is None else [
            100*x.xi for x in item.find_variation(mode)]
        with np.errstate(divide="ignore", invalid="ignore"):
            rows.append((picked.name, mode.f, 100*mode.xi,
                         format_range(min(xi), max(xi)) if xi else "",
                         100*mode.mpc,
                         np.degrees(find_mean_phase(mode.v)),
                         np.degrees(mode.mpd), picked.order or None))
    headers = ["Mode", "f [Hz]", "ξ [%]", "ξ range [%]", "MPC [%]", "MP [°]",
               "MPD [°]", "Order"]
    formats = ["{0}", "{0:.4f}", "{0:.3f}", "{0}", "{0:.1f}", "{0:z.1f}",
               "{0:.1f}", "{0}"]
    # Modes which are not from one identification have no orders
    used = [i for i in range(len(headers))
            if i not in (3, 7) or any(row[i] for row in rows)]
    out.append(_make_table([headers[i] for i in used],
                           [[row[i] for i in used] for row in rows],
                           [formats[i] for i in used]))
    out.append(
        '<p class="note">f: natural frequency. ξ: damping ratio, '
        + ("with the lowest and highest value of the same mode in the other "
           "model orders. " if 3 in used else "") + "MPC: modal "
        "phase collinearity, 100 % for a real mode shape. MP: mean phase when the "
        "largest component is real. "
        "MPD: mean phase deviation, 0° for a real mode shape.</p>")
    try:
        shapes = [project.find_shape(name, picked.name) for picked in modes]
    except ValueError as error:  # E.g. scaled by a channel it does not have
        out.append('<p class="warning">{0}.</p>'.format(_escape(error)))
        return out
    channels = shapes[0][1]
    is_real = all(np.abs(np.imag(shape)).max() < 5e-5 for shape, _ in shapes)
    rows = [[name] + [shape[i].real if is_real else _format_complex(
        complex(shape[i])) for shape, _ in shapes]
        for i, name in enumerate(channels)]
    out.append("<p>Mode shapes, {0}{1}:</p>".format(_escape(
        _NORMALIZATIONS[project.normalization["method"]].format(
            project.normalization["channel"])),
        "" if is_real else ", as amplitude and phase angle"))
    # A table is not wider than the page
    names = [picked.name for picked in modes]
    width = 7 if is_real else 5
    for start in range(0, len(names), width):
        some = names[start:start + width]
        out.append(_make_table(
            ["Channel"] + some,
            [row[:1] + row[1 + start:1 + start + width] for row in rows],
            ["{0}"] + ["{0:z.4f}" if is_real else "{0}"]*len(some)))
    scenes, titles = _find_scenes(project, name)
    if scenes:
        rows = int(np.ceil(len(scenes)/min(len(scenes), 4)))
        out.append(_make_figure(lambda figure: _figures.draw_scenes(
            figure, scenes, titles), (9., 3.*rows)))
    return out


_NORMALIZATIONS = {
    "max": "scaled such that the largest component is 1",
    "unit": "scaled to the length 1",
    "real": "scaled to the length 1 and rotated to be as real as possible",
    "dof": "scaled such that the component of {0} is 1"}


def _list_recordings(project, recordings):
    """Table of the recordings which are not described"""
    rows = []
    for recording in project.recordings.values():
        if recording.name in recordings:
            continue
        items = [x for x in project.identifications.values()
                 if x.recording == recording.name]
        rows.append((
            recording.name, len(recording.channels), recording.duration,
            recording.fs, ", ".join(x.name for x in items),
            sum(len(x.picked) for x in items)))
    return [
        "<p>The project has {0} recordings, and {1} of them {2} described in "
        "this report. The others are:</p>".format(
            len(project.recordings), len(recordings),
            "is" if len(recordings) == 1 else "are"),
        _make_table(
            ["Recording", "Channels", "Duration [s]", "fs [Hz]",
             "Identifications", "Picked modes"], rows,
            ["{0}", "{0}", "{0:.1f}", "{0:g}", "{0}", "{0}"], (0, 4))]


def _describe_comparisons(project, recordings):
    out = []
    names = [name for name, item in project.identifications.items()
             if item.picked and item.recording in recordings]
    for name in names:
        for reference in project.references:
            try:
                comparison = project.compare(name, reference)
            except ValueError as error:
                out.append('<p class="warning">{0} and {1}: {2}</p>'.format(
                    _escape(name), _escape(reference), _escape(error)))
                continue
            out.append("<h3>{0} and {1}</h3>".format(
                _escape(name), _escape(reference)))
            channels = project.find_picked(name)[1]
            if [(x, x) for x in channels] == [
                    tuple(x) for x in comparison.channels]:
                out.append("<p>Compared at all {0} channels.</p>".format(
                    len(channels)))
            else:
                out.append("<p>Compared at {0} channels: {1}.</p>".format(
                    len(comparison.channels), _escape(", ".join(
                        a if a == b else "{0} = {1}".format(a, b)
                        for a, b in comparison.channels))))
            size = (min(9., 2.5 + .8*comparison.mac.shape[1]),
                    min(7., 1.5 + .5*comparison.mac.shape[0]))
            out.append(_make_figure(lambda figure: _figures.draw_mac(
                figure, comparison, "{0} (rows) and {1} (columns)".format(
                    name, reference)), size))
            out.append(_make_table(
                [x.replace("xi", "ξ").replace("%-points", "%-pt.")
                 for x in HEADERS], comparison.rows,
                ["{0}", "{0:.4f}", "{0}", "{0:.4f}", "{0:+z.2f}", "{0:.3f}",
                 "{0:.3f}", "{0:+z.3f}", "{0:.3f}"], (0, 2)))
    return out


def _describe_tracking(project, has_values=True):
    """The modes with the same names in several identifications"""
    tracking = project.track_modes()
    if len(tracking.names) < 2 or not np.any(
            np.isfinite(tracking.f).sum(axis=1) > 1):
        return []
    names = ", ".join(tracking.names)
    if len(tracking.names) > 10:
        names = "from {0} to {1}, {2} in all".format(
            tracking.names[0], tracking.names[-1], len(tracking.names))
    out = ["<p>The modes with the same names in the identifications "
           "{0}.</p>".format(_escape(names))]
    for quantity in ("Frequency", "Change of frequency", "Damping ratio"):
        out.append(_make_figure(lambda figure: _figures.draw_tracking(
            figure, tracking, quantity), (9., 3.4)))
    headers, rows = tracking.summary
    out.append(_make_table(
        [x.replace("xi", "ξ") for x in headers], rows,
        ["{0}", "{0}", "{0:.4f}", "{0:.4f}", "{0:.4f}", "{0:.3f}",
         "{0:.3f}"]))
    if not has_values:
        return out
    headers, rows = tracking.table
    out.append(_make_table(
        [x.replace("xi", "ξ") for x in headers],
        [row[:4] + (None if np.isnan(row[4]) else row[4],) for row in rows],
        ["{0}", "{0}", "{0:.4f}", "{0:.3f}", "{0:.3f}"], (0, 1)))
    return out


def make_report(project, title=None, nperseg=2048,
                background="Singular values", recordings=None,
                on_progress=None):
    """Report of the project as HTML

    Arguments
    ---------
    project : Project
    title : Optional[str]
        By default the name of the project file
    nperseg : int
        Length of the segments of the spectra
    background : str
        What is drawn behind the stabilization diagrams: "Singular values",
        "PSD (trace)", "Picked modes and PSD" or "None"
    recordings : Optional[list[str]]
        Names of the recordings which are described, with their
        identifications. The others are only listed. By default all.
    on_progress : Optional[function]
        Called with a number from 0 to 1 and what is being written. The
        report is stopped by an exception.

    Returns
    -------
    str
        The data, preprocessing, identifications, picked modes with mode
        shapes, comparisons, and the modes which are followed through
        several identifications, with the figures inside.
    """
    if recordings is None:
        recordings = list(project.recordings)
    for name in recordings:
        if name not in project.recordings:
            raise ValueError("There is no recording {0!r}".format(name))
    is_complete = set(recordings) == set(project.recordings)
    # An identification is kept when its recording is removed
    items = [x for x in project.identifications.values()
             if is_complete or x.recording in recordings]
    steps = len(set(recordings)) + len(items) + 1
    done = 0

    def report_progress(text):
        nonlocal done
        if on_progress is not None:
            on_progress(done/steps, text)
        done += 1

    if title is None:
        title = "System identification"
        if project.path:
            title = os.path.splitext(os.path.basename(project.path))[0]
    out = [
        "<!DOCTYPE html>", '<html lang="en">', "<head>",
        '<meta charset="utf-8">',
        "<title>{0}</title>".format(_escape(title)),
        "<style>{0}</style>".format(_STYLE), "</head>", "<body>",
        "<h1>{0}</h1>".format(_escape(title)),
        '<p class="meta">Written {0} by strid {1}{2}.</p>'.format(
            time.strftime("%Y-%m-%d %H:%M"), _escape(strid.__version__),
            "" if not project.path else ", from the project file {0}".format(
                _escape(os.path.basename(project.path))))]
    out.append("<h2>Data</h2>")
    if not project.recordings:
        out.append("<p>There are no recordings.</p>")
    for recording in project.recordings.values():
        if recording.name in recordings:
            report_progress(recording.name)
            out += _describe_recording(project, recording, nperseg)
    if not is_complete:
        out += _list_recordings(project, set(recordings))
    out.append("<h2>Identification</h2>")
    if not project.identifications:
        out.append("<p>There are no identifications.</p>")
    for item in items:
        report_progress(item.name)
        out += _describe_identification(project, item, nperseg, background)
    report_progress("the comparisons")
    merged = [x for x in project.references.values() if x.parts]
    if merged:
        out.append("<h2>Merged modes</h2>")
    for reference in merged:
        out.append("<h3>{0}</h3><p>Merged from {1}, with {2} channels. The "
                   "frequency and the damping ratio are the mean "
                   "values.</p>".format(
                       _escape(reference.name),
                       _escape(", ".join(reference.parts)),
                       len(reference.channels)))
        if project.is_outdated(reference.name):
            out.append('<p class="warning">Warning: the picked modes were '
                       'changed after they were merged.</p>')
        else:
            out += ['<p class="warning">Warning: {0}.</p>'.format(_escape(x))
                    for x in project.check_merge(reference.parts)]
        out += _describe_modes(project, reference.name)
    comparisons = _describe_comparisons(
        project, [x.recording for x in items])
    if comparisons:
        out.append("<h2>Comparison</h2>")
        out += comparisons
    tracking = _describe_tracking(project, is_complete)
    if tracking:
        out.append("<h2>Modes from recording to recording</h2>")
        out += tracking
    out += ["</body>", "</html>"]
    return "\n".join(out) + "\n"


def save_report(project, path, **options):
    """Save the report of the project, see `make_report`

    The report is written as PDF if the name of the file ends with ".pdf",
    which needs the packages of the user interface, and else as HTML.
    """
    text = make_report(project, **options)
    if options.get("on_progress") is not None:
        options["on_progress"](1., os.path.basename(path))
    if path.lower().endswith(".pdf"):
        try:
            from ._pdf import save_pdf
        except ImportError:
            raise ValueError(
                "A report as PDF needs the packages of the user interface, "
                'install them by pip install "strid[gui]", or save the '
                "report as HTML") from None
        save_pdf(text, path)
    else:
        with open(path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(text)
    return text
