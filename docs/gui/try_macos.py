"""Find why a test stops with the windows of macOS, this is temporary"""
import faulthandler
import io
import os
import sys
import threading
import time
import traceback
import unittest

main = threading.main_thread().ident
from strid.gui import _jobs

lists = []
old = _jobs.JobList.__init__


def init(self, *args):
    old(self, *args)
    lists.append(self)


_jobs.JobList.__init__ = init


def show():
    time.sleep(45)
    out = []
    for _ in range(3):
        for x in lists:
            out.append("JOBS {0} waiting {1}".format(
                [(j.name, j.status, j.progress, j.isRunning(), j.isFinished())
                 for j in list(x._rows)], len(x._waiting)))
        stack = traceback.extract_stack(sys._current_frames()[main])
        out.append(" < ".join("{0}:{1}".format(
            os.path.basename(f.filename), f.lineno)
            for f in reversed(stack[-9:])))
        time.sleep(4)
    os.write(1, ("\n" + "\n".join(out)[-3200:] + "\n").encode())
    os._exit(1)


threading.Thread(target=show, daemon=True).start()
unittest.main("strid.tests.test_gui_window", argv=["x", "-k", "many_jobs"])
