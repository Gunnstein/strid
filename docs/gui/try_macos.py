"""Run the tests with the windows of macOS, this is temporary"""
import os
import sys
import threading
import time
import traceback
import unittest

LIMIT = 420
main = threading.main_thread().ident
times, problems = [], []
current = ["-"]


def finish():
    lines = ["{0:.1f} {1}".format(*x) for x in sorted(times)[::-1][:8]]
    text = "\n".join(
        ["{0} tests, {1} problems, in {2}".format(
            len(times), len(problems), current[0])] + lines
        + [x[-900:] for x in problems])
    os.write(1, ("\n" + text[:3300] + "\n").encode())


def watch():
    time.sleep(LIMIT)
    stack = traceback.extract_stack(sys._current_frames()[main])
    problems.insert(0, "STOPPED " + " < ".join("{0}:{1}".format(
        os.path.basename(f.filename), f.lineno)
        for f in reversed(stack[-25:]) if "unittest" not in f.filename))
    finish()
    os._exit(1)


class Result(unittest.TextTestResult):
    def startTest(self, test):
        current[0] = test.id()[27:]
        self.start = time.perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        times.append((time.perf_counter() - self.start, test.id()[27:]))
        super().stopTest(test)

    def add(self, test, err):
        frames = [x for x in traceback.extract_tb(err[2])
                  if "strid" in x.filename]
        problems.append("{0} {1}: {2} [{3}]".format(
            test.id()[27:], err[0].__name__, str(err[1])[:300], " < ".join(
                "{0}:{1}".format(os.path.basename(x.filename), x.lineno)
                for x in frames[::-1])))

    def addError(self, test, err):
        self.add(test, err)
        super().addError(test, err)

    def addFailure(self, test, err):
        self.add(test, err)
        super().addFailure(test, err)


threading.Thread(target=watch, daemon=True).start()
unittest.main("strid.tests.test_gui_window", argv=["x"], exit=False,
              testRunner=unittest.TextTestRunner(resultclass=Result))
finish()
sys.stdout.flush()
os._exit(bool(problems))
