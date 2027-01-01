# -*- coding: utf-8 -*-
"""Tables which are saved as CSV or Excel files, without Qt"""
import csv
import math
import numbers

__all__ = ["TABLE_FILTERS", "write_table"]

TABLE_FILTERS = "CSV (*.csv);;Excel (*.xlsx)"
_MAX_ROWS = 1048576  # Of a sheet in Excel
_MAX_CELLS = 2000000  # More takes minutes to write


def format_range(low, high):
    """Text with the lowest and highest value, empty without values"""
    return "" if low is None else "{0:.2f}\u2013{1:.2f}".format(low, high)


def write_table(path, headers, rows):
    """Write a table to a file

    Arguments
    ---------
    path : str
        The file is an Excel workbook if it ends with ".xlsx", and else CSV
        with comma between the columns and a decimal point. The numbers of a
        workbook are shown with the decimal mark of the computer.
    headers : list[str]
    rows : list
        Rows with texts and numbers
    """
    if path.lower().endswith(".xlsx"):
        return _write_excel(path, headers, rows)
    with open(path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_excel(path, headers, rows):
    rows = list(rows)
    if len(rows) >= _MAX_ROWS or len(rows)*len(headers) > _MAX_CELLS:
        raise ValueError(
            "the table has {0} rows and {1} columns, which is too much for "
            "Excel. Save it as CSV".format(len(rows), len(headers)))
    try:
        import openpyxl
        from openpyxl.cell import WriteOnlyCell
        from openpyxl.styles import Font
        from openpyxl.utils import get_column_letter
    except ImportError:
        raise ValueError("Excel files need the package openpyxl: "
                         "pip install openpyxl") from None
    book = openpyxl.Workbook(write_only=True)
    sheet = book.create_sheet("Table")

    def make_cell(value):
        if value is None:
            return None
        if isinstance(value, numbers.Integral):
            return int(value)
        if isinstance(value, numbers.Real):
            # There are no infinite or missing numbers in a workbook
            return float(value) if math.isfinite(value) else None
        cell = WriteOnlyCell(sheet, openpyxl.cell.cell.
                             ILLEGAL_CHARACTERS_RE.sub("", str(value)))
        cell.data_type = "s"  # Also a name like "=A1", which is no formula
        return cell
    for column, header in enumerate(headers):
        texts = [str(header)] + [str(row[column]) for row in rows[:200]
                                 if isinstance(row[column], str)]
        sheet.column_dimensions[get_column_letter(column + 1)].width = min(
            max(max(map(len, texts)) + 3, 11), 60)
    sheet.freeze_panes = "A2"
    names = [make_cell(str(header)) for header in headers]
    for cell in names:
        cell.font = Font(bold=True)
    # The file is opened first, which fails if another program uses it
    with open(path, "wb") as fp:
        sheet.append(names)
        for row in rows:
            sheet.append([make_cell(value) for value in row])
        book.save(fp)
