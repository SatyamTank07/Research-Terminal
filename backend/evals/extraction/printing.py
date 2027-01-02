"""Plain-text tables and legends shared by the extraction eval printouts."""

from typing import List

WHERE_LEGEND = (
    "where (FAILs only): IN TABLE = a stored table row prints the SEC value, extraction misread it;\n"
    "  IN TEXT ONLY = only note text prints it; NOT STORED = no stored chunk does (ingestion, or never printed)."
)


def print_table(header: List[str], rows: List[List[str]]) -> None:
    """Rows under a header; a one-cell row is a group title. The first column is left-aligned, the last too,
    the ones in between (numbers) right-aligned."""
    table = [header] + [row for row in rows if len(row) > 1]
    widths = [max(len(row[i]) for row in table) for i in range(len(header))]

    def line(row: List[str]) -> str:
        cells = [row[0].ljust(widths[0])] + [cell.rjust(width) for cell, width in zip(row[1:-1], widths[1:-1])]
        return "  ".join(cells + [row[-1]])

    print(line(header))
    for row in rows:
        print(row[0] if len(row) == 1 else line(row))
