"""CSV formats: semicolons and decimal commas, lines before the header, a
row of units, a byte-order mark, another encoding, no header.

Run: uv run python examples/l1/04_csv_formats.py
"""

import tempfile
from pathlib import Path

import seriessource as ss

with tempfile.TemporaryDirectory() as folder:
    folder = Path(folder)

    # A European export: a BOM, two comment lines, ';' and ',' decimals, a units row.
    eu = folder / "export.csv"
    eu.write_text("\ufeff# Rig 2\n# 18.12.2026\nZeit;Kraft\ns;N\n0,0;1,25\n0,5;2,5\n", encoding="utf-8")
    fmt = ss.CsvFormat(delimiter=";", decimal=",", skip_lines=2, skip_after_header=1)
    with ss.CsvColumn(eu, "Kraft", format=fmt).open("double") as force:
        print("Kraft:", force.read_range(0, 2))

    # Latin-1 text.
    latin = folder / "names.csv"
    latin.write_bytes("name\nCafé\nNaïve\n".encode("latin-1"))
    with ss.CsvColumn(latin, "name", format=ss.CsvFormat(encoding="latin-1")).open() as names:
        print("names:", list(names.read_strings(0, 2)))

    # No header: name a column by its number from 0.
    bare = folder / "bare.csv"
    bare.write_text("1,a\n2,b\n")
    with ss.CsvColumn(bare, column_number=0, format=ss.CsvFormat(header=False)).open("integer") as first:
        print("column 0:", first.read_range(0, 2))

    # "NA" as the missing-value text (a quoted "NA" is still text).
    na = folder / "na.csv"
    na.write_text('x\n1.5\nNA\n2.5\n')
    with ss.CsvColumn(na, "x", format=ss.CsvFormat(missing="NA")).open("double") as x:
        print("with NA:", x.read_range(0, 3))
