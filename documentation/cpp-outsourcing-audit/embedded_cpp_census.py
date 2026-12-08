#!/usr/bin/env python3
"""!

Census of the C++ which Python files embed in string literals

Usage: python3 embedded_cpp_census.py file1.py file2.py ...

Prints one line per file which holds C++, sorted by the number of
embedded C++ lines (largest last), in the format

    <C++ lines> <C++ strings> <file>

A string literal counts as C++ if it spans at least two lines and contains
at least one of the characters or tokens typical of C++ (;, {, }, ::, #include).
Docstrings are not filtered: a docstring which quotes C++ is counted, too.
Read each hotspot before judging it.

Part of the skill peano:cpp-outsourcing-audit
(documentation/cpp-outsourcing-audit/SKILL.md).
"""

import ast
import sys

CPP_MARKERS = (";", "{", "}", "::", "#include")


def is_cpp(text):
    """!

    Decide whether a string literal holds C++

    @param text: str
      Content of the string literal. Placeholders of f-strings are given as {}.

    """
    return text.count("\n") >= 1 and any(marker in text for marker in CPP_MARKERS)


def census(file_name):
    """!

    Count the embedded C++ of one Python file

    An f-string counts as one string: its literal parts are joined, with {}
    for each placeholder, and the parts are not counted again on their own.
    Without this, every chunk between two placeholders would count as a
    string of its own, and template-heavy files would look worse than they
    are. Files with a byte order mark are read, too.

    @param file_name: str
      Path of the Python file.

    @return Tuple of the number of non-empty C++ lines and of C++ strings.

    """
    with open(file_name, encoding="utf-8-sig") as file:
        tree = ast.parse(file.read(), filename=file_name)
    lines = 0
    strings = 0
    parts_of_f_strings = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            parts_of_f_strings.update(id(value) for value in node.values)
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            text = "".join(
                value.value if isinstance(value, ast.Constant) else "{}"
                for value in node.values
            )
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in parts_of_f_strings
        ):
            text = node.value
        else:
            continue
        if is_cpp(text):
            lines += len([line for line in text.splitlines() if line.strip()])
            strings += 1
    return lines, strings


def main(file_names):
    """!

    Print the census of all files, largest last

    @param file_names: list of str
      Python files to analyse. Files which do not parse are reported on
      stderr and skipped.

    """
    results = []
    for file_name in file_names:
        try:
            lines, strings = census(file_name)
        except (SyntaxError, UnicodeDecodeError, OSError) as error:
            print(f"skip {file_name}: {error}", file=sys.stderr)
            continue
        if lines > 0:
            results.append((lines, strings, file_name))
    for lines, strings, file_name in sorted(results):
        print(f"{lines:6d} {strings:3d} {file_name}")


if __name__ == "__main__":
    main(sys.argv[1:])
