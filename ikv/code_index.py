"""Structural index of a code context: functions, methods and classes with their character spans, per file.

The repository context is the concatenation of files (each preceded by a '# file: <path>' line); a symbol's span is
mapped to global character offsets, so `pages.Layout.char_span_to_pages` turns a symbol into KV pages exactly as
a text index's source spans do for prose. Languages via tree-sitter grammars.
"""
import importlib
from dataclasses import dataclass

from tree_sitter import Language, Parser

GRAMMARS = {
    "python": ("tree_sitter_python", "language", ["function_definition", "class_definition"]),
    "java": ("tree_sitter_java", "language", ["method_declaration", "constructor_declaration", "class_declaration", "interface_declaration"]),
    "typescript": ("tree_sitter_typescript", "language_typescript", ["function_declaration", "method_definition", "class_declaration", "arrow_function"]),
    "javascript": ("tree_sitter_javascript", "language", ["function_declaration", "method_definition", "class_declaration", "arrow_function"]),
    "rust": ("tree_sitter_rust", "language", ["function_item", "impl_item", "struct_item", "enum_item", "trait_item"]),
    "go": ("tree_sitter_go", "language", ["function_declaration", "method_declaration", "type_declaration"]),
    "cpp": ("tree_sitter_cpp", "language", ["function_definition", "class_specifier", "struct_specifier"]),
}
EXT = {".py": "python", ".java": "java", ".ts": "typescript", ".tsx": "typescript", ".js": "javascript", ".rs": "rust",
       ".go": "go", ".cpp": "cpp", ".cc": "cpp", ".h": "cpp", ".hpp": "cpp", ".c": "cpp"}
_parsers = {}


def parser_for(lang):
    if lang not in _parsers:
        mod_name, fn, _ = GRAMMARS[lang]
        mod = importlib.import_module(mod_name)
        _parsers[lang] = Parser(Language(getattr(mod, fn)()))
    return _parsers[lang]


@dataclass
class Symbol:
    path: str
    kind: str
    name: str
    start: int      # global char offsets in the concatenated context
    end: int
    text: str


def _name_of(node, src):
    for child in node.children:
        if child.type in ("identifier", "name", "property_identifier", "type_identifier", "field_identifier"):
            return src[child.start_byte:child.end_byte].decode("utf-8", "replace")
    n = node.child_by_field_name("name")
    return src[n.start_byte:n.end_byte].decode("utf-8", "replace") if n is not None else ""


def symbols_in_file(text, lang, path="", base=0):
    """Symbols of one file; offsets are char offsets into `text` plus `base` (text must be the exact file text)."""
    src = text.encode("utf-8")
    tree = parser_for(lang).parse(src)
    kinds = set(GRAMMARS[lang][2])
    out = []
    # byte -> char offset map (files are mostly ASCII; build lazily when needed)
    ascii_only = len(src) == len(text)
    def to_char(b):
        return b if ascii_only else len(src[:b].decode("utf-8", "replace"))
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in kinds:
            out.append(Symbol(path, node.type, _name_of(node, src), base + to_char(node.start_byte), base + to_char(node.end_byte),
                              src[node.start_byte:node.end_byte].decode("utf-8", "replace")))
        stack.extend(node.children)
    out.sort(key=lambda s: s.start)
    return out


def build_context(files, lang=None):
    """files: list of (path, text). Returns (context_text, [(path, start, end)], symbols)."""
    parts, spans, symbols, pos = [], [], [], 0
    for path, text in files:
        header = f"# file: {path}\n"
        parts.append(header); pos += len(header)
        lg = lang or EXT.get("." + path.rsplit(".", 1)[-1], None)
        if lg in GRAMMARS:
            try:
                symbols.extend(symbols_in_file(text, lg, path, pos))
            except Exception as e:   # grammar hiccups: keep going, the file is still in the context
                print(f"  [code_index] {path}: {e}")
        spans.append((path, pos, pos + len(text)))
        parts.append(text + "\n\n"); pos += len(text) + 2
    return "".join(parts), spans, symbols
