"""Trusted in-chroot worker.  This file is never imported by the evaluator."""

import sys


VLEN = 8
SCRATCH_SIZE = 1536
SLOT_LIMITS = {
    "alu": 12,
    "valu": 6,
    "load": 2,
    "store": 2,
    "flow": 1,
    "debug": 64,
}
HASH_STAGES = (
    ("+", 0x7ED55D16, "+", "<<", 12),
    ("^", 0xC761C23C, "^", ">>", 19),
    ("+", 0x165667B1, "+", "<<", 5),
    ("+", 0xD3A2646C, "^", "<<", 9),
    ("+", 0xFD7046C5, "+", "<<", 3),
    ("^", 0xB55A4F09, "^", ">>", 16),
)

MAX_INSTRUCTIONS = 200_000
MAX_ATOMS = 4_000_000


class _DefaultDict(dict):
    """The small subset of collections.defaultdict useful to builders."""

    def __init__(self, factory=None, *args, **kwargs):
        dict.__init__(self, *args, **kwargs)
        self.default_factory = factory

    def __missing__(self, key):
        if self.default_factory is None:
            raise KeyError(key)
        value = self.default_factory()
        self[key] = value
        return value


class _DebugInfo:
    def __init__(self, scratch_map):
        self.scratch_map = scratch_map


def _strip_debug_metadata(program):
    """Match the official submission simulator while keeping debug out of JSON.

    Debug-only bundles are retained as empty zero-cycle no-ops so absolute and
    relative program counters keep exactly the same meaning.
    """
    if type(program) is not list or not program or len(program) > MAX_INSTRUCTIONS:
        raise ValueError("invalid raw program container")
    allowed = {"alu", "valu", "load", "store", "flow", "debug"}
    result = []
    for bundle in program:
        if type(bundle) is not dict or not bundle or len(bundle) > len(allowed):
            raise ValueError("invalid raw bundle")
        if any(type(engine) is not str or engine not in allowed for engine in bundle):
            raise ValueError("invalid raw engine")
        if "debug" in bundle:
            debug_slots = bundle["debug"]
            if type(debug_slots) not in (list, tuple) or len(debug_slots) > 64:
                raise ValueError("invalid debug metadata")
        result.append(
            {engine: slots for engine, slots in bundle.items() if engine != "debug"}
        )
    return result


def _coarse_check(program):
    if type(program) is not list or not program or len(program) > MAX_INSTRUCTIONS:
        raise ValueError("invalid program container")
    atoms = 0
    engines = {"alu", "valu", "load", "store", "flow"}
    for bundle in program:
        if type(bundle) is not dict or len(bundle) > 5:
            raise ValueError("invalid bundle")
        if not bundle:
            continue
        for engine, slots in bundle.items():
            if type(engine) is not str or engine not in engines:
                raise ValueError("invalid engine")
            if type(slots) not in (list, tuple) or len(slots) > 64:
                raise ValueError("invalid slots")
            for slot in slots:
                if type(slot) not in (list, tuple) or not slot or len(slot) > 8:
                    raise ValueError("invalid slot")
                for value in slot:
                    atoms += 1
                    if atoms > MAX_ATOMS:
                        raise ValueError("program too large")
                    if type(value) is int:
                        if value.bit_length() > 64:
                            raise ValueError("integer too large")
                    elif type(value) is str:
                        if len(value) > 32:
                            raise ValueError("string too large")
                    else:
                        raise ValueError("invalid atom")


def _json_string(value):
    out = ['"']
    for ch in value:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif 0x20 <= code <= 0x7E:
            out.append(ch)
        else:
            out.append("\\u%04x" % code)
    out.append('"')
    return "".join(out)


def _encode(value):
    kind = type(value)
    if kind is int:
        return str(value)
    if kind is str:
        return _json_string(value)
    if kind in (list, tuple):
        return "[" + ",".join(_encode(item) for item in value) + "]"
    if kind is dict:
        return "{" + ",".join(
            _json_string(key) + ":" + _encode(item)
            for key, item in value.items()
        ) + "}"
    raise ValueError("not JSON encodable")


def _main():
    if len(sys.argv) != 2:
        raise ValueError("invalid worker arguments")
    with open(sys.argv[1], "r", encoding="utf-8") as source_file:
        source = source_file.read()

    safe_builtins = {
        "__build_class__": __build_class__,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "filter": filter,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "range": range,
        "reversed": reversed,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
    }
    namespace = {
        "__builtins__": safe_builtins,
        "__name__": "candidate_kernel",
        "DebugInfo": _DebugInfo,
        "defaultdict": _DefaultDict,
        "HASH_STAGES": HASH_STAGES,
        "SCRATCH_SIZE": SCRATCH_SIZE,
        "SLOT_LIMITS": SLOT_LIMITS,
        "VLEN": VLEN,
        "N_CORES": 1,
    }
    exec(compile(source, "<candidate KernelBuilder>", "exec"), namespace, namespace)
    builder_type = namespace.get("KernelBuilder")
    if type(builder_type) is not type:
        raise ValueError("KernelBuilder was not defined")
    builder = builder_type()
    builder.build_kernel(10, 2047, 256, 16)
    program = _strip_debug_metadata(builder.instrs)
    _coarse_check(program)
    # The candidate has no output primitive.  Only this trusted code writes.
    sys.stdout.write(_encode(program))
    sys.stdout.write("\n")
    sys.stdout.flush()


try:
    _main()
except BaseException:
    # Candidate-controlled exception text is intentionally not exposed.
    raise SystemExit(120)
