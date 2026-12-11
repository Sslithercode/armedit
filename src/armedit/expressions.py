"""Safe arithmetic expressions over named quantities (task variables, INPUTS names), e.g. "c_rot-q_rot".

Grammar (parsed with `ast`, walked with an explicit whitelist; never eval/exec):

    expr := expr ("+" | "-" | "*" | "/") expr | "-" expr | "(" expr ")" | NUMBER | NAME

NAME must be one of the given names. Anything else (calls, attributes, subscripts, comparisons, other operators,
strings, unknown names) raises ValueError naming the offending part.
"""

import ast
import difflib
import operator

import numpy as np

MAX_LEN = 1000          # characters: a keep-fixed expression is a short formula

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _part(text, node):
    seg = ast.get_source_segment(text, node)
    return seg if seg is not None else type(node).__name__


def _check(text, node, known):
    if isinstance(node, ast.Expression):
        return _check(text, node.body, known)
    if isinstance(node, ast.BinOp):
        if type(node.op) not in _BINOPS:
            raise ValueError(f"expression {text!r}: operator in {_part(text, node)!r} is not allowed (only + - * /)")
        _check(text, node.left, known)
        _check(text, node.right, known)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ast.USub):
            raise ValueError(f"expression {text!r}: {_part(text, node)!r} is not allowed (only unary minus)")
        _check(text, node.operand, known)
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"expression {text!r}: {_part(text, node)!r} is not a number")
        return
    if isinstance(node, ast.Name):
        if node.id not in known:
            close = difflib.get_close_matches(node.id, list(known), n=5, cutoff=0.6)
            hint = (f"closest known names: {close}" if close else
                    f"known names: {sorted(known)}" if len(known) <= 60 else
                    "known names: the task's variables and inputs")
            raise ValueError(f"expression {text!r}: unknown name {node.id!r} ({hint})")
        return
    raise ValueError(f"expression {text!r}: {_part(text, node)!r} is not allowed "
                     f"({type(node).__name__}; only names, numbers, + - * /, unary minus, parentheses)")


def _eval(node, vals):
    if isinstance(node, ast.Expression):
        return _eval(node.body, vals)
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_eval(node.left, vals), _eval(node.right, vals))
    if isinstance(node, ast.UnaryOp):
        return -_eval(node.operand, vals)
    if isinstance(node, ast.Constant):
        return float(node.value)
    return vals(node.id)


def compile_expr(text, names):
    """`text` -> a function of an observation array (states x inputs) returning one float per state.
    `names`: a list of observation column names (name -> obs[:, i]), or a dict name -> function of obs (e.g. the
    task's variables' functions, with INPUTS columns added). Raises ValueError for anything outside the grammar."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"expression {text!r}: empty")
    if len(text) > MAX_LEN:
        raise ValueError(f"expression {text[:40]!r}...: longer than {MAX_LEN} characters")
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as ex:
        raise ValueError(f"expression {text!r}: not valid arithmetic ({ex.msg})") from None
    except (RecursionError, MemoryError):
        raise ValueError(f"expression {text[:40]!r}...: nested too deeply") from None
    if isinstance(names, dict):
        fns = dict(names)
    else:
        fns = {n: (lambda o, i=i: np.asarray(o, float)[:, i]) for i, n in enumerate(names)}
    try:
        _check(text.strip(), tree, fns)
    except RecursionError:
        raise ValueError(f"expression {text[:40]!r}...: nested too deeply") from None

    def f(obs):
        cache = {}

        def vals(n):
            if n not in cache:
                cache[n] = np.asarray(fns[n](obs), float)
            return cache[n]
        out = _eval(tree, vals)
        return np.broadcast_to(np.asarray(out, float), (len(obs),)).copy()
    return f


def quantities(variables, inputs=None):
    """The name -> function-of-obs table expressions read: INPUTS columns, then task variables (a variable wins
    over an input of the same name, as plain keep-fixed names always meant the variable)."""
    out = {n: (lambda o, i=i: np.asarray(o, float)[:, i]) for i, n in enumerate(inputs or [])}
    out.update({k: v[0] for k, v in variables.items()})
    return out
