"""Find kubectl commands in the ```bash blocks of a Markdown answer.

The parser covers the kubectl forms an operations answer uses (get, describe, patch,
delete, label, cordon and similar). It does not try to be a full kubectl grammar:
a verb it does not know is treated as cluster-changing, so a mistake errs on the side
of asking for a read-only check.
"""

import re
import shlex
from dataclasses import dataclass

_BASH_BLOCK = re.compile(
    r"^[ \t]*```(?:bash|sh|shell)[ \t]*\n(?P<body>.*?)^[ \t]*```", re.MULTILINE | re.DOTALL
)
_SEPARATORS = frozenset({"|", "||", "&&", ";", "&"})
_FLAGS_WITH_VALUE = frozenset({
    "-n", "--namespace", "-o", "--output", "-p", "--patch", "--type", "-l", "--selector",
    "-f", "--filename", "--context", "--cluster", "--kubeconfig", "-c", "--container",
    "--field-selector", "--sort-by", "--for", "--timeout", "--replicas", "-L",
    "--label-columns",
})  # fmt: skip
_READ_ONLY_VERBS = frozenset({
    "get", "describe", "logs", "top", "explain", "api-resources", "api-versions", "auth",
    "version", "cluster-info", "events", "wait", "diff",
})  # fmt: skip
# Verbs whose first argument is a kind (`get workload eval-e`) or `kind/name`.
_KIND_VERBS = frozenset({
    "get", "describe", "patch", "delete", "label", "annotate", "edit", "scale", "wait",
})  # fmt: skip
# Verbs whose arguments are names (`cordon gpu-spot-3`).
_NAME_VERBS = frozenset({"cordon", "uncordon", "drain", "logs"})


@dataclass(frozen=True, slots=True)
class KubectlCommand:
    """One kubectl invocation and the resource names it refers to."""

    text: str
    verb: str
    names: tuple[str, ...]
    namespace: str | None

    @property
    def read_only(self) -> bool:
        return self.verb in _READ_ONLY_VERBS

    @property
    def referenced(self) -> tuple[str, ...]:
        """Every name the command depends on: resource names, then the namespace."""
        return self.names + ((self.namespace,) if self.namespace else ())


def bash_blocks(markdown: str) -> list[str]:
    """Return the body of every ```bash, ```sh or ```shell block, in order."""
    return [match.group("body") for match in _BASH_BLOCK.finditer(markdown)]


def kubectl_commands(markdown: str) -> list[KubectlCommand]:
    """Return every kubectl command in the answer's shell blocks, in order.

    Raises ValueError when a shell line cannot be split (for example, unbalanced quotes).
    """
    commands = []
    for block in bash_blocks(markdown):
        for line in block.replace("\\\n", " ").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
            lexer.whitespace_split = True
            lexer.commenters = "#"
            try:
                tokens = list(lexer)
            except ValueError as err:
                raise ValueError(f"cannot parse shell line {line!r}: {err}") from err
            for segment in _segments(tokens):
                if segment and segment[0] == "kubectl":
                    commands.append(_parse(line, segment[1:]))
    return commands


def _segments(tokens: list[str]) -> list[list[str]]:
    segments: list[list[str]] = [[]]
    for token in tokens:
        if token in _SEPARATORS:
            segments.append([])
        else:
            segments[-1].append(token)
    return segments


def _parse(text: str, args: list[str]) -> KubectlCommand:
    positionals: list[str] = []
    namespace = None
    index = 0
    while index < len(args):
        arg = args[index]
        if arg in ("-n", "--namespace") and index + 1 < len(args):
            namespace = args[index + 1]
            index += 2
            continue
        if arg.startswith("--namespace="):
            namespace = arg.removeprefix("--namespace=")
        elif arg in _FLAGS_WITH_VALUE:
            index += 1
        elif not arg.startswith("-"):
            positionals.append(arg)
        index += 1

    verb = positionals[0] if positionals else ""
    rest = positionals[1:]
    names: list[str] = []
    if verb in _KIND_VERBS and rest:
        names = [p.split("/", 1)[1] for p in rest if "/" in p] if "/" in rest[0] else rest[1:]
    elif verb in _NAME_VERBS:
        names = [p.split("/", 1)[-1] for p in rest]
    # label and annotate take key=value and key- arguments after the names.
    names = [n for n in names if "=" not in n and not n.endswith("-")]
    return KubectlCommand(text=text, verb=verb, names=tuple(names), namespace=namespace)
