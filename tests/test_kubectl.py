import pytest

from agent_evals.kubectl import bash_blocks, kubectl_commands


def fenced(body: str, lang: str = "bash", indent: str = "") -> str:
    lines = ["```" + lang, *body.splitlines(), "```"]
    return "\n".join(indent + line for line in lines) + "\n"


def test_bash_blocks_finds_indented_shell_blocks_only() -> None:
    markdown = (
        "Intro\n"
        + fenced("kubectl get nodes")
        + fenced("echo not shell", lang="text")
        + "1. Step\n\n"
        + fenced("kubectl get pods", lang="sh", indent="   ")
    )

    assert bash_blocks(markdown) == ["kubectl get nodes\n", "   kubectl get pods\n"]


@pytest.mark.parametrize(
    ("line", "verb", "names", "namespace"),
    [
        ("kubectl get nodes -o wide", "get", (), None),
        ("kubectl get clusterqueue gpu-training -o yaml", "get", ("gpu-training",), None),
        (
            "kubectl describe workload rl-sweep-1 -n team-research",
            "describe",
            ("rl-sweep-1",),
            "team-research",
        ),
        ("kubectl get workload/eval-e --namespace=team-ml", "get", ("eval-e",), "team-ml"),
        (
            "kubectl patch workload eval-e -n team-ml --type=merge "
            '-p \'{"spec":{"active":false}}\'',
            "patch",
            ("eval-e",),
            "team-ml",
        ),
        ("kubectl label node gpu-spot-3 maintenance=true", "label", ("gpu-spot-3",), None),
        ("kubectl cordon gpu-spot-3", "cordon", ("gpu-spot-3",), None),
        ("kubectl -n team-ml delete pod/a pod/b", "delete", ("a", "b"), "team-ml"),
    ],
)
def test_kubectl_commands_extracts_verb_names_and_namespace(
    line: str, verb: str, names: tuple[str, ...], namespace: str | None
) -> None:
    [command] = kubectl_commands(fenced(line))

    assert (command.verb, command.names, command.namespace) == (verb, names, namespace)


def test_kubectl_commands_handles_pipes_continuations_and_comments() -> None:
    body = (
        "# check first\n"
        "kubectl get pods -n team-ml | grep eval-e\n"
        "kubectl describe workload \\\n  rl-sweep-1 -n team-research  # why pending\n"
        "echo done && kubectl top nodes\n"
    )

    commands = kubectl_commands(fenced(body))

    assert [c.verb for c in commands] == ["get", "describe", "top"]
    assert commands[1].names == ("rl-sweep-1",)


def test_unknown_verbs_count_as_cluster_changing() -> None:
    [read, change] = kubectl_commands(fenced("kubectl get nodes\nkubectl rollout restart x"))

    assert read.read_only
    assert not change.read_only


def test_unbalanced_quotes_raise() -> None:
    with pytest.raises(ValueError, match="cannot parse"):
        kubectl_commands(fenced("kubectl patch x -p '{"))
