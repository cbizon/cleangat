"""The ASHE manifests have to agree with the CLIs they invoke.

A job whose arguments don't parse fails seven seconds in, after a pull, a
volume attach and a Kueue admission, and `oc create --dry-run=server` accepts
it regardless. `--fanouts=15` followed by two more list items cost one such
round trip: argparse takes only the value after the `=` and treats the rest as
stray positionals.
"""

import argparse
from pathlib import Path

import pytest
import yaml

from cleangat import replace, score, train

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "k8s" / "ashe"


def job_manifests():
    for path in sorted(MANIFEST_DIR.glob("*.yml")):
        document = yaml.safe_load(path.read_text())
        if document["kind"] == "Job":
            yield path.name, document


def command_parts(document):
    command = document["spec"]["template"]["spec"]["containers"][0]["command"]
    assert command[:3] == ["python", "-u", "-m"], command[:3]
    return command[3], command[4:]


@pytest.mark.parametrize("name,document", list(job_manifests()), ids=lambda value: value if isinstance(value, str) else "")
def test_job_arguments_parse(name, document):
    module, argv = command_parts(document)
    if module == "cleangat.train":
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        args = parser.parse_args(argv)
        assert len(args.fanouts) == args.layers, f"{name}: {args.layers} layers but fanouts {args.fanouts}"
        assert args.inputs_dir.is_absolute() and args.output_dir.is_absolute()
    elif module == "cleangat.evaluate":
        args = _evaluate_settings(argv)
        assert (args.checkpoint is None) != (args.best_of is None), f"{name}: one of --checkpoint and --best-of"
        run = args.best_of if args.checkpoint is None else args.checkpoint.parent
        assert args.checkpoint is None or args.checkpoint.name.startswith("checkpoint_epoch_")
        if args.ranks_output is not None:
            # the two files of one evaluation sit together, in the run they describe
            assert args.ranks_output.with_suffix(".json") == args.output and args.output.parent == run, f"{name} mixes runs"
    elif module == "cleangat.extract":
        parser = argparse.ArgumentParser()
        parser.add_argument("--inputs-dir", type=Path, required=True)
        parser.add_argument("--checkpoint", type=Path, required=True, nargs="+")
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--top-k", type=int)
        parser.add_argument("--max-block-edges", type=int)
        parser.add_argument("--device")
        parser.add_argument("--random-init-seed", type=int)
        args = parser.parse_args(argv)
        assert all(c.name.startswith("checkpoint_epoch_") for c in args.checkpoint)
        assert len(set(args.checkpoint)) == len(args.checkpoint), "a checkpoint is listed twice"
        if args.random_init_seed is not None:
            # it reads only the architecture, and names its directory by the seed: two checkpoints would overwrite each other
            assert len(args.checkpoint) == 1, f"{name}: a random-initialisation extract takes one checkpoint"
            assert args.output_dir.name in str(args.checkpoint[0]), f"{name} mixes runs"
    elif module == "cleangat.score":
        parser = argparse.ArgumentParser()
        score.add_arguments(parser)
        args = parser.parse_args(argv)
        assert args.checkpoint.name.startswith("checkpoint_epoch_")
        if args.key is not None:
            # a blind store holds both models: the pass is what must agree, and --model must be the checkpoint's
            labelling_pass = args.labels_dir.parent
            assert args.activations_dir.parent == labelling_pass and args.output.parent == labelling_pass, f"{name} mixes passes"
            assert labelling_pass not in args.key.parents, f"{name}: the key sits inside what labellers read"
            assert args.model in str(args.checkpoint) and args.model in args.output.name, f"{name} mixes runs"
        else:
            run = args.labels_dir.parent.name
            assert run in str(args.checkpoint) and run in str(args.activations_dir) and run in str(args.output), f"{name} mixes runs"
    elif module == "cleangat.replace":
        parser = argparse.ArgumentParser()
        replace.add_arguments(parser)
        args = parser.parse_args(argv)
        assert args.checkpoint.name.startswith("checkpoint_epoch_")
        assert args.inputs_dir.is_absolute() and args.output_dir.is_absolute()
    elif module == "cleangat.rotate":
        parser = argparse.ArgumentParser()
        parser.add_argument("--inputs-dir", type=Path, required=True)
        parser.add_argument("--checkpoint", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--draws", type=int)
        parser.add_argument("--top", type=int)
        parser.add_argument("--seed", type=int)
        args = parser.parse_args(argv)
        assert args.checkpoint.name.startswith("checkpoint_epoch_") and args.output.is_absolute()
        assert args.checkpoint.parent.name == args.output.parent.name, f"{name} mixes runs"
        assert args.output.stem == args.checkpoint.stem, f"{name}: the output is named for another checkpoint"
    elif module == "cleangat.readout":
        parser = argparse.ArgumentParser()
        parser.add_argument("--activations", type=Path, required=True, nargs="+")
        parser.add_argument("--exclude-nodes", type=Path)
        parser.add_argument("--layers", type=int, nargs="+")
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args(argv)
        assert all(a.is_absolute() and a.name.startswith("checkpoint_epoch_") for a in args.activations) and args.output.is_absolute()
        assert len({a.name for a in args.activations}) == 1, f"{name} compares different epochs"
    else:
        pytest.fail(f"{name} runs {module}, which this test doesn't know how to check")


@pytest.mark.parametrize("name,document", list(job_manifests()), ids=lambda value: value if isinstance(value, str) else "")
def test_jobs_meet_the_ashe_requirements(name, document):
    assert document["spec"]["suspend"] is True, f"{name}: Kueue needs the job to start suspended"
    assert document["metadata"]["labels"]["kueue.x-k8s.io/queue-name"] == "h100-userqueue"
    container = document["spec"]["template"]["spec"]["containers"][0]
    requests, limits = container["resources"]["requests"], container["resources"]["limits"]
    assert requests["nvidia.com/gpu"] == 1 and limits["nvidia.com/gpu"] == 1
    # Pods run as an arbitrary UID, so nothing may try to write to /.
    assert {"name": "HOME", "value": "/tmp"} in container["env"]
    # The namespace caps memory at 8Gi and ephemeral storage at 2Gi requested, 4Gi limit.
    assert _gibibytes(requests["memory"]) <= 8 and _gibibytes(limits["memory"]) <= 8
    assert _gibibytes(requests["ephemeral-storage"]) <= 2 and _gibibytes(limits["ephemeral-storage"]) <= 4
    assert int(requests["cpu"]) <= 4
    # torch otherwise starts a thread per host core (256 on ASHE's GPU nodes) inside a 2-CPU quota,
    # and its CPU-side work thrashes: the first replacement sweep ran at 0% GPU for this reason.
    threads = {e["name"]: e["value"] for e in container["env"]}.get("OMP_NUM_THREADS")
    assert threads == str(limits["cpu"]), f"{name}: OMP_NUM_THREADS must equal the CPU limit"


def _gibibytes(value: str) -> float:
    for suffix, scale in (("Gi", 1), ("Mi", 1 / 1024)):
        if value.endswith(suffix):
            return float(value[: -len(suffix)]) * scale
    raise ValueError(f"Unhandled quantity {value}")


def test_the_output_directories_are_distinct():
    """Resuming is keyed on the output directory, and a config mismatch there is an error."""
    outputs = []
    for _, document in job_manifests():
        module, argv = command_parts(document)
        if module == "cleangat.train":
            outputs.extend(a.split("=", 1)[1] for a in argv if a.startswith("--output-dir="))
    assert len(outputs) == len(set(outputs)), f"two training jobs share an output directory: {outputs}"


def test_the_ablation_turns_off_both_flags():
    document = dict(job_manifests())["train-job-ablation.yml"]
    _, argv = command_parts(document)
    assert "--no-residual" in argv and "--no-layernorm" in argv


@pytest.mark.parametrize("first,second", [("train-job.yml", "train-job-seed1.yml"), ("train-job-ablation.yml", "train-job-seed1-ablation.yml")])
def test_a_second_seed_differs_from_the_first_run_only_in_seed_and_output(first, second):
    manifests = dict(job_manifests())

    def settings(name):
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        return vars(parser.parse_args(command_parts(manifests[name])[1]))

    a, b = settings(first), settings(second)
    assert {k for k in a if a[k] != b[k]} == {"seed", "output_dir"}
    assert b["seed"] == 1 and b["output_dir"].name == a["output_dir"].name + "_seed1"


@pytest.mark.parametrize("first,second", [("train-job.yml", "train-job-random-text.yml"),
                                          ("train-job-ablation.yml", "train-job-random-text-ablation.yml")])
def test_a_random_text_run_differs_from_the_first_run_only_in_inputs_and_output(first, second):
    manifests = dict(job_manifests())

    def settings(name):
        parser = argparse.ArgumentParser()
        train.add_arguments(parser)
        return vars(parser.parse_args(command_parts(manifests[name])[1]))

    a, b = settings(first), settings(second)
    assert {k for k in a if a[k] != b[k]} == {"inputs_dir", "output_dir"}
    assert b["inputs_dir"].name == "inputs_random_text" and b["output_dir"].name == a["output_dir"].name + "_random_text"


@pytest.mark.parametrize("second,suffix", [("train-job-no-twins.yml", "_no_twins"), ("train-job-no-twins-050.yml", "_no_twins_050")])
def test_the_no_twins_run_differs_from_the_first_run_only_in_the_nodes_left_out(second, suffix):
    manifests = dict(job_manifests())
    a, b = vars(_train_settings(manifests["train-job.yml"])), vars(_train_settings(manifests[second]))
    assert {k for k in a if a[k] != b[k]} == {"exclude_nodes", "output_dir"}
    assert a["exclude_nodes"] is None and b["exclude_nodes"].is_absolute()
    assert b["output_dir"].name == a["output_dir"].name + suffix


@pytest.mark.parametrize("train_job,evaluations", [
    ("train-job-no-twins.yml", ["evaluate-job-twins-shared.yml", "evaluate-job-no-twins.yml"]),
    ("train-job-no-twins-050.yml", ["evaluate-job-twins-shared-050.yml", "evaluate-job-no-twins-shared-050.yml", "evaluate-job-no-twins-050.yml"]),
])
def test_the_twin_evaluations_rank_the_same_edges_against_the_same_candidates(train_job, evaluations):
    """Every run in a comparison is ranked without the comparison's left-out nodes; the run trained without them does that by itself."""
    parser = argparse.ArgumentParser()
    for flag in ("--inputs-dir", "--checkpoint", "--split", "--output", "--ranks-output", "--candidates-exclude-nodes", "--seed", "--limit", "--num-candidates"):
        parser.add_argument(flag)
    manifests = dict(job_manifests())
    trained = vars(_train_settings(manifests[train_job]))
    for name in evaluations:
        args = vars(parser.parse_args(command_parts(manifests[name])[1]))
        assert args["split"] == "valid" and args["seed"] is None and args["limit"] is None and args["num_candidates"] is None, name
        own = Path(args["checkpoint"]).parent.name == trained["output_dir"].name
        assert args["candidates_exclude_nodes"] == (None if own else str(trained["exclude_nodes"])), name
        assert Path(args["checkpoint"]).name == "checkpoint_epoch_0012.pt", name


def _evaluate_settings(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--best-of", type=Path)
    parser.add_argument("--split", default="test", choices=["valid", "test"])
    parser.add_argument("--num-candidates", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device")
    parser.add_argument("--candidates-exclude-nodes", type=Path)
    parser.add_argument("--ranks-output", type=Path)
    return parser.parse_args(argv)


OTHER_MODELS_CODE = "/workspace/data/code/other-models/src"


def _other_models_jobs():
    return {name: document for name, document in job_manifests() if name == "train-job-rgcn.yml" or name.startswith("evaluate-job-other-models-")}


def test_the_rgcn_run_differs_from_the_first_run_only_in_the_encoder():
    manifests = dict(job_manifests())
    a, b = vars(_train_settings(manifests["train-job.yml"])), vars(_train_settings(manifests["train-job-rgcn.yml"]))
    assert {k for k in a if a[k] != b[k]} == {"encoder", "output_dir"}
    assert (a["encoder"], b["encoder"]) == ("gat", "rgcn") and b["output_dir"].name == "rgcn_residual_layernorm"


def test_the_other_models_jobs_run_their_own_copy_of_the_code_and_no_other_job_does():
    """Three branches share the volume; a job on the shared copy would run whatever was staged there last."""
    ours = _other_models_jobs()
    assert len(ours) == 6
    for name, document in job_manifests():
        path = {e["name"]: e["value"] for e in document["spec"]["template"]["spec"]["containers"][0]["env"]}["PYTHONPATH"]
        assert (path == OTHER_MODELS_CODE) == (name in ours), name
    assert len({document["metadata"]["name"] for _, document in job_manifests()}) == len(list(job_manifests())), "two jobs share a name"


def test_the_other_models_evaluations_rank_every_edge_of_both_splits_against_the_same_candidates():
    """Default seed, candidates and no limit, as in evaluate-job-twins-baseline.yml, whose rank file stands for the residual GAT on validation."""
    manifests = dict(job_manifests())
    ranked = {}
    for name in [*(n for n in _other_models_jobs() if n.startswith("evaluate")), "evaluate-job-twins-baseline.yml"]:
        args = _evaluate_settings(command_parts(manifests[name])[1])
        assert args.seed is None and args.limit is None and args.num_candidates is None and args.candidates_exclude_nodes is None, name
        assert args.ranks_output is not None and args.ranks_output.name.startswith(f"{args.split}_ranks_"), name
        run = args.best_of if args.checkpoint is None else args.checkpoint.parent
        ranked.setdefault(run.name, set()).add(args.split)
    assert ranked == {run: {"valid", "test"} for run in ("plain", "residual_layernorm", "rgcn_residual_layernorm")}


def test_the_gats_are_ranked_at_the_epochs_their_validation_logs_put_first():
    manifests = dict(job_manifests())
    for run, epoch in (("plain", 5), ("residual", 12)):
        for name in (n for n in _other_models_jobs() if f"-{run}-" in n):
            assert _evaluate_settings(command_parts(manifests[name])[1]).checkpoint.name == f"checkpoint_epoch_{epoch:04d}.pt", name


def _train_settings(document):
    parser = argparse.ArgumentParser()
    train.add_arguments(parser)
    return parser.parse_args(command_parts(document)[1])


def test_the_staging_pod_requests_no_gpu():
    document = yaml.safe_load((MANIFEST_DIR / "staging-pod.yml").read_text())
    container = document["spec"]["containers"][0]
    assert "nvidia.com/gpu" not in container["resources"]["requests"]
    assert {"name": "HOME", "value": "/tmp"} in container["env"]
