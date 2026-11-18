"""11-16 (user: one evaluation project per method, the kind in the middle of the run name, existing runs too; the old
projects are deleted by the user afterwards): moves the palette 1103 evaluations into
cilab-overcooked/overcooked-v3-palette-1103-eval-<project>, one run per (method, kind, set, plan) named
<method>_<kind>_<set>_<plan>:
  selfplay        the method's own SP / XP seed matrix (plan testonly_test of the RNN -> method rnn-testonly, plan test)
  cross_rnn       the method's seeds against the RNN seeds (cross-method evaluation, pending but kept)
  partner_random  the random partner (partner_wandb.py)
The original runs are moved (W&B GraphQL moveRuns), then resumed in the target to take the new name and group and a
copy of their result artifact (crossplay-evaluation / partner-eval), since artifacts stay in the project that logged
them and go with it when it is deleted. The FCP of alert-00/05/10/15/rd (dropped; its projects are gone) is uploaded
from the local cache data/eval_cache/fcp/<cond>, and partner results missing from W&B from their local JSONs. Runs
whose new name is already in the target are left where they are, so it can be rerun.
Log: outputs/logs/eval_move_1116.tsv.
"""
import glob, json, os, re, shutil, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import partner_wandb  # noqa: E402

E = "cilab-overcooked"
P = "overcooked-v3-palette-1103"
DATA = ROOT / "results/family_sets_1103/data"
LOG = ROOT / "outputs/logs/eval_move_1116.tsv"
# source project -> (method, kind)
SOURCES = {
    f"{P}-alert-20-eval": ("rnn", "selfplay"),
    f"{P}-alert-20-eval_full": ("rnn-full", "selfplay"),
    f"{P}-alert-20-cnn-eval": ("cnn", "selfplay"),
    f"{P}-alert-20-e3t-eval": ("e3t", "selfplay"),
    f"{P}-alert-20-e3t-rnn-eval": ("e3t", "cross_rnn"),
    f"{P}-alert-20-fcp-eval": ("fcp", "selfplay"),
    f"{P}-alert-20-fcp-rnn-eval": ("fcp", "cross_rnn"),
    f"{P}-alert-20-fcpzoo-eval": ("fcp-zoo", "selfplay"),
    f"{P}-alert-20-fcpzoo-rnn-eval": ("fcp-zoo", "cross_rnn"),
    f"{P}-alert-20-fcp-split-eval": ("fcp-split", "selfplay"),
    # the RNN of the other alert conditions (the alert study)
    **{f"{P}-{c}-eval": (f"rnn-{c}", "selfplay") for c in ("alert-00", "alert-05", "alert-10", "alert-15", "alert-rd")},
}
# the random partner, one project per method (the older combined ...-alert-20-partner-eval repeats them and stays)
PARTNER_SOURCES = [f"{P}-alert-20-{m}-partner-eval" for m in ("rnn", "cnn", "e3t", "fcp", "fcp-split")]
CACHED = {f"fcp-{c}": DATA / f"eval_cache/fcp/{c}" for c in ("alert-00", "alert-05", "alert-10", "alert-15", "alert-rd")}


def target(method):
    return f"{P}-eval-{method.split('-')[0]}"


def set_of(config):
    text = json.dumps([config.get(k) for k in ("source_config", "source-config", "env_override")])
    m = re.search(r"pool_maps\W+(\w+?_family)", text)
    if m is None:
        raise ValueError(f"no pool_maps in {text}")
    return m.group(1)


def name_of(method, kind, config):
    plan = config.get("run_label") or config.get("run-label")
    if plan == "testonly_test":  # rnn-testonly, rnn-testonly-alert-10
        head, _, cond = method.partition("-")
        method, plan = f"{head}-testonly" + (f"-{cond}" if cond else ""), "test"
    return f"{method}_{kind}_{set_of(config)}_{plan}", method


def scalars(summary):
    return {k: v for k, v in summary.items()
            if not k.startswith("_") and isinstance(v, (int, float, str, bool))}


def write_run(project, name, kind, config, summary, files_dir, source):
    import pandas as pd
    import wandb

    run = wandb.init(entity=E, project=project, name=name, group=kind, job_type="cross-play-matrix-evaluation",
                     config={**config, "migrated_from": source, "eval_kind": kind}, reinit=True)
    pairs = Path(files_dir) / "pair_results.csv"
    log = {}
    if pairs.exists():
        log["results/pairs"] = wandb.Table(dataframe=pd.read_csv(pairs))
    png = sorted(Path(files_dir).glob("*_model_matrix.png"))
    if png:
        log["matrices/models"] = wandb.Image(str(png[0]))
    if log:
        run.log(log)
    run.summary.update(summary)
    art = wandb.Artifact(f"crossplay-matrix-{run.id}", type="crossplay-evaluation")
    for f in Path(files_dir).rglob("*"):
        rel = f.relative_to(files_dir)
        if f.is_file() and rel.parts[0] != "wandb" and not re.match(r"worker_\d+_tasks\.json", rel.name):
            art.add_file(str(f), name=str(rel))
    run.log_artifact(art)
    run.finish()
    with open(LOG, "a") as fh:
        fh.write(f"{source}\t{E}/{project}/{run.id}\t{name}\n")


def graphql(query, variables):
    import requests

    out = requests.post("https://api.wandb.ai/graphql", json={"query": query, "variables": variables},
                        auth=("api", os.environ["WANDB_API_KEY"]), timeout=300).json()
    if out.get("errors"):
        raise RuntimeError(out["errors"])
    return out


def move_runs(api, src, project, ids):
    graphql("mutation($i: MoveRunsInput!){ moveRuns(input: $i){ clientMutationId } }",
            {"i": {"sourceEntityName": E, "sourceProjectName": src, "destinationEntityName": E,
                   "destinationProjectName": project, "filters": json.dumps({"name": {"$in": ids}})}})
    for _ in range(60):  # the move runs as a task
        try:
            if all(api.run(f"{E}/{project}/{i}").project == project for i in ids):
                return
        except Exception:
            pass
        time.sleep(10)
    raise RuntimeError(f"move {src} -> {project} not done: {ids}")


def finish_move(run, project, name, kind, art_type, art_name):
    """Resume a moved run in its new project: new name and group, and a copy of its result artifact there."""
    import wandb

    run = wandb.Api(timeout=180).run(f"{E}/{project}/{run.id}")  # the moved run, read at its new path
    arts = [a for a in run.logged_artifacts() if a.type == art_type]
    tmp = tempfile.mkdtemp(dir=os.environ.get("MIGRATE_TMP"))
    try:
        if arts:
            arts[-1].download(root=tmp)
        w = wandb.init(entity=E, project=project, id=run.id, resume="must", name=name, group=kind)
        if arts:
            art = wandb.Artifact(art_name, type=art_type)
            art.add_dir(tmp)
            w.log_artifact(art)
        w.finish()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    import wandb
    from jaxmarl._env import load_project_env

    load_project_env()
    os.environ.setdefault("WANDB_SILENT", "true")
    api = wandb.Api(timeout=180)
    existing = {}

    def have(project, name):
        if project not in existing:
            try:
                existing[project] = {r.name for r in api.runs(f"{E}/{project}", per_page=300)}
            except Exception:
                existing[project] = set()
        return name in existing[project]

    def plan_moves(src, naming):
        """(project, name, run) for the finished runs of src not yet in their target; a repeated name keeps the latest."""
        latest = {}
        for r in sorted((r for r in api.runs(f"{E}/{src}", per_page=300) if r.state == "finished"),
                        key=lambda r: r.created_at):
            project, name, kind = naming(r)
            latest[(project, name)] = (kind, r)
        return [(p, n, k, r) for (p, n), (k, r) in latest.items() if not have(p, n)]

    def do_moves(src, moves, art_type, art_name):
        for project in sorted({p for p, _, _, _ in moves}):
            batch = [(n, k, r) for p, n, k, r in moves if p == project]
            move_runs(api, src, project, [r.id for _, _, r in batch])
            for name, kind, r in batch:
                finish_move(r, project, name, kind, art_type, art_name(r, name))
                existing[project].add(name)
                with open(LOG, "a") as fh:
                    fh.write(f"{E}/{src}/{r.id}\t{E}/{project}/{r.id}\t{r.name}\t{name}\n")
                print("moved", src, r.id, "->", project, name, flush=True)

    def matrix_naming(src):
        method0, kind = SOURCES[src]

        def naming(r):
            name, method = name_of(method0, kind, r.config)
            return target(method), name, kind
        return naming

    def partner_naming(r):
        d = dict(r.config)
        return partner_wandb.project_of(d), partner_wandb.run_name(d), f"partner_{d['partner']}"

    # 0. runs moved earlier but not yet renamed (still the old xp-... / random_... name)
    for project in sorted({target(m) for m, _ in SOURCES.values()}):
        for r in api.runs(f"{E}/{project}", per_page=300):
            if not (r.name.startswith("xp-") or r.name.startswith("random_")):
                continue
            if r.job_type == "partner-eval":
                _, name, kind = partner_naming(r); art_type, art_name = "partner-eval", f"partner-eval-{name}"
            else:
                src = (r.config.get("output_project") or r.config.get("output-project")).split("/")[-1]
                _, name, kind = matrix_naming(src)(r); art_type, art_name = "crossplay-evaluation", f"crossplay-matrix-{r.id}"
            old = r.name
            finish_move(r, project, name, kind, art_type, art_name)
            with open(LOG, "a") as fh:
                fh.write(f"(moved before)\t{E}/{project}/{r.id}\t{old}\t{name}\n")
            print("renamed", project, r.id, "->", name, flush=True)

    # 1. matrix runs
    for src in SOURCES:
        do_moves(src, plan_moves(src, matrix_naming(src)), "crossplay-evaluation", lambda r, n: f"crossplay-matrix-{r.id}")

    # 2. random partner runs
    for src in PARTNER_SOURCES:
        do_moves(src, plan_moves(src, partner_naming), "partner-eval", lambda r, n: f"partner-eval-{n}")

    # 3. the dropped FCP alert variants, from the local cache
    for method, root in CACHED.items():
        for cell in sorted(glob.glob(str(root / "*/*"))):
            config = json.load(open(Path(cell) / "run_config.json"))
            name, _ = name_of(method, "selfplay", config)
            project = target(method)
            if have(project, name):
                continue
            summary = json.load(open(Path(cell) / "summary.json"))
            flat = {k: v for k, v in summary.get("overall", {}).items() if isinstance(v, (int, float))}
            write_run(project, name, "selfplay", config, flat, cell, f"cache:{os.path.relpath(cell, ROOT)}")
            existing[project].add(name)
            print("uploaded", cell, "->", project, name, flush=True)

    # 4. partner results not in W&B yet, from the JSONs (PP dropped; the dropped FCP kept, 11-16 user)
    skip = {"pp"}
    for f in sorted(glob.glob(str(DATA / "partner_eval/**/*.json"), recursive=True)):
        d = json.load(open(f))
        project, name = partner_wandb.project_of(d), partner_wandb.run_name(d)
        if d["method"] in skip or have(project, name):
            continue
        partner_wandb.upload(f)
        existing[project].add(name)
        with open(LOG, "a") as fh:
            fh.write(f"file:{os.path.relpath(f, ROOT)}\t{E}/{project}\t\t{name}\n")
        print("uploaded", f, "->", project, name, flush=True)


if __name__ == "__main__":
    main()
