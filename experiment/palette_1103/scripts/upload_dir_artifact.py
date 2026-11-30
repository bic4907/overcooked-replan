"""Upload a folder as a W&B artifact from a small run of its own (11-17: MEP partners picked where the population
trained).   python upload_dir_artifact.py <folder> <artifact name> <artifact type> <project>"""
import sys
import wandb
from jaxmarl._env import load_project_env

load_project_env()
folder, name, kind, project = sys.argv[1:5]
run = wandb.init(entity="cilab-overcooked", project=project, name=f"upload-{name}", job_type="upload", reinit=True)
art = wandb.Artifact(name, type=kind); art.add_dir(folder); run.log_artifact(art); run.finish()
print("uploaded", folder, "as", name)
