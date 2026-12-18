"""Exercise upstream main_run.py in a disposable copy on CPU with smaller YAMLs."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "Neural_inventory_control"


def main():
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        for path in SOURCE.glob("*.py"):
            shutil.copy2(path, work)
        for folder in ("config_files", "saved_models"):
            shutil.copytree(SOURCE / folder, work / folder)
        trainer = work / "trainer.py"
        original = trainer.read_text()
        assert "torch.load(model_path)" in original, "Check loader against the pinned upstream commit"
        trainer.write_text(original.replace("torch.load(model_path)",
                            'torch.load(model_path, map_location="cpu", weights_only=True)'))
        logs = []
        for mode, setting, policy in [("test", "one_store_lost", "vanilla_one_store"),
                                      ("train", "one_warehouse_lost_demand", "vanilla_warehouse")]:
            settings = work / "config_files" / "settings" / (setting + ".yml")
            cfg = yaml.safe_load(settings.read_text())
            for params in cfg["params_by_dataset"].values():
                params.update(n_samples=256, batch_size=128, periods=80, ignore_periods=30)
            settings.write_text(yaml.safe_dump(cfg))
            hp = work / "config_files" / "policies_and_hyperparams" / (policy + ".yml")
            values = yaml.safe_load(hp.read_text())
            values["trainer_params"].update(epochs=3, do_dev_every_n_epochs=1,
                                           load_previous_model=(mode == "test"))
            hp.write_text(yaml.safe_dump(values))
            launch = ("import runpy, torch; torch.manual_seed(501); torch.set_num_threads(1); "
                      "runpy.run_path('main_run.py', run_name='__main__')")
            result = subprocess.run([sys.executable, "-c", launch, mode, setting, policy],
                                    cwd=work, text=True, stdout=subprocess.PIPE, check=True,
                                    env=dict(os.environ, MPLBACKEND="Agg", CUDA_VISIBLE_DEVICES=""))
            if mode == "test":
                assert "Loading model" in result.stdout and "test loss" in result.stdout
            else:
                assert "epoch: 3" in result.stdout and "dev loss" in result.stdout
            logs.append(result.stdout)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "smoke.txt").write_text("\n".join(logs))
        print(*logs, sep="\n")


if __name__ == "__main__":
    main()
