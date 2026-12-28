import argparse
import json
from pathlib import Path

import mlflow
import optuna

from train import METRIC_DIR, DEVICE, train_model

ROOT = Path(__file__).resolve().parents[1]


def objective_factory(tune_epochs):
    def objective(trial):
        # ---- search space (kya kya tune kar rahe hain aur kis range mein) ----
        params = {
            "lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "dropout": trial.suggest_float("dropout", 0.2, 0.5),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "optimizer": trial.suggest_categorical("optimizer", ["adam", "sgd"]),
            "epochs": tune_epochs,   # tuning ke dauran chhoti run
            "img_size": 128,
        }
        # har trial MLflow mein ek nested (child) run banta hai
        best_val_acc, _ = train_model(
            params, run_name=f"trial_{trial.number}", nested=True, final=False
        )
        return best_val_acc  # Optuna isay maximize karega
    return objective


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n_trials", type=int, default=8)
    p.add_argument("--tune_epochs", type=int, default=4)
    p.add_argument("--final_epochs", type=int, default=15)
    args = p.parse_args()
    print("Device:", DEVICE)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )

    # parent run: saare trials iske andar child runs ban kar dikhte hain
    with mlflow.start_run(run_name="optuna_tuning"):
        mlflow.log_params({"n_trials": args.n_trials, "tune_epochs": args.tune_epochs})
        study.optimize(objective_factory(args.tune_epochs), n_trials=args.n_trials)

        mlflow.log_metric("best_trial_val_acc", study.best_value)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})

        trials_csv = METRIC_DIR / "optuna_trials.csv"
        study.trials_dataframe().to_csv(trials_csv, index=False)
        best_json = METRIC_DIR / "best_params.json"
        best_json.write_text(json.dumps(study.best_params, indent=2))
        mlflow.log_artifact(str(trials_csv), "tuning")
        mlflow.log_artifact(str(best_json), "tuning")

    print("\nBest trial val acc:", round(study.best_value, 4))
    print("Best params:", study.best_params)

    # ---- final training: best params + zyada epochs ----
    final_params = {**study.best_params, "epochs": args.final_epochs, "img_size": 128}
    print("\nFinal training with best params...")
    train_model(final_params, run_name="final_best", nested=False, final=True)


if __name__ == "__main__":
    main()
