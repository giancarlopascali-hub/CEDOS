---
title: CEDOS
emoji: 🧪
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# CEDOS — Complete Experimental Design, Optimization and Statistics

CEDOS combines Design of Experiments (DoE), Bayesian Optimization (BO), Transfer Bayesian Optimization (TransBO), Statistical Analysis (SA), and an optional Auto campaign. This is a **new app** built from the committed EDOS-family sources listed in [`build-info.json`](build-info.json). The original app folders have not been edited.

## Hosted Space

The public app runs at [Hugging Face Spaces](https://huggingface.co/spaces/realgcp/CEDOS). DoE, BO, TransBO and SA use the browser dataset and are available without an access code. The Auto exchange requires an owner-provided access code. It is stored only for the current browser tab and is never included in this repository.

Auto still uses the CEDOS folder-exchange companion on your own computer. In Auto Step 1, enter the code and choose **Use token for this tab**. Save the same code in the private, ignored file `.local/cedos_auto_token.txt`, then start the companion with:

```powershell
.\.venv\Scripts\python.exe imex\cedos_imex.py --server https://realgcp-cedos.hf.space --token-file .local\cedos_auto_token.txt
```

The code must match the Space's `CEDOS_AUTO_TOKEN` secret. A Space restart clears active Auto campaigns and background jobs, so start a fresh campaign after a restart.

Every push to the [GitHub repository](https://github.com/giancarlopascali-hub/CEDOS)'s `main` branch runs the automated checks, publishes a clean runtime bundle to this Space, and verifies its `/health` and `/version` endpoints. Hugging Face issues a short-lived credential to `deploy_hf.yml` on the repository's `main` branch for publishing to this Space. To check write access, run the workflow manually with `verify_access_only` selected. The Space uses its separate `CEDOS_AUTO_TOKEN` secret for the Auto exchange.

## Start CEDOS locally

On this computer, double-click `run_cedos.bat`. It uses the prepared `.venv` environment and opens `http://127.0.0.1:5002`. Port 5000 is used by another local program on this computer, so the launcher selects 5002. Keep the server window open while testing; closing it stops the app. Use `stop_cedos.bat` to stop the local server.

From PowerShell, the equivalent is:

```powershell
$env:CEDOS_PORT = '5002'
.\.venv\Scripts\python.exe app.py
```

To rebuild the local Python environment if needed:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_local.ps1
```

The setup script reuses scientific packages already installed on this computer and installs the pinned `requirements.txt`. Add `-CleanEnvironment` to create a fully isolated environment when starting from an empty `.venv`; that option downloads the large PyTorch stack. Python 3.11 is the tested interpreter.

The server exposes `/health` and `/version` for a quick startup check. The local launcher binds to localhost.

## Manual workflow

DoE, BO and SA appear initially. The TransBO toggle selects the active optimizer for both the DoE handoff and Auto campaigns. The Auto toggle reveals the campaign panel. BO, TransBO and SA share the main dataset. Only TransBO shows the `Prior` (`P`) role. SA treats each Prior column as an ordinary `Feature` (`F`) across the dataset. You can exclude it in SA or change its SA feature type and still return to the same Prior target in TransBO. Turning TransBO off also makes the column a BO feature. Turning it on again restores the Prior role and target if the column's shared role and BO feature settings are still intact.

Each of DoE, BO, TransBO Features & Objectives, and SA can download and upload a **Setup CSV**. This file stores feature/objective settings and applicable constraints. It does not contain experimental dataset rows, measured results, TransBO Prior Targets, or optimizer tuning controls. Upload shows a preview and asks you to apply it. Cross-module conversions and retained settings are shown there. Dataset CSV and measured-results CSV are separate workflows.

BO and TransBO offer EI or LCB with one included objective. Selecting LCB enables the exploration slider. Higher exploration gives more weight to predictive uncertainty. With multiple objectives, the choices are **Auto**, **qLogNEHVI**, **qLogNParEGO** and **Scalarized qLogEI**. By default, Auto uses qLogNEHVI for two or three equally important objectives, qLogNParEGO for four or more equally important objectives, and Scalarized qLogEI for unequal importance. qLogNParEGO requires equal importance.

Each objective model uses its own measured outcomes. For weighted improvement, a measured reference score requires a row with all positive-importance objectives measured. If there is no such row, TransBO uses noisy expected improvement over the previously tested designs. Hypervolume uses the measured range of each objective to set its reference point. Run diagnostics identify the acquisition method and flag a batch generated by exploratory fallback sampling.

Select **Compute predictive cross-validation** in TransBO Tweaks to see held-out R² alongside the training-fit statistics. With Priors active, TransBO refits five folds for each objective using its measured, selected rows and their transfer weights. Validation is off by default. An objective needs at least five measurements with variation to receive a score. If an optional fit cannot finish, its row explains why. Auto TransBO honors the same checkbox on each cycle.

In manual and Auto TransBO, **No Re-evaluation** checks the included Features against all dataset rows at the exact current Prior Targets, including pending measurements. It also removes repeats within a proposed batch. A batch can therefore be smaller than requested. If every proposal repeats an experiment, CEDOS reports that and Auto stops before dispatch. With no Prior Target, TransBO uses standard BO and its duplicate handling. Use standard BO for numerical Feature constraints.

## Auto workflow with the local folder exchange

Enable Auto, then start from DoE or from the active optimizer (BO or TransBO) with a loaded dataset and valid Setup. A DoE start pauses for optimizer review after its first measured batch. During an active batch, CEDOS protects the dispatched setup and data; Stop cancels the campaign. The optimizer choice is fixed for that campaign.

Auto proposals and results carry campaign, proposal and row IDs. For a local closed-loop test, start the folder exchange in a second terminal **after** starting the CEDOS server:

```powershell
.\.venv\Scripts\python.exe imex\cedos_imex.py --server http://127.0.0.1:5002
```

It creates `imex/proposals` and `imex/results`. When Auto proposes a batch, the exchange writes `Proposal_<campaign>_<proposal>_<hash>.csv` and a matching JSON manifest. A matching `Results_<same-stem>.csv.example` appears in `imex/results`. Fill the objective values in that example and save a copy without `.example`, as `Results_<same-stem>.csv`. The exchange validates and uploads it; an accepted file is renamed with a `SENT_` prefix. Keep the `row_id` values and proposal identity intact. The example is a template for **measured** results, not a Setup CSV.

The exchange supports folders only. The older AutoEDOS IMEX program uses a different, unidentified protocol and cannot safely serve this CEDOS Auto loop. A server restart loses the in-memory campaign; start a fresh Auto campaign after restarting. CEDOS runs one server process.

## Tests and source ownership

Run the Python checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

CEDOS extends TransBO's proposal scoring for partially measured objectives and explicit multi-objective method selection. [Source alignment and ownership](CEDOS_ALIGNMENT.md) records the numerical-engine baselines.
