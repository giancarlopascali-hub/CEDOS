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

Open the [CEDOS Space](https://huggingface.co/spaces/realgcp/CEDOS) and enable **Show Auto**. To connect the [CEDOS-IMEX 2.3.0 Windows companion](https://github.com/giancarlopascali-hub/CEDOS/releases/download/imex-v2.3.0/CEDOS-IMEX-Windows-x64.exe) to your existing dataset, choose **Copy IMEX URL** in Auto Step 1 and paste it into the desktop window. The URL links IMEX to that tab's exchange. If you begin with IMEX, start the service at the default Space URL and choose **Open CEDOS** to open its matching Auto session.

**Hardware Control** sends proposals and **Analytics Readout** receives measurements. Choose Local Folder (default), Serial (COM), Network (TCP/UDP) or USB (Direct) independently for each direction. The diagram shows the route. Click **Start bridge service** and confirm the connection in the browser when the desktop window shows **Connected**. The executable includes Python and the transport libraries.

Every push to the [GitHub repository](https://github.com/giancarlopascali-hub/CEDOS)'s `main` branch runs the automated checks, publishes a clean runtime bundle to this Space, and verifies its `/health` and `/version` endpoints. Hugging Face issues a short-lived credential to `deploy_hf.yml` on the repository's `main` branch for publishing to this Space.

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

### Global Success

BO, TransBO, Auto and SA use one fixed reference from complete experiments in the loaded dataset. Global Success averages the individual percentages with the current objective importance weights. Maximize and Minimize use the reference extremes. Target uses absolute distance, with the exact target at 100% and the greatest reference distance at 0%. Scores can extend beyond the reference range. Missing objectives leave the row without a combined score. Individual models can still use its available measurements.

Inspect or reset the reference in **Objectives Trend** between campaigns. New data loads or changes to the selected goals create a new reference. Changing importance or TransBO scope retains the bounds. Estimators report constraint violations separately. Auto uses measured scores for stopping, and SA and optional BO validation use the index for analysis. These scores do not select the next experiments.

### Acquisition methods

Each objective model uses its own measured outcomes. For weighted improvement, a measured reference score requires a row with all positive-importance objectives measured. If there is no such row, TransBO uses noisy expected improvement over the previously tested designs. Hypervolume uses the measured range of each objective to set its reference point. Run diagnostics identify the acquisition method and flag a batch generated by exploratory fallback sampling.

Select **Compute predictive cross-validation** in TransBO Tweaks to see held-out R² alongside the training-fit statistics. With Priors active, TransBO refits five folds for each objective using its measured, selected rows and their transfer weights. Validation is off by default. An objective needs at least five measurements with variation to receive a score. If an optional fit cannot finish, its row explains why. Auto TransBO honors the same checkbox on each cycle.

In manual and Auto TransBO, **No Re-evaluation** checks the included Features against all dataset rows at the exact current Prior Targets, including pending measurements. It also removes repeats within a proposed batch. A batch can therefore be smaller than requested. If every proposal repeats an experiment, CEDOS reports that and Auto stops before dispatch. With no Prior Target, TransBO uses standard BO and its duplicate handling. Use standard BO for numerical Feature constraints.

## Auto workflow with CEDOS-IMEX

Enable **Show Auto** and open **Auto** at the far left. After connecting IMEX, choose **Start with DoE** for a new design, or **Start with BO** or **Start with TransBO** to load or reuse measurements in that optimizer. Return with **Back to Auto setup**. A DoE start pauses for optimizer review after its first measured batch. The optimizer choice is fixed for that campaign. The [Auto & IMEX Guide](https://realgcp-cedos.hf.space/auto-guide) walks through the handoffs, filenames and stopping conditions.

For local CEDOS, copy the local server address into the Windows companion. By default its proposal and results folders are under `CEDOS-IMEX` in your user folder. You can also run the Python folder companion from a terminal.

```powershell
.\.venv\Scripts\python.exe imex\cedos_imex.py --server http://127.0.0.1:5002
```

The Python script defaults to "imex/proposals" and "imex/results". IMEX writes one feature-only CSV and waits for one new or updated results CSV per batch. Write to a temporary extension and rename to .csv when finished. IMEX waits for stable files, checks objective headers and any returned settings, and archives delivered files as SENT_run.csv, SENT_2_run.csv and so on. Use a separate folder for each live connection.

Keep one row per experiment in proposal order, with all selected objective headers. Leave missing measurements blank. A single-objective placeholder can be written as two double quotes (""). Wrong row counts stop Auto. Header errors, multiple candidates and invalid values leave IMEX waiting for correction. Batch confirmations are private to CEDOS and IMEX. No instrument identifiers are required. Upgrade the app and IMEX together between campaigns.

Serial, TCP and USB send a JSON object with a `features_only` list. Readouts accept ordered JSON rows or CSV. UDP uses one batch per datagram. The [Auto & IMEX Guide](https://realgcp-cedos.hf.space/auto-guide) shows examples and message boundaries. Each hosted connection URL has its own exchange. Restarting the Space clears active campaigns.

To run the two-tab desktop window from this checkout, install its dependencies and start the desktop module.

```powershell
.\.venv\Scripts\python.exe -m pip install -r imex/requirements.txt
.\.venv\Scripts\python.exe -m imex.desktop
```

## Tests and source ownership

Run the Python checks with:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

CEDOS extends TransBO's proposal scoring for partially measured objectives and explicit multi-objective method selection. [Source alignment and ownership](CEDOS_ALIGNMENT.md) records the numerical-engine baselines.
