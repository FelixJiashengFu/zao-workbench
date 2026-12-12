# Workbench workflow guide

[简体中文](WORKFLOW_GUIDE.md) · [Installation and platforms](../../README.en.md#installation-and-platforms) · [Troubleshooting](../TROUBLESHOOTING.md)

Install the Workbench dependencies, start the server, and open `http://127.0.0.1:8765/`. The structure preview, dataset audit, scaffold split, and bundled MOF linker extraction all work before you download the ZAO checkpoint.

## Extract SMILES from structure drawings

1. [Build the optional Rust client](../../README.en.md#import-molecules-from-a-pdf-or-image). In Encode, the prediction input or Scaffold Split, select **Read PDF / Image**. Choose one PDF, PNG, JPEG, WebP or HEIC file.
2. Check the destination and click **Send & Recognize**. The default public service receives the entire file, including embedded metadata. It accepts up to 100 MiB, processes the first 10 pages and returns up to 20 structures. For longer papers, extract the relevant pages locally first. You can cancel while recognition runs.
3. Click a drawing to enlarge it. Compare bond orders, stereochemistry, charges and salts. SMILES confidence refers to the original prediction. The image classifier assesses whether the crop depicts a structure. These signals can disagree. A molecule that RDKit can parse can still differ from the drawing.
4. Editing a SMILES clears its selection and repeats local validation. Correct invalid or truncated predictions before selecting them. Workbench flags molecules outside the ZAO encoding domain. Select the reviewed molecules and click **Append**. Existing inputs stay in place. New scaffold rows have blank targets. Start encoding, prediction or splitting when ready.

For confidential documents, use a trusted [self-hosted DECIMER deployment](https://github.com/Steinbeck-Lab/DECIMER.ai/tree/main/deploy). For the upstream local deployment, set `export ZAO_DECIMER_URL=http://127.0.0.1:8090` in the launching shell or `$env:ZAO_DECIMER_URL="http://127.0.0.1:8090"` in PowerShell. Restart Workbench and verify the destination. An invalid or unavailable deployment never falls back to the public site. The service handles segmentation and inference. The Rust client manages files and results.

Workbench keeps the upload and crops in memory during recognition. Once the client has a job ID it requests deletion on completion, cancellation or error. Deletion can be unconfirmed if a connection or upload fails. The service's retention policy applies. Appended molecules follow the panel's usual draft and history behavior. [API and limits](../API_REFERENCE.md#decimer-结构识别)

## Import a table and review structures

1. Open **Encode & Analyze** and click **Load Preset**, or import your own UTF-8 `.csv` or `.smi` file. Use the CSV header below or map other headers in the UI.
2. Check the SMILES and name mappings. The text area accepts one SMILES or `name,SMILES` per line. An `.smi` file uses the SMILES followed by whitespace and an optional name.
3. Review the 2D structures, molecular weights, atom counts including hydrogen, and MMFF94 checks. The preview inspects up to the first 36 inputs. Individual rows can still fail during 3D conformer generation after passing the static checks.

```csv
name,smiles
Terephthalic acid,O=C(O)c1ccc(C(=O)O)cc1
Cyclohexanecarboxylic acid,O=C(O)C1CCCCC1
```

For a table with experimental labels, use **Train & Predict**. You can pick **Load ESOL Solubility Demo (24)** and review the `logS` audit and recommendations before fitting. The fold recommendation reflects the number of distinct scaffold groups. An audit may sample rows or stop at its time budget. Check the reported number of examined rows and keep a copy of your original CSV.

To try the training flow, keep the ESOL task on regression and turn off ZAO 4D embeddings and automatic feature block search. Set trials, scaffold folds, and workers to 5, 3, and 1 respectively. This configuration ran on Linux CPU using classical descriptors. The demo scores serve as a workflow check. [CPU training screenshot](../screenshots/06-training-en.png)

## Check scaffolds and export a split

1. Open **Scaffold Split** and click **Load Scaffold Comparison Demo (12)**.
2. Keep `generic`, **GroupKFold**, and 4 folds, then click **Run Split**. The `generic` option groups scaffolds by topology. The `murcko` option retains scaffold atom types and bond orders.
3. Review the unique scaffold count and largest group share. In the tested 12-row demo, `generic` produced four groups, with the largest containing six rows (50%). Acyclic molecules share one group. **Export Split CSV** writes `name`, `smiles`, `scaffold`, and `split`. Each scaffold should appear under just one `split` value.
4. Switch to **GroupShuffleSplit** for a single Train/Test split. The requested proportion applies to scaffold groups, so the fraction of molecule rows can differ when group sizes vary.

## Extract linkers from the bundled MOF demo

1. Open **EGMOF Design** and choose **Load H₂ Storage Demo MOFs (12)**. This loads a bundled list. Linker extraction uses the local catalog and RDKit.
2. Keep `auto` capping and SMILES deduplication, then click **Extract & Validate Linkers**. The tested demo returned 12 distinct linkers, including four with low capping confidence. Review linker sources, capping confidence, and static eligibility before downloading the linker CSV.
3. Send the selected linkers to **Encode & Analyze** for structure previews or to **Scaffold Split** for grouping. Live candidate generation and CIF assembly each have independent setup requirements. [EGMOF integration guide](EGMOF_INTEGRATION.md)

## Restore inputs and keep results

- **Load into Panel** restores parameters and available inputs for review. **Re-run** submits a new calculation. Try both with the scaffold demo and compare the exported `split` column. Before rerunning training, check the model name because saving under the same name replaces the previous model.
- Cancel waiting tasks from **Queue & History**. A running job first enters the cancelling state and stops at a checkpoint or after the current batch. After a tab refresh, the queue can reconnect you to tasks still running. A server restart clears active in-memory jobs. History and results already written to disk remain available.
- Small batches can be restored directly from history. With more than 500 rows, large arrays are omitted from the record. Some tasks can reload a saved output CSV, while others need the original file to be imported again. Keep your original inputs, outputs, versions, and key settings together.
- `outputs/` contains exports. Keep each `.npy` with its same-stem `.csv`. Search and clustering match vector rows to the CSV by position. `models/` contains local models and metadata. Deleting or clearing history keeps files in both directories.
