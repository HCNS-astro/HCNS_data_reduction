# HCNS_data_reduction

Code for reducing HST imaging for the Hubble Census of Nearby Satellites
(HCNS) survey, plus archival HST data for HCNS-relevant dwarf galaxies from
other programmes. The pipeline runs in four stages, each a standalone script
run from this directory:

1. **`HCNS_download.py`** — download raw HST data from MAST.
2. **`HCNS_dolphot.py`** — run dolphot photometry (prep, alignment, AST).
3. **`HCNS_first_CMDs.py`** — quality-cut photometry, extinction-correct,
   produce colour–magnitude diagrams and completeness curves.
4. **`HCNS_RGB_images.py`** — produce greyscale and RGB composite images.

All four operate on the same set of targets and expect to be run in this
order from within `HCNS_data_reduction/`, with sibling `data/`, `reduction/`
and `output/` directories one level up.

## Environment

The Python environment (Python 3.13) is defined in `environment.yml`. Create
and activate it with conda, from this directory:

```
conda env create -f environment.yml
conda activate HCNS
```

`HCNS_first_CMDs.py` corrects for extinction with the SFD dust map from
`dustmaps`, which has to be downloaded once per machine (the data directory is
remembered in `~/.dustmapsrc`):

```
python -c "from dustmaps.config import config; config['data_dir'] = '/path/to/dustmaps'; import dustmaps.sfd; dustmaps.sfd.fetch()"
```

dolphot itself, with its ACS and WFC3 modules, PSF files and pixel area maps,
is installed separately, not through conda; `HCNS_dolphot.py` runs its tools
from the `PATH` (see **dolphot build** below). The HCNS pipeline used dolphot 2.0 (prior to the 2025 changes).

## Directory layout

```
../data/<target>/                         raw FITS (HCNS survey)
../data/archival/<proposal_id>/<target>/  raw FITS (archival)
../reduction/<target>/                    dolphot working directory (HCNS)
../reduction/archival/<proposal_id>/<target>/   dolphot working dir (archival)
../output/<target>/                       catalogs, CMDs, RGB images (HCNS)
../output/archival/<proposal_id>/<target>/      same, for archival
```

Every script accepts this same two-mode split: **HCNS mode** (the main
survey, default) and **archival mode** (`--archival`), which processes
`../data/archival/<proposal_id>/<target>/` instead.

---

## 1. `HCNS_download.py`

Downloads DRC (drizzled mosaic, used as the dolphot reference image), FLC
(CTE-corrected exposures) and FLT (non-CTE exposures) products from MAST.

**Flags**
- `--targets` — HCNS mode only. Restrict to observations whose `dataURL`
  matches an entry in `good_obs.list`.
- `--archival` — switch to archival mode (see below).
- `--new-only` — only download files not yet on disk (or incomplete there),
  without checking the files already downloaded for new versions (see below).

**HCNS mode (default):** queries proposal 18061 ("Hubble Census of Nearby
Satellites"), excludes anything in `bad_obs.list`, downloads one directory
per target under `../data/`.

**Archival mode (`--archival`)** runs two independent phases, in order:

1. **TSV-driven targeted downloads** (runs first) — if
   `HCNS_Archival_Dwarfs.tsv` is present (not tracked in git — a per-machine
   reference table), reads each row with a non-blank `Codes (Observation ID)`
   column. Each usable row already specifies exact HST rootname codes and a
   proposal ID, so this path downloads directly by matching those codes
   against `dataURL`, without needing the HCNS-sample cross-match. MAST is
   queried once per unique proposal ID (cached across rows). Any
   `Other_Names`/`HCNS_Name` mismatch is appended to `archival_name_map.list`
   automatically.
2. **Whole-project scan** (runs second) — for each proposal ID in
   `archival_projects.list`, queries the entire proposal, excludes
   `archival_bad_obs.list`, maps MAST target names to canonical HCNS names
   via `archival_name_map.list` (case-insensitive), cross-matches against the
   HCNS sample Google Sheet, and optionally restricts to
   `archival_targets.list` if non-empty.

**Exclusion is applied twice** for robustness: once at the MAST observation-
row level, and again at the individual product-filename level right before
download. The second check is necessary because MAST can expose the same
exposure through more than one observation record (e.g. a classic
association record versus the newer HAP records for the same visit), only one
of which has a `dataURL` that names the excluded observation. It skips any
file whose name contains a bad-list entry, and also every file listed under
an excluded record, whichever record it comes through: an entry naming an
association (e.g. `JFFV14010`) does not appear in the names of its member
exposures (`jffv14z0q_flc.fits`, …), which the HAP records also list.

**Which files are downloaded:** files not yet on disk, and files whose size
differs from the size MAST lists for them (e.g. after an interrupted download).
Each file is downloaded under a temporary name (`*.fits.part`) and renamed
only once complete, so an interrupted download never leaves a partial file or
replaces a good one. A file listed under several observation records is
downloaded once.

**Files already downloaded** are also checked against MAST on every run. MAST
reprocesses data when STScI delivers new calibration reference files, such as
the darks for the observation dates (typically 2–6 weeks after the
observations), and the file size usually stays the same, so a size check would
keep the old version. For each file already on disk, the script reads the
archive copy's primary header (a ranged request, not a full download) and
compares its processing time (`PROCTIME`), processing date, calibration
context (`CRDS_CTX`) and software versions with the local copy's. A file that
differs is downloaded again and the change is logged, e.g.
`PROCTIME 61342.1 -> 61353.80, CRDS_CTX hst_1368.pmap -> hst_1372.pmap`. The
new files are newer than the photometry, so their targets appear in
`HCNS_dolphot_stale.txt`, and `HCNS_dolphot.py --redo-stale` reduces them
again. A file whose archive copy can't be read is kept, and checked again on
the next run.

**`--new-only`** skips that check, so it makes no request to MAST for the
files already on disk, only the queries for the observations and their product
lists. It is the quick way to pick up new observations. Run without it from
time to time to pick up the files MAST has reprocessed.

**When MAST is slow or unavailable:** every request to MAST has a timeout
(30 s to connect, 300 s waiting for data). astroquery sets none on its MAST
queries, so a connection MAST stops answering would otherwise wait forever. A
request that times out, loses its connection or gets a server error (e.g.
`504 Gateway Time-out`) is tried again after 30, 60 and 120 s. Each retry is
logged and shown in the terminal. A target that still fails is skipped, and
the run carries on with the next one. The targets skipped are listed at the
end, in the terminal and the log, and the script then exits with status 1.
Running it again picks up where it stopped. If three targets in a row fail,
MAST is probably down, and the run stops. If the initial query for the
observations fails, the run stops straight away.

**Terminal output:** a progress bar over the targets, plus retries, failed
targets and reprocessed files. Everything else, including each file
downloaded, goes to `HCNS_download.log` (or `HCNS_archival_download.log`).

Ctrl+C requests a graceful stop after the current target finishes; a second
Ctrl+C forces an immediate exit.

---

## 2. `HCNS_dolphot.py`

Runs the dolphot photometry pipeline per target: copy raw files, mask,
`splitgroups`, `calcsky`, align, run photometry, generate artificial star
tests (ASTs).

**Flags**
- `--archival` — process `../data/archival/` instead of `../data/`.
- `--ast` — run 9 additional AST iterations per target (suffixed `_01`
  through `_09`), each producing its own `.fake` catalog. Requires the
  standard AST run to have completed first; targets without `dolphot.done`
  are silently skipped (run without `--ast` first to process new targets).
- `--ncpu` — number of simultaneous dolphot processes (default 10). Lower
  this if running `--ast` locks up the machine.
- `--flt` — use the FLT exposures with dolphot's own CTE correction instead
  of the default FLC exposures (see **Exposures** below).
- `--redo-stale` — re-reduce from the start the targets whose data are newer
  than their photometry (see **Data newer than the photometry** below).
  Cannot be combined with `--ast`.
- `--hold-recent [DAYS]` — skip targets whose newest exposure (`EXPEND` in
  the FLC/FLT headers) is less than `DAYS` days old (default 45), as their
  calibration is probably not final yet. STScI delivers the darks for an
  observation date with the next batch, usually 4–6 weeks later (for ACS/WFC
  and WFC3/UVIS since mid-2024, 90% within 43 days and all within 66), and
  MAST then reprocesses the data. Held targets are logged with the date from
  which they will be processed. Data reprocessed after that are still picked
  up by `HCNS_download.py` and `--redo-stale`. Not used with `--ast`.

**dolphot build.** The dolphot tools (`dolphot`, `acsmask`, `wfc3mask`,
`splitgroups`, `calcsky`, `fakelist`) are run by name, so the versions used are
whichever come first on the `PATH`. Every run logs their full paths at the
start, with a warning if any is missing or they come from different
directories: check these when more than one dolphot build is installed.

**Exposures.** By default dolphot is run on the FLC exposures, which the
STScI pipeline has already corrected for CTE, with `useCTE = 0`. With
`--flt` it uses the FLT exposures and dolphot's own CTE correction
(`useCTE = 1`); dolphot has no CTE correction for WFC3, so WFC3 FLT
photometry is uncorrected. A target is skipped, with an error naming the
missing exposures, if any exposure in its two selected filters lacks the
kind of file being used: download it, or use `--flt`. Extra ASTs (`--ast`)
use the same kind of exposure as the target's reduction.

**Reductions made with the other kind of exposure.** Before prep, each
target's reduction is checked (from the `useCTE` line of its `phot_pars`):
- A finished reduction (`dolphot.done`) is kept, with a warning in the log.
  To re-reduce it with the other kind, move its reduction directory out of
  the way.
- An unfinished one (including `align.failed`) is moved to
  `../reduction/flt_superseded/` (or `flc_superseded/`) and the target is
  reduced again from the start.

**Archival parallelism.** In `--archival` mode, targets from every archival
project are flattened into a single pool before each stage (prep, dolphot,
AST) is parallelised, so `--ncpu` workers are shared across *all* archival
programs at once rather than being confined to one program's targets at a
time. This matters because most individual archival programs only have 1-2
targets — without flattening, most of `--ncpu` would sit idle while a
single-target program ran alone before moving to the next.

**Progress and console output.** Each stage (prep, photometry, ASTs) shows a
progress bar counting the targets that need that step, with the elapsed time
and a rough ETA; `--ast` shows one bar over all its iterations. The bars are
only drawn when the output is a terminal, so redirected output (e.g. `nohup`)
and the log files are unchanged. dolphot's own output goes only to each
target's `<target>_dolphot.log`, not the terminal; the terminal shows the
script's messages, which are also in `HCNS_dolphot.log` (or
`HCNS_dolphot_archival.log`, `HCNS_dolphot_ast.log`). Targets run in parallel
threads in both modes, each with its own log.

**Filter selection.** dolphot's `fakelist` tool only makes artificial stars in
two bands, so before any files are copied `prep_dolphot` picks exactly two
filters from the target's DRC images: `F814W` (`RED_FILTER`) is always the red
band, and the blue band is the first of
`BLUE_FILTER_PREFERENCE = ['F606W', 'F555W', 'F475W', 'F438W']` that has a DRC
(`F438W` is WFC3 only). Both are defined near the top of the file; edit the
list to add or reorder blue filters. Only those two filters' exposures and DRCs
are copied and reduced, so dolphot, and everything downstream, sees two filters
even when a target has data in more. Targets without `F814W` and one of the
blue filters are skipped.

**Alignment** is run on its own (`AlignOnly = 1`) before the photometry, with
the F814W DRC as the reference image. An attempt passes if every image has a
per-star scatter (dolphot's `sig`) of at most 0.75 px and at least 15 matched
stars (`ALIGN_MAX_SIG`, `ALIGN_MIN_STARS`). Failed attempts are retried with
`Align = 3`, then `Align = 4`, then `Align = 2` with the blue filter's DRC as
the reference. If all four fail, the first attempt is run once more and judged
by the precision of each image's alignment instead, since sparse chips can
match few stars and crowded ones scatter more yet still be well aligned: every
image needs `sig` / √(stars used) of at most 0.1 px from at least 6 stars, and
the two chips of each exposure must agree in shift to within 0.3 px
(`ALIGN_MAX_PRECISION`, `ALIGN_MIN_USED`, `ALIGN_MAX_CHIP_OFFSET`). A target
that passes gets `align.done`; one that fails all five attempts gets
`align.failed` and is skipped from then on (manual alignment may be needed).
An interrupted alignment starts again from the first attempt.

**Marker files** (per target, in the reduction directory) gate each step so
re-runs skip completed work: `prep.done` (copying, `phot_pars`, masking,
`splitgroups` and `calcsky`, done as one unit; an interrupted prep is cleared
and started again), `align.done` / `align.failed`, `dolphot.done`,
`fakestars.done`, `fakestars_NN.done` (extra `--ast` iterations). Delete the
relevant marker (and any it depends on) to force a re-run of that step.

**Data newer than the photometry.** At the start and end of every run (any
mode), `HCNS_dolphot_stale.txt` in the directory the script is run from is
rewritten with every target, HCNS and archival, that has data files in
`../data/` modified after its photometry finished (`dolphot.done`). Each entry
gives when the photometry ran, the newest data file's time, and the newer files.
A target drops off the list once its photometry has been re-run.

To re-reduce these targets with their new data, run with `--redo-stale` (and
with `--archival --redo-stale` for archival targets). Each one's reduction
directory is moved to `../reduction/stale_superseded/`, and the photometry
outputs of `HCNS_first_CMDs.py` (`phot_*.csv`, `CMD_*.pdf`, `completeness*`)
to `../output/stale_superseded/`, while the RGB images stay in place; then the
target is reduced again from the start, with the kind of exposure the run uses.
A target is kept if any exposure its reduction used lacks that kind of file.
Deleting only the markers would not do: alignment and photometry would re-run
on the images copied during the earlier prep.

Nothing is deleted when a reduction is moved aside: each moved directory keeps
its relative path (e.g. `stale_superseded/archival/<prog>/<target>`), with a
time stamp added if that already exists. Afterwards, run `HCNS_first_CMDs.py`
to remake the catalogs and CMDs, and `--ast` for the extra ASTs.

---

## 3. `HCNS_first_CMDs.py`

For each target with completed dolphot photometry:
- Reads the dolphot catalog and applies quality cuts (source type,
  magnitude, crowding, sharpness).
- Queries the SFD dust map for per-star extinction corrections.
- Saves full-field and target-region (within 2 r_e of the HCNS sample
  position) photometry catalogs.
- If AST results are available, fits completeness-limit curves as a function
  of F814W magnitude and F606W−F814W colour.
- Plots `CMD_initial.pdf`: four panels, left to right the full field, the full
  field with a 4σ S/N cut in each band, the target region, and the target
  region with the cut. Each panel shows the matching 50% (dotted) and 90%
  (dashed) completeness limits, shifted from the observed magnitudes they
  were fitted in by the median extinction of the panel's stars. Targets
  without a target-region catalog (not in the HCNS sample table) get the two
  full-field panels only. The figure is remade whenever the catalogs or
  completeness fits change.

**Flags:**
- `--overwrite` — reprocess outputs even if they already exist.
- `--replot` — only remake `CMD_initial.pdf` from the existing `phot_*.csv`
  and `completeness*.dat` files, leaving every other output untouched (e.g.
  after a change to the plot). Cannot be combined with `--overwrite`.
- `--ncpu` — number of targets processed simultaneously (default 10). Each
  holds its full photometry or AST catalog in memory, so lower this if
  memory runs short.

**Parallel runs.** Targets are processed `--ncpu` at a time. Each target's
messages are written to `HCNS_first_CMDs.log` (and the screen) as one block
when that target finishes, so blocks appear in completion order rather than
target order. A target that raises an error has its traceback logged in its
block and is skipped; the others carry on, and the failed targets are listed
at the end of the run.

**AST auto-update.** If `--ast` has produced additional `_01`–`_09`
iterations since the last run, the completeness fit is automatically
refreshed the next time this script runs — no `--overwrite` needed — by
comparing the modification times of the new `.fake` files against the
existing `phot_ast_full.csv`. `--overwrite` only forces a full reprocess of
everything, including the base (non-AST) photometry and CMDs.

Column indices for the dolphot catalog are hard-coded assuming exactly two
filters; this stays valid as long as `HCNS_dolphot.py`'s filter selection
(above) keeps every reduction directory down to two bands.

---

## 4. `HCNS_RGB_images.py`

Produces one greyscale PNG per filter and a three-colour composite PNG per
target, reading DRC images directly from the download directory (not the
dolphot reduction directory).

**Flags:**
- `--overwrite` — regenerate images even if they already exist.
- `--ncpu` — number of targets processed simultaneously (default 10). Each
  holds its images in memory, so lower this if memory runs short.

**Parallel runs.** As in `HCNS_first_CMDs.py`: each target's messages are
written to `HCNS_RGB_images.log` (and the screen) as one block when that
target finishes, and a target that raises an error is logged and skipped,
with the failed targets listed at the end of the run.

Supports targets with **2 or 3 filters** (more or fewer are skipped with a
warning). Filters are ordered longest-to-shortest wavelength; the reddest
filter is the alignment reference, and every other filter is aligned onto it
via a three-tier fallback (astroalign triangle-matching → star-cloud ICP →
WCS-only reprojection). For 2-filter targets the green channel is
synthesised as the average of red and blue (as before); for 3-filter targets
the middle-wavelength filter is used as a real green channel.

---

## Configuration / list files

| File | Used by | Purpose |
|---|---|---|
| `bad_obs.list` | download (HCNS mode) | Observation-ID substrings to exclude from the main survey download. |
| `good_obs.list` | download (`--targets`) | Observation-ID substrings to restrict the main survey download to. |
| `archival_projects.list` | download (`--archival`) | HST proposal IDs to whole-project-scan, one per line. |
| `archival_bad_obs.list` | download (`--archival`) | Observation-ID substrings to exclude from archival downloads (both phases). |
| `archival_targets.list` | download (`--archival`) | Optional observation-ID substrings to restrict the whole-project scan to; ignored if empty. |
| `archival_name_map.list` | download (`--archival`) | `MAST_NAME  HCNS_NAME` pairs (whitespace-separated, uppercase) for targets whose MAST target name differs from the canonical HCNS name. Auto-extended by the tsv-driven download phase. |
| `HCNS_Archival_Dwarfs.tsv` | download (`--archival`) | Master table of archival dwarf candidates with explicit per-target observation codes; **not tracked in git**, per-machine. Columns: `HCNS_Name`, `Other_Names`, `Codes (Observation ID)` (comma-separated), `Project#`, `Proposal_ID`, `ACS/WFC`, `WFC3/UVIS`, `Reason_Skipped`, `RA`, `Dec`. Rows with a blank `Codes` column are ignored. |

All observation-ID list files use the same matching convention: each line is
a substring checked (case-insensitively) against each MAST observation's
`dataURL`. Empty files are valid (no exclusion/restriction applied).

## Setup notes

Before first use, each list file above should exist (even if empty) in this
directory. Scripts assume they are run with the working directory set to
`HCNS_data_reduction/` (all paths are relative to `os.getcwd()`).
