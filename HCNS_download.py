"""
Download HST science data for the HCNS survey or archival programmes from MAST.

For each observed target, three product types are downloaded from the CALWF3
and CALACS pipelines:

* **DRC** – drizzle-combined mosaic, used as the dolphot reference image.
* **FLC** – CTE-corrected individual exposures, used for dolphot photometry.
* **FLT** – flat-fielded individual exposures, used when CTE correction is
  not applied (see ``CTE`` flag in ``HCNS_dolphot.py``).

Files not yet on disk, or whose size differs from the size MAST lists for them
(e.g. after an interrupted download), are downloaded. Files already downloaded
are also checked against MAST: if the archive copy has been reprocessed since
(different processing time, calibration context or software version in its
primary header), the new version is downloaded in its place. MAST reprocesses
data when new calibration reference files, such as the darks for the
observation date, are delivered, often weeks after the observations.
``--new-only`` skips this check.

Every request to MAST has a timeout, and one that times out, loses its
connection or gets a server error is tried again. A target that still fails is
skipped and listed at the end of the run; running the script again picks up
where it stopped.

Flags
-----
--targets
    HCNS mode only.  Only download targets whose dataURL matches a string in
    ``good_obs.list`` (one observation ID per line).  Without this flag all
    observed targets are downloaded.
--archival
    Download archival HST data instead of the main HCNS survey.  Reads HST
    project IDs from ``archival_projects.list`` (one numeric ID per line) and
    iterates over each.  Observations are cross-matched against the HCNS
    sample table and filtered by ``archival_bad_obs.list``.  If
    ``archival_targets.list`` is non-empty, only observations whose dataURL
    matches a listed string are downloaded.
--new-only
    Only download files not yet on disk (or incomplete there), without
    checking the files already downloaded for new versions.  Quicker; run
    without it from time to time to pick up the files MAST has reprocessed.

Outputs (HCNS mode)
-------------------
<data_dir>/<target>/
    Downloaded FITS files, one directory per target.
HCNS_download.log

Outputs (archival mode)
-----------------------
<data_dir>/archival/<proj_id>/<target>/
    Downloaded FITS files.
HCNS_archival_download.log
"""
from astroquery.mast import Observations
from astroquery.exceptions import RemoteServiceError, TimeoutError as MastTimeoutError
from astropy.io import fits
from astropy.table import Table
from concurrent.futures import ThreadPoolExecutor
from requests.adapters import HTTPAdapter
import argparse
import os
import signal
import sys
import time
import requests
import tqdm
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Argument parsing (must come before logging so the filename can depend on mode)
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser(
    description='Download HST science data for HCNS targets from MAST.')
parser.add_argument('--targets', action='store_true',
                    help='Only download targets listed in good_obs.list '
                         '(HCNS mode only).')
parser.add_argument('--archival', action='store_true',
                    help='Download archival data for projects listed in '
                         'archival_projects.list.')
parser.add_argument('--new-only', action='store_true',
                    help='Only download files not yet on disk (or incomplete), without checking the '
                         'files already downloaded for new versions reprocessed by MAST. Quicker; '
                         'run without it from time to time to pick those up.')
args = parser.parse_args()


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

import logging
_log_file = 'HCNS_archival_download.log' if args.archival else 'HCNS_download.log'
logging.basicConfig(
    filename=_log_file,
    encoding="utf-8",
    filemode="a",
    format="{asctime} - {levelname} - {message}",
    style="{",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO
)
logging.info(f'Started: {" ".join(["HCNS_download.py"] + sys.argv[1:])}')
if args.new_only:
    logging.info('--new-only: files already downloaded are not checked for new versions.')


# ---------------------------------------------------------------------------
# Graceful Ctrl+C: finish the current target then stop
# ---------------------------------------------------------------------------

code_dir = os.getcwd()

_stop_after_target = False

def _request_stop(signum, frame):
    global _stop_after_target
    if not _stop_after_target:
        _stop_after_target = True
        logging.info('Shutdown requested by user (Ctrl+C).')
        tqdm.tqdm.write('\nCtrl+C received — will stop after current target finishes.')
        tqdm.tqdm.write('Press Ctrl+C again to force quit.')
    else:
        logging.warning('Forced quit by user.')
        sys.exit(1)

signal.signal(signal.SIGINT, _request_stop)


# ---------------------------------------------------------------------------
# Timeouts and retries for requests to MAST
# ---------------------------------------------------------------------------

# astroquery sends its MAST queries without a timeout, so a connection that MAST
# stops answering would wait forever. Every request gets these timeouts instead,
# and a request that times out, loses its connection or gets a server error
# (e.g. "504 Gateway Time-out" when MAST is busy) is tried again, after waits of
# 30, 60 and 120 s.
MAST_TIMEOUT = (30, 300)     # s: to connect, and to wait for data (a slow MAST can take minutes)
MAST_ATTEMPTS = 4            # tries per request
MAST_RETRY_WAIT = 30         # s before the first retry, doubled before each next one
MAX_FAILED_IN_A_ROW = 3      # targets failing in a row after which the run stops


class _TimeoutAdapter(HTTPAdapter):
    """Gives the requests sent without a timeout ``MAST_TIMEOUT``."""
    def send(self, request, timeout=None, **kwargs):
        return super().send(request, timeout=MAST_TIMEOUT if timeout is None else timeout, **kwargs)


if hasattr(Observations, '_session'):
    for _prefix in ('https://', 'http://'):
        Observations._session.mount(_prefix, _TimeoutAdapter())
else:
    logging.warning('astroquery has no _session to set a timeout on; MAST queries have no timeout.')


class _IncompleteDownload(Exception):
    """A download that ended with a different number of bytes than MAST lists for the file."""


def _describe(e):
    """A short description of a failed request."""
    if isinstance(e, requests.exceptions.HTTPError) and e.response is not None:
        return f'HTTP {e.response.status_code} {e.response.reason}'
    if isinstance(e, requests.exceptions.Timeout) or 'timed out' in str(e):
        return 'timed out'
    if isinstance(e, requests.exceptions.ChunkedEncodingError):
        return 'connection broken during the download'
    text = f'{type(e).__name__}: {e}'
    return text if len(text) <= 200 else text[:197] + '...'


def _retryable(e):
    """Whether a failed request to MAST is worth trying again: timeouts, lost
    connections and server errors are; client errors such as 404 are not."""
    if isinstance(e, requests.exceptions.HTTPError):
        return e.response is None or e.response.status_code >= 500 or e.response.status_code in (408, 429)
    return isinstance(e, (requests.exceptions.RequestException, MastTimeoutError, RemoteServiceError,
                          ConnectionError, TimeoutError, _IncompleteDownload))


def _with_retries(what, func, *args, console=True, **kwargs):
    """Call ``func(*args, **kwargs)``, a request to MAST, and try again if it
    fails in a way worth retrying (see ``_retryable``). Each failed attempt is
    logged, and also shown in the terminal if ``console``; the error of the last
    attempt is raised."""
    wait = MAST_RETRY_WAIT
    for attempt in range(1, MAST_ATTEMPTS + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            if attempt == MAST_ATTEMPTS or not _retryable(e):
                raise
            msg = f'{what}: {_describe(e)}; trying again in {wait} s (attempt {attempt + 1} of {MAST_ATTEMPTS}).'
            logging.warning(msg)
            if console:
                tqdm.tqdm.write(msg)
            time.sleep(wait)
            wait *= 2


# ---------------------------------------------------------------------------
# Targets that fail despite the retries
# ---------------------------------------------------------------------------

_failed = []             # targets (or projects) that failed, in order
_failed_in_a_row = 0


class _Attempt:
    """``with _Attempt(label) as attempt:`` runs one target's (or project's)
    requests to MAST and downloads. If they fail despite the retries, the error
    is logged, the rest of the block is skipped and the run carries on with the
    next target (``attempt.ok`` is then False). The files downloaded so far are
    kept, so running the script again picks up where it stopped."""

    def __init__(self, label):
        self.label = label
        self.ok = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        global _failed_in_a_row
        if exc_type is None:
            self.ok = True
            _failed_in_a_row = 0
            return False
        if not issubclass(exc_type, Exception):      # e.g. the forced quit (second Ctrl+C)
            return False
        _failed.append(self.label)
        _failed_in_a_row += 1
        msg = f'{self.label}: failed ({_describe(exc)}); skipped.'
        # The traceback is logged only for errors other than MAST failing.
        logging.error(msg, exc_info=None if _retryable(exc) else (exc_type, exc, tb))
        tqdm.tqdm.write(msg)
        if _failed_in_a_row == MAX_FAILED_IN_A_ROW:
            msg = (f'{MAX_FAILED_IN_A_ROW} targets in a row failed, so MAST seems to be unavailable: '
                   f'stopping. Run the script again later.')
            logging.error(msg)
            tqdm.tqdm.write(msg)
        return True


def _stop(remaining='targets'):
    """Whether to stop before the next target (or project): after Ctrl+C, or
    once ``MAX_FAILED_IN_A_ROW`` targets in a row have failed."""
    if _stop_after_target:
        logging.info(f'Download stopped by user. Remaining {remaining} skipped.')
        return True
    if _failed_in_a_row >= MAX_FAILED_IN_A_ROW:
        logging.info(f'Download stopped as MAST seems to be unavailable. Remaining {remaining} skipped.')
        return True
    return False


def _finish():
    """List the targets that failed, if any, and exit with status 1 if so."""
    if _failed:
        msg = f'Failed and skipped: {", ".join(_failed)}. Run the script again to retry them.'
        logging.warning(msg)
        tqdm.tqdm.write(msg)
        sys.exit(1)
    logging.info('Finished.')


# ---------------------------------------------------------------------------
# Version check of files already downloaded
# ---------------------------------------------------------------------------

# MAST reprocesses files when STScI delivers new calibration reference files
# (e.g. the darks for an observation date), often weeks after the observations
# and usually without changing the file size, so a check by size keeps the old
# version. These primary-header keywords identify the version instead:
# processing time (FLT/FLC only), processing date, calibration context and
# software versions.
VERSION_KEYS = ('PROCTIME', 'DATE', 'CRDS_CTX', 'CAL_VER', 'OPUS_VER', 'CSYS_VER')
MAST_DOWNLOAD_URL = 'https://mast.stsci.edu/api/v0.1/Download/file'
VERSION_CHECK_THREADS = 8


def _version(header):
    return {k: str(header[k]) for k in VERSION_KEYS if k in header}


def _remote_version(uri, max_bytes=2880 * 1000):
    """Version keywords of the archive copy of a product, read from the start of
    the file only (MAST serves byte ranges): the primary header ends at its END card."""
    data, pos = b'', 0
    with requests.get(MAST_DOWNLOAD_URL, params={'uri': uri}, headers={'Range': f'bytes=0-{max_bytes - 1}'},
                      stream=True, timeout=MAST_TIMEOUT) as response:
        response.raise_for_status()
        for chunk in response.iter_content(28800):
            data += chunk
            while pos + 80 <= len(data):
                if data[pos:pos + 3] == b'END' and not data[pos + 3:pos + 80].strip():
                    return _version(fits.Header.fromstring(data[:pos + 80].decode('ascii')))
                pos += 80
    raise ValueError(f'no END card in the first {len(data)} bytes')


def _version_change(path, uri):
    """Compare a local file with its archive copy: ``(True, changes)`` if MAST has
    a different version, ``(False, '')`` if it is the same, or ``(None, reason)``
    if the archive copy could not be checked."""
    try:
        remote = _with_retries(f'{os.path.basename(path)} (version check)', _remote_version, uri,
                               console=False)
    except Exception as e:
        return None, f'could not read the archive copy ({_describe(e)})'
    try:
        local = _version(fits.getheader(path, 0))
    except Exception as e:
        return True, f'local copy unreadable ({e})'
    changes = [f'{k} {local.get(k)} -> {remote.get(k)}' for k in VERSION_KEYS if local.get(k) != remote.get(k)]
    return bool(changes), ', '.join(changes)


def _reprocessed(target, target_dir, products):
    """The products, among those already on disk, that MAST has reprocessed since
    they were downloaded, as ``(product, changes)`` pairs, and the number that
    could not be checked."""
    if not products:
        return [], 0
    with ThreadPoolExecutor(VERSION_CHECK_THREADS) as pool:
        results = list(pool.map(lambda p: _version_change(os.path.join(target_dir, p['productFilename']),
                                                          p['dataURI']), products))
    changed, n_unchecked = [], 0
    for product, (change, detail) in zip(products, results):
        if change is None:
            n_unchecked += 1
            logging.warning(f'{target}: {product["productFilename"]}: {detail}; kept.')
        elif change:
            changed.append((product, detail))
    if n_unchecked:
        tqdm.tqdm.write(f'{target}: {n_unchecked} file(s) could not be checked for new versions (see the log); '
                        f'kept for now.')
    return changed, n_unchecked


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------

def _expected_size(product):
    """The size MAST lists for a product, in bytes, or None if it lists none."""
    size = product['size'] if 'size' in product.colnames else None
    if size is None or np.ma.is_masked(size) or int(size) <= 0:
        return None
    return int(size)


def _fetch(product, path):
    """Download a product to ``path``, trying again if a request fails. It is
    written under a temporary name and renamed only once complete, so an
    interrupted download never leaves a partial file or replaces a good one."""
    part = path + '.part'

    def attempt():
        with requests.get(MAST_DOWNLOAD_URL, params={'uri': product['dataURI']}, stream=True,
                          timeout=MAST_TIMEOUT) as response:
            response.raise_for_status()
            with open(part, 'wb') as f:
                for chunk in response.iter_content(1 << 20):
                    f.write(chunk)
        size = _expected_size(product)
        if size is not None and os.path.getsize(part) != size:
            raise _IncompleteDownload(f'{os.path.getsize(part)} bytes received, {size} expected')

    try:
        _with_retries(product['productFilename'], attempt)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def _get_products(target, target_dir, products):
    """Download the products not yet on disk, or whose size there differs from
    the size MAST lists. Unless --new-only, those already on disk are checked
    against MAST too, and the ones it has reprocessed since are downloaded again."""
    new, incomplete, present = [], [], []
    for p in products:
        path = os.path.join(target_dir, p['productFilename'])
        size = _expected_size(p)
        if not os.path.isfile(path):
            new.append((p, 'new'))
        elif size is not None and os.path.getsize(path) != size:
            incomplete.append((p, f'{os.path.getsize(path)} bytes on disk, MAST lists {size}'))
        else:
            present.append(p)
    summary = f'{len(products)} file(s) at MAST: {len(new)} new, {len(incomplete)} incomplete here, '
    if args.new_only:
        reprocessed = []
        summary += f'{len(present)} already here (not checked for new versions)'
    else:
        reprocessed, n_unchecked = _reprocessed(target, target_dir, present)
        summary += (f'{len(reprocessed)} reprocessed by MAST since downloaded, '
                    f'{len(present) - len(reprocessed) - n_unchecked} up to date, {n_unchecked} not checked')
    logging.info(f'{target}: {summary}.')

    to_get = new + incomplete + [(p, f'reprocessed by MAST: {changes}') for p, changes in reprocessed]
    for product, why in to_get:
        logging.info(f'{target}: downloading {product["productFilename"]} ({why}).')
        _fetch(product, os.path.join(target_dir, product['productFilename']))
    if reprocessed:
        tqdm.tqdm.write(f'{target}: {len(reprocessed)} file(s) reprocessed by MAST since they were downloaded; '
                        f'new versions downloaded.')


def _drop_bad_obs(obs, bad):
    """Remove from ``obs`` the observation records whose dataURL contains a
    bad-list entry, and return the names (lower case) of every file in those
    records' product lists. The same files can also be listed under other
    records of the visit (e.g. its HAP records, whose names don't contain the
    excluded association ID), so ``_download_target`` excludes them by name."""
    drop_inx = [i for i in range(len(obs)) if any(s.lower() in obs['dataURL'][i] for s in bad)]
    files = set()
    for i in drop_inx:
        obsid = str(obs['obsid'][i])
        products = _with_retries(f'Product list of bad-listed observation {obsid}',
                                 Observations.get_unique_product_list, obsid)
        files.update(name.lower() for name in products['productFilename'])
    if drop_inx:
        obs.remove_rows(drop_inx)
        logging.info(f'Excluded {len(drop_inx)} bad observation record(s) and the {len(files)} file(s) listed '
                     f'under them.')
    return files


def _download_target(target, target_dir, target_obs, exclude=()):
    """Download DRC, FLC and FLT products for one target.

    ``target_obs`` must already be filtered to the rows for this target.
    ``exclude`` is an iterable of strings (bad-list entries, and the names of
    the files listed under the bad records, from ``_drop_bad_obs``); any
    product whose filename contains one of them is skipped.  This is needed in
    addition to the row-level filtering because MAST can expose the same
    exposure files as products of a different (e.g. HAP-association)
    observation record whose dataURL doesn't literally name the exposure.
    The same file listed under several records is downloaded (and checked) once.
    """
    # One request per observation record: MAST's time grows with the number of
    # records in a request, so one request for all of them could exceed the timeout.
    products, excluded = {}, set()
    for obsid in sorted(set(target_obs['obsid'])):
        product_list = _with_retries(f'{target}: product list of observation {obsid}',
                                     Observations.get_unique_product_list, str(obsid))
        for subgroup in ('DRC', 'FLC', 'FLT'):
            for product in Observations.filter_products(product_list, productType='SCIENCE',
                                                        project=['CALWF3', 'CALACS'],
                                                        productSubGroupDescription=subgroup):
                name = product['productFilename']
                if any(s.lower() in name.lower() for s in exclude):
                    excluded.add(name)
                else:
                    products.setdefault(name, product)
    if excluded:
        logging.info(f'{target}: excluding bad-obs products: {", ".join(sorted(excluded))}')
    if not products:
        return
    # Created only once there is something to download, so a target whose
    # products were all excluded doesn't leave an empty dir.
    os.makedirs(target_dir, exist_ok=True)
    _get_products(target, target_dir, list(products.values()))


# ---------------------------------------------------------------------------
# ARCHIVAL mode
# ---------------------------------------------------------------------------

if args.archival:
    # Load project list
    proj_ids = np.loadtxt('archival_projects.list', dtype='str', ndmin=1).tolist()
    if not proj_ids:
        logging.warning('archival_projects.list is empty. Nothing to do.')
        sys.exit(0)

    # Load bad-obs exclusion list
    archival_bad = np.loadtxt('archival_bad_obs.list', dtype='str', ndmin=1)

    # Load optional target filter (non-empty → restrict to listed obs IDs)
    archival_targets = np.loadtxt('archival_targets.list', dtype='str', ndmin=1)
    if len(archival_targets) > 0:
        logging.info(f'archival_targets.list: will restrict to {len(archival_targets)} listed observation(s).')

    # Load optional MAST→HCNS name map (two columns: MAST_NAME HCNS_NAME)
    name_map = {}
    if os.path.isfile('archival_name_map.list'):
        with open('archival_name_map.list') as _f:
            for _line in _f:
                _line = _line.strip()
                if _line and not _line.startswith('#'):
                    _mast, _hcns = _line.split()
                    name_map[_mast.upper()] = _hcns.upper()
    if name_map:
        logging.info(f'archival_name_map.list: {len(name_map)} name mapping(s) loaded.')

    # Load HCNS sample table for cross-matching
    google_sheet_id = '1lsoONcIf1X_LWHUwfktuWNVAg2whnhH9tc9s0fjhQ84'
    sample_url = f"https://docs.google.com/spreadsheets/d/{google_sheet_id}/export?format=csv"
    hcns_sample = pd.read_csv(sample_url, skiprows=[1])
    hcns_sample['Name'] = hcns_sample['Name'].str.upper()
    hcns_sample = hcns_sample.set_index('Name')

    def _query_project(proj_id):
        """A project's observation records (bad-listed ones removed), and the
        names to exclude from its downloads."""
        proj_obs = _with_retries(f'Project {proj_id} query', Observations.query_criteria,
                                 proposal_id=[int(proj_id)], obs_collection='HST')
        logging.info(f'Project {proj_id}: {len(proj_obs)} observation record(s) found.')
        return proj_obs, list(archival_bad) + sorted(_drop_bad_obs(proj_obs, archival_bad))

    # -----------------------------------------------------------------
    # TSV-driven downloads: targeted per-row observation codes for
    # archival dwarfs identified in HCNS_Archival_Dwarfs.tsv.  Each row
    # already specifies exact observation codes, so no HCNS-sample
    # cross-match is needed here (unlike the whole-project scan below).
    # Runs first since these are quick, targeted downloads.
    # -----------------------------------------------------------------
    tsv_path = 'HCNS_Archival_Dwarfs.tsv'
    if os.path.isfile(tsv_path):
        tsv = pd.read_csv(tsv_path, sep='\t')
        usable = tsv[tsv['Codes (Observation ID)'].notna() &
                    (tsv['Codes (Observation ID)'].str.strip() != '')]
        logging.info(f'{tsv_path}: {len(usable)} usable row(s) found.')

        # Load existing name-map entries so we don't duplicate them.
        existing_map_entries = set()
        if os.path.isfile('archival_name_map.list'):
            with open('archival_name_map.list') as _f:
                for _line in _f:
                    _line = _line.strip()
                    if _line and not _line.startswith('#'):
                        existing_map_entries.add(_line.split()[0].upper())
        new_map_lines = []

        proj_obs_cache = {}
        for _, row in usable.iterrows():
            if _stop('tsv rows'):
                break

            hcns_name = str(row['HCNS_Name']).strip()
            other_name = str(row['Other_Names']).strip() if pd.notna(row['Other_Names']) else hcns_name
            codes = [c.strip().lower() for c in str(row['Codes (Observation ID)']).split(',') if c.strip()]
            proj_id = str(int(row['Proposal_ID']))

            with _Attempt(f'{hcns_name} ({proj_id})') as attempt:
                if proj_id not in proj_obs_cache:
                    logging.info(f'Querying MAST for project {proj_id} (tsv-driven).')
                    proj_obs_cache[proj_id] = _query_project(proj_id)
                proj_obs, proj_exclude = proj_obs_cache[proj_id]

                keep_inx = [i for i in range(len(proj_obs))
                            if any(code in proj_obs['dataURL'][i] for code in codes)]
                if not keep_inx:
                    logging.warning(f'{hcns_name}: none of the codes {codes} matched any '
                                    f'observation in project {proj_id}. Skipping.')
                    continue
                row_obs = proj_obs[keep_inx]

                mast_names = sorted(set(row_obs['target_name']))
                if other_name.upper() not in [n.upper() for n in mast_names]:
                    logging.info(f'{hcns_name}: MAST target_name {mast_names} differs from '
                                f'tsv Other_Names "{other_name}" (see {tsv_path}).')

                logging.info(f'{hcns_name} ({other_name}): downloading proposal {proj_id}, codes {codes}.')
                data_dir_tsv = os.path.abspath(os.path.join(code_dir, '..', 'data', 'archival', proj_id))
                os.makedirs(data_dir_tsv, exist_ok=True)
                _download_target(hcns_name, os.path.join(data_dir_tsv, hcns_name), row_obs,
                                 exclude=proj_exclude)
            if not attempt.ok:
                continue

            if other_name.upper() != hcns_name.upper() and other_name.upper() not in existing_map_entries:
                new_map_lines.append(f'{other_name.upper()}\t{hcns_name.upper()}\n')
                existing_map_entries.add(other_name.upper())

        if new_map_lines:
            with open('archival_name_map.list', 'a') as f:
                f.writelines(new_map_lines)
            logging.info(f'Appended {len(new_map_lines)} new entries to archival_name_map.list.')

    # -----------------------------------------------------------------
    # Whole-project scan: iterate archival_projects.list, cross-matching
    # each project's full observation list against the HCNS sample.
    # -----------------------------------------------------------------
    for proj_id in proj_ids:
        if _stop('projects'):
            break

        logging.info(f'Querying MAST for project {proj_id}.')
        with _Attempt(f'project {proj_id}') as attempt:
            # Bad-obs exclusions are applied to the records and to the files listed under them
            obs, proj_exclude = _query_project(proj_id)
        if not attempt.ok:
            continue

        # Normalise MAST target names: apply name map where available,
        # otherwise just uppercase.  This makes the cross-match case-insensitive
        # and lets the name map handle MAST naming-convention differences.
        obs['target_name'] = [name_map.get(t.upper(), t.upper())
                              for t in obs['target_name']]

        # Keep only targets in the HCNS sample
        keep_inx = [i for i in range(len(obs))
                    if obs[i]['target_name'] in hcns_sample.index]
        rejected = set(obs['target_name']) - set(obs[keep_inx]['target_name'])
        if rejected:
            logging.info(f'{proj_id}: rejected (not in HCNS sample): {", ".join(sorted(rejected))}')
        obs = obs[keep_inx]

        # Apply archival_targets.list filter if non-empty
        if len(archival_targets) > 0:
            keep_inx = [i for i in range(len(obs))
                        if any(s.lower() in obs['dataURL'][i]
                               for s in archival_targets)]
            obs = obs[keep_inx]
            logging.info(f'{proj_id}: {len(keep_inx)} observations match archival_targets.list.')

        observed_targets = list(set(obs['target_name']))
        logging.info(f'{proj_id}: targets to download: {", ".join(observed_targets)}')

        data_dir = os.path.abspath(
            os.path.join(code_dir, '..', 'data', 'archival', proj_id))
        os.makedirs(data_dir, exist_ok=True)

        logging.info(f'Starting download for project {proj_id}.')
        for target in tqdm.tqdm(observed_targets, desc=proj_id):
            if _stop():
                break
            logging.info(f'Target: {target}')
            with _Attempt(f'{target} ({proj_id})'):
                _download_target(target, os.path.join(data_dir, target),
                                 obs[obs['target_name'] == str(target)],
                                 exclude=proj_exclude)

    _finish()


# ---------------------------------------------------------------------------
# HCNS mode (default)
# ---------------------------------------------------------------------------

else:
    data_dir = os.path.abspath(os.path.join(code_dir, '..', 'data'))
    bad_obs_list = np.loadtxt('bad_obs.list', dtype='str', ndmin=1)

    logging.info('Identifying HCNS data in MAST.')
    try:
        HCNS_obs = _with_retries('HCNS programme query', Observations.query_criteria,
                                 proposal_id=[18061], obs_collection='HST',
                                 obs_title='Hubble Census of Nearby Satellites')
        logging.info(f'{len(HCNS_obs)} HCNS observation record(s) found.')
        # Remove flagged observations before deduplicating targets so that no data
        # from bad visits is downloaded, even if the target itself is otherwise valid;
        # the files listed under them are excluded by name too.
        hcns_exclude = list(bad_obs_list) + sorted(_drop_bad_obs(HCNS_obs, bad_obs_list))
    except Exception as e:
        msg = f'Could not get the list of HCNS observations from MAST ({_describe(e)}). Run the script again later.'
        logging.error(msg, exc_info=not _retryable(e))
        tqdm.tqdm.write(msg)
        sys.exit(1)

    if args.targets:
        good_obs_list = np.loadtxt('good_obs.list', dtype='str', ndmin=1)
        keep_inx = [i for i in range(len(HCNS_obs))
                    if any(obs_str.lower() in HCNS_obs['dataURL'][i]
                           for obs_str in good_obs_list)]
        HCNS_obs = HCNS_obs[keep_inx]
        logging.info(f'--targets active: {len(keep_inx)} observations match good_obs.list.')

    observed_targets = list(set(HCNS_obs['target_name']))
    logging.info(f'Targets to download: {", ".join(observed_targets)}')

    logging.info('Starting data download.')
    for target in tqdm.tqdm(observed_targets):
        if _stop():
            break
        logging.info(f'Target: {target}')
        with _Attempt(target):
            _download_target(target, os.path.join(data_dir, target),
                             HCNS_obs[HCNS_obs['target_name'] == str(target)],
                             exclude=hcns_exclude)

    _finish()
