import os, sys, re, glob, numpy, argparse
import shutil, subprocess, logging, warnings, time, textwrap, threading
from astropy.io import fits
from joblib import Parallel, delayed
from tqdm import tqdm

code_dir = os.getcwd()

parser = argparse.ArgumentParser(description='Run dolphot on HCNS or archival data.')
parser.add_argument('--archival', action='store_true',
                    help='Process all archival data found under ../data/archival/.')
parser.add_argument('--ast', action='store_true',
                    help='Run 9 additional AST iterations per target, '
                         'saving each with a _01 ... _09 suffix. '
                         'Requires the standard AST run to have completed first.')
parser.add_argument('--ncpu', type=int, default=10,
                    help='Number of simultaneous dolphot processes (default: 10).')
parser.add_argument('--flt', action='store_true',
                    help="Use FLT exposures with dolphot's own CTE correction (useCTE = 1) instead of the "
                         "default FLC exposures, which the STScI pipeline has already corrected for CTE "
                         "(useCTE = 0). Note that dolphot has no CTE correction for WFC3.")
parser.add_argument('--redo-stale', action='store_true',
                    help='Re-reduce from the start the targets whose data files are newer than their '
                         'photometry (those in HCNS_dolphot_stale.txt; archival targets with --archival): '
                         'their reduction directories, and the photometry outputs of HCNS_first_CMDs.py, '
                         'are moved to ../reduction/stale_superseded/ and ../output/stale_superseded/.')
# Days after an observation by which its calibration is usually final: STScI delivers
# the darks for an observation date with the next ones, typically 4-6 weeks later
# (ACS/WFC and WFC3/UVIS, 2024-2026: 90% within 43 days), and MAST then reprocesses it.
HOLD_DAYS = 45
parser.add_argument('--hold-recent', nargs='?', type=float, const=HOLD_DAYS, default=None, metavar='DAYS',
                    help=f'Hold off on targets whose newest exposure is less than DAYS days old (default '
                         f'{HOLD_DAYS}), as their calibration is probably not final yet: STScI delivers the '
                         f'darks for an observation date weeks later, and MAST then reprocesses the data. '
                         f'Held targets are skipped in this run and logged with the date from which they '
                         f'will be processed. Not used with --ast.')
args = parser.parse_args()
if args.ast and args.redo_stale:
    parser.error('--redo-stale cannot be combined with --ast; run it without --ast first.')

if args.archival:
    data_dir   = os.path.abspath(os.path.join(code_dir, '..', 'data', 'archival'))
    reduct_dir = os.path.abspath(os.path.join(code_dir, '..', 'reduction', 'archival'))
else:
    data_dir   = os.path.abspath(os.path.join(code_dir, '..', 'data'))
    reduct_dir = os.path.abspath(os.path.join(code_dir, '..', 'reduction'))
# Top-level reduction and output directories, for setting aside superseded reductions.
reduction_root = os.path.abspath(os.path.join(code_dir, '..', 'reduction'))
output_root    = os.path.abspath(os.path.join(code_dir, '..', 'output'))


# ---------------------------------------------------------------------------
# Filter selection for dolphot.  dolphot's fakelist tool can only generate
# artificial stars in two bands, so when a target has data in more than two
# filters we pick exactly two here, before any files are copied into the
# dolphot working directory -- everything downstream only ever sees these two.
#
# F814W is always used as the red anchor.  The blue band is the first filter
# in this list (in preference order) that is actually present in the data.
# Edit this list to add or reorder acceptable blue-band filters.
# ---------------------------------------------------------------------------
RED_FILTER = 'F814W'
BLUE_FILTER_PREFERENCE = ['F606W', 'F555W', 'F475W', 'F438W']


def _header_filter(imgpath, instrument):
    """Return the filter name from a FITS header for the given instrument."""
    hdu = fits.open(imgpath)
    header = hdu[0].header
    match instrument:
        case 'WFC3':
            filtername = header['FILTER']
        case 'ACS':
            if 'CLEAR' not in header['FILTER1']:
                filtername = header['FILTER1']
            elif 'CLEAR' not in header['FILTER2']:
                filtername = header['FILTER2']
            else:
                filtername = None
    hdu.close()
    return filtername


class _TqdmHandler(logging.StreamHandler):
    """Console handler that writes through tqdm, so log lines appear above any
    progress bar instead of breaking it."""
    def emit(self, record):
        try:
            tqdm.write(self.format(record), file=self.stream)
        except Exception:
            self.handleError(record)


def make_logger(name, filename, level=logging.INFO, console=True):
    """Create a logger that writes to a file and, optionally, stdout.

    Parameters
    ----------
    name : str
        Name identifier for the logger instance.
    filename : str
        Path to the log file (opened in append mode).
    level : int, optional
        Logging level threshold; default is ``logging.INFO``.
    console : bool, optional
        Also write to stdout (through tqdm, above any progress bar). Default
        ``True``; the per-target dolphot logs use ``False``, so dolphot's own
        output goes only to their files.

    Returns
    -------
    logging.Logger
        Configured logger with file (and console) handlers attached.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    # Drop handlers left from an earlier use of this logger (e.g. a function that
    # returned without closing it), so lines are never written twice.
    close_logger(logger)

    formatter = logging.Formatter(
        "{asctime} - {levelname} - {message}",
        style="{",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(filename, encoding="utf-8", mode="a")
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    if console:
        ch = _TqdmHandler(sys.stdout)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

def close_logger(logger_instance):
    """Flush and remove all handlers from a logger instance.

    Parameters
    ----------
    logger_instance : logging.Logger
        The logger to shut down.
    """
    handlers = logger_instance.handlers[:]
    for handler in handlers:
        handler.close()
        logger_instance.removeHandler(handler)

def execute_command(command, exec_dir, logger):
    """Run a shell command, streaming each output line to the logger.

    stderr is merged into stdout so all output is captured in a single stream.

    Parameters
    ----------
    command : list of str
        Command and arguments, e.g. ``["dolphot", "target_wfc3", "-pphot_pars"]``.
    exec_dir : str
        Working directory in which to run the command.
    logger : logging.Logger
        Logger used to record each line of command output.

    Returns
    -------
    int
        Return code from the subprocess.
    """
    logger.info(f'Running command: {" ".join(command)}')

    with subprocess.Popen(command, cwd=exec_dir, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1) as process:
        for line in process.stdout:
            logger.info(line.strip())
        process.wait()
    return process.returncode


# ---------------------------------------------------------------------------
# Helpers that keep the reduction safe to stop and restart at any point: files
# only ever appear under their final name once complete.
# ---------------------------------------------------------------------------

def _copy_atomic(src, dst):
    """Copy ``src`` to ``dst`` via a temporary file, so an interrupted copy never
    leaves a partial file under the final name."""
    tmp = dst + '.part'
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def _write_atomic(path, text):
    """Write ``text`` to ``path`` via a temporary file (see ``_copy_atomic``)."""
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


# warnings.catch_warnings changes process-wide state, so checks running in parallel
# threads could record each other's warnings; they take turns instead.
_FITS_CHECK_LOCK = threading.Lock()


def _fits_problem(path):
    """Return ``None`` if a FITS file reads completely (and its checksums match,
    for files that carry CHECKSUM/DATASUM keywords), else a short description.
    Catches files truncated by an interrupted download or copy."""
    with _FITS_CHECK_LOCK, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            with fits.open(path, checksum=True) as hdul:
                for hdu in hdul:
                    hdu.data
        except Exception as e:
            return f'{type(e).__name__}: {e}'
    msgs = [str(w.message) for w in caught
            if any(k in str(w.message).lower() for k in ('truncated', 'checksum', 'datasum'))]
    return '; '.join(msgs) or None


def _clear_partial_prep(dolphot_dir):
    """Delete the products of an unfinished prep (copied images, split chips, sky
    images, phot_pars, temporary files and step markers) so prep can start again
    from fresh copies. Logs and any other files are kept. Returns the number of
    files removed."""
    patterns = ['*_flt.fits', '*_flc.fits', '*_drc.fits', '*.chip[0-9].fits', '*.chip[0-9].sky.fits',
                '*.part', '*.tmp', 'phot_pars',
                'acsmask.done', 'wfc3mask.done', 'splitgroups.done', 'calcsky.done']
    removed = 0
    for pattern in patterns:
        for path in glob.glob(os.path.join(dolphot_dir, pattern)):
            os.remove(path)
            removed += 1
    return removed


def _reduction_image_type(dolphot_dir):
    """``'FLT'`` or ``'FLC'``: the kind of exposure an existing reduction was
    prepared with, from the ``useCTE`` line of its ``phot_pars`` (or, if prep
    stopped before writing it, from the copied images); ``None`` if neither is there."""
    pars = os.path.join(dolphot_dir, 'phot_pars')
    if os.path.isfile(pars):
        with open(pars) as f:
            for line in f:
                key, sep, value = line.partition('=')
                if sep and key.strip().endswith('useCTE'):
                    return 'FLT' if value.strip() == '1' else 'FLC'
    if glob.glob(os.path.join(dolphot_dir, '*_flt.fits')):
        return 'FLT'
    if glob.glob(os.path.join(dolphot_dir, '*_flc.fits')):
        return 'FLC'
    return None


def _exposures_used(dolphot_dir):
    """Rootnames (e.g. ``ifmyaaa1q``) of the exposures listed in a reduction's
    ``phot_pars``, not counting the DRC reference image."""
    roots = set()
    pars = os.path.join(dolphot_dir, 'phot_pars')
    if os.path.isfile(pars):
        with open(pars) as f:
            for line in f:
                key, sep, value = line.partition('=')
                if sep and key.startswith('img') and key.endswith('_file') and key != 'img0_file':
                    roots.add(value.strip().rsplit('_', 1)[0])
    return roots


# Photometry outputs HCNS_first_CMDs.py writes to a target's output directory.
FIRST_CMDS_OUTPUTS = ['phot_*.csv', 'CMD_*.pdf', 'completeness*.dat', 'completeness*.pdf']


def _supersede(dolphot_dir, reason):
    """Set a target's reduction aside so it is reduced again from the start.

    Moves the reduction directory to ``../reduction/<reason>_superseded/`` and the
    photometry outputs of HCNS_first_CMDs.py (``FIRST_CMDS_OUTPUTS``) to
    ``../output/<reason>_superseded/`` (``reason``: ``'flt'``, ``'flc'`` or
    ``'stale'``), under the same relative path (with a time
    stamp added if that already exists). Other files in the output directory,
    such as the RGB images, are left in place. Nothing is deleted. Returns the
    paths moved to.
    """
    rel = os.path.relpath(dolphot_dir, reduction_root)
    stamp = time.strftime('%Y%m%d-%H%M%S')
    moved = []
    dest = os.path.join(reduction_root, f'{reason}_superseded', rel)
    if os.path.exists(dest):
        dest = f'{dest}_{stamp}'
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.move(dolphot_dir, dest)
    moved.append(dest)
    out_dir = os.path.join(output_root, rel)
    outputs = [p for pattern in FIRST_CMDS_OUTPUTS for p in glob.glob(os.path.join(out_dir, pattern))]
    if outputs:
        out_dest = os.path.join(output_root, f'{reason}_superseded', rel)
        if os.path.exists(out_dest):
            out_dest = f'{out_dest}_{stamp}'
        os.makedirs(out_dest)
        for p in outputs:
            shutil.move(p, out_dest)
        moved.append(out_dest)
    return moved


def _check_image_type(path, reduct_dir):
    """Before prep, handle a reduction made with the other kind of exposure (FLT
    or FLC) than this run uses (``CTE``).

    An unfinished one (no ``dolphot.done``, including ``align.failed``) is set
    aside with ``_supersede`` and the target is reduced again with this run's
    kind. A finished one is kept, with a warning.
    """
    target = os.path.basename(path)
    dolphot_dir = os.path.join(reduct_dir, target)
    if not os.path.isdir(dolphot_dir):
        return
    wanted = 'FLT' if CTE else 'FLC'
    have = _reduction_image_type(dolphot_dir)
    if have is None or have == wanted:
        return
    finished = os.path.isfile(os.path.join(dolphot_dir, 'dolphot.done'))
    if finished:
        global_logger.warning(f'{target}: finished reduction used {have} exposures; kept. To re-reduce it with '
                              f'{wanted} exposures, move its reduction directory out of the way.')
        return
    moved = _supersede(dolphot_dir, have.lower())
    global_logger.warning(f'{target}: unfinished {have} reduction moved to {" and ".join(moved)}; '
                          f'reducing it again with {wanted} exposures.')


def _set_alignment(dolphot_dir, ref_rootname, align_level):
    """Set the reference image and the Align block (always the last lines) of
    phot_pars for one alignment attempt."""
    path = os.path.join(dolphot_dir, 'phot_pars')
    with open(path) as f:
        lines = f.readlines()
    out = []
    for line in lines:
        if 'Align = ' in line:
            break
        if line.startswith('img0_file'):
            out.append(f"img0_file={ref_rootname}.chip1\n")
        else:
            out.append(line)
    out.append(f"Align = {align_level}\nRotate = 1\nUseWCS = 1\nAlignOnly = 1")
    _write_atomic(path, ''.join(out))

# Alignment checks. Normally every image needs a per-star scatter (dolphot's
# "sig") of at most ALIGN_MAX_SIG px and at least ALIGN_MIN_STARS matched stars.
# When every alignment attempt fails that, the first attempt is run once more and
# judged by the precision of each image's alignment instead: sparse chips can
# match few stars and crowded ones scatter more, yet still be well aligned.
# Then every image needs sig / sqrt(stars used) of at most ALIGN_MAX_PRECISION px
# from at least ALIGN_MIN_USED stars, and the chips of each exposure (which share
# its pointing) need shifts that agree within ALIGN_MAX_CHIP_OFFSET px.
ALIGN_MAX_SIG = 0.75
ALIGN_MIN_STARS = 15
ALIGN_MAX_PRECISION = 0.1
ALIGN_MIN_USED = 6
ALIGN_MAX_CHIP_OFFSET = 0.3


def _exposure_images(dolphot_dir):
    """Image numbers of each exposure's chips, from phot_pars: {rootname: [N, ...]}."""
    with open(os.path.join(dolphot_dir, 'phot_pars')) as f:
        files = re.findall(r'^img(\d+)_file=(\S+)', f.read(), flags=re.M)
    exposures = {}
    for number, name in files:
        if int(number) > 0:
            exposures.setdefault(name.rsplit('.chip', 1)[0], []).append(int(number))
    return exposures


def align_dolphot(target, reduct_dir, logger, instrument=None, by_precision=False):
    """Run dolphot in alignment-only mode and validate the result.

    Alignment is considered successful if every per-image sigma value is
    at most ALIGN_MAX_SIG *and* every matched-star count is at least
    ALIGN_MIN_STARS. With ``by_precision``, it is judged by the precision of
    each image's alignment instead (see ALIGN_MAX_PRECISION).

    Parameters
    ----------
    target : str
        Target identifier (used to construct the dolphot output filename).
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    logger : logging.Logger
        Logger for dolphot output.
    instrument : str, optional
        Instrument name; must contain ``"ACS"`` or ``"WFC3"``.
    by_precision : bool, optional
        Judge the alignment by its precision rather than by the per-star
        scatter and star count. Default is ``False``.

    Returns
    -------
    bool
        ``True`` if alignment passes all quality checks, ``False`` otherwise.
    """
    dolphot_dir = os.path.join(reduct_dir,target)

    if 'WFC3' in instrument:
        command = ["dolphot", f"{target}_wfc3", "-pphot_pars"]
    elif 'ACS' in instrument:
        command = ["dolphot", f"{target}_acs", "-pphot_pars"]
    else:
        logger.warning(f'Instrument not set correctly. Must be either "ACS" or "WFC3", but is {instrument}.')
        return False

    result = subprocess.run(command, cwd=dolphot_dir, text=True, check=True, 
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=1)
    # One line per image, e.g. "image 1: 14 matched, 13 used, 5.26 4.16 1.000534
    # 0.00000 -0.010, sig=0.15" (Align = 4 gives no shift, and adds ", rsig=...").
    images = {}
    for line in result.stdout.splitlines():
        logger.info(line)
        m = re.search(r'image (\d+): (\d+) matched, (\d+) used, (.*?)sig=([\d.]+)', line)
        if m:
            fit = m[4].replace(',', ' ').split()
            images[int(m[1])] = dict(matched=int(m[2]), used=int(m[3]), sig=float(m[5]),
                                     shift=(float(fit[0]), float(fit[1])) if len(fit) >= 2 else None)
        sys.stdout.flush()
    sig_values = numpy.array([image['sig'] for image in images.values()])
    n_matched = numpy.array([image['matched'] for image in images.values()])

    if not by_precision:
        # Either condition alone is sufficient to fail: a high sigma indicates a poor
        # astrometric fit; too few matched stars makes the sigma itself unreliable.
        return not (numpy.any(sig_values > ALIGN_MAX_SIG) or numpy.any(n_matched < ALIGN_MIN_STARS))

    if not images:
        logger.info('Precision check: no alignment results found.')
        return False
    n_used = numpy.array([image['used'] for image in images.values()])
    precision = sig_values / numpy.sqrt(numpy.maximum(n_used, 1))
    offsets = {}
    for exposure, numbers in _exposure_images(os.path.join(reduct_dir, target)).items():
        shifts = [images[n]['shift'] for n in numbers if n in images]
        if len(shifts) > 1 and None not in shifts:
            offsets[exposure] = max(numpy.hypot(a[0] - b[0], a[1] - b[1]) for a in shifts for b in shifts)
    worst = max(offsets, key=offsets.get) if offsets else None
    logger.info(f'Precision check: worst image precision {precision.max():.3f} px (limit '
                f'{ALIGN_MAX_PRECISION}), fewest stars used {n_used.min()} (minimum {ALIGN_MIN_USED}), '
                + (f'largest chip offset {offsets[worst]:.2f} px for {worst} (limit {ALIGN_MAX_CHIP_OFFSET}).'
                   if worst else 'no chip offsets to compare.'))
    return bool(numpy.all(precision <= ALIGN_MAX_PRECISION) and numpy.all(n_used >= ALIGN_MIN_USED)
                and all(offset <= ALIGN_MAX_CHIP_OFFSET for offset in offsets.values()))

def prep_dolphot(target, data_dir, reduct_dir, CTE=False, align_iter=5, verbose=False, template_file=None):
    """Prepare all files and run the pre-photometry steps for dolphot.

    Steps performed: check the downloaded FITS files are complete, copy them
    to the reduction directory, write ``phot_pars``, mask detector edges, split
    multi-chip frames, calculate sky backgrounds (together "prep", marked
    complete by ``prep.done``), then run alignment with up to three retry
    attempts, and if those all fail one more judged by its precision
    (``align.done`` / ``align.failed``).

    Safe to stop and restart at any point: files are only written under their
    final names once complete, an unfinished prep is cleared and started again
    from fresh copies, and alignment always restarts from the first attempt.
    Reduction directories prepared by earlier versions of this function (with
    per-step markers) are recognised as complete.

    Parameters
    ----------
    target : str
        Target identifier (must match a directory under ``data_dir``).
    data_dir : str
        Root data directory containing per-target raw-data subdirectories.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    CTE : bool, optional
        If ``True``, use FLT (non-CTE-corrected) exposures and enable
        ``useCTE`` in the parameter file; otherwise use FLC exposures, which the
        STScI pipeline has corrected for CTE, with ``useCTE = 0``.  Default is
        ``False``.  A target is skipped if any exposure in its two selected
        filters lacks the chosen kind of file.
    align_iter : int, optional
        ``AlignIter`` value written to ``phot_pars``.  Default is ``5``.
    verbose : bool, optional
        Log additional progress messages.  Default is ``False``.
    template_file : str, optional
        Unused; reserved for future use.

    Returns
    -------
    bool or None
        ``True`` if alignment succeeded, ``False`` if it failed after all
        retries, or ``None`` if the instrument could not be identified.
    """
    if verbose:
        global_logger.info(f'Prepping files for running dolphot on {target}.')

    target_dir = os.path.join(data_dir,target)
    dolphot_dir = os.path.join(reduct_dir,target)

    #Create dir for running dolphot
    if os.path.isdir(dolphot_dir):
        if verbose:
            global_logger.info(f'{dolphot_dir} already exists.')
    else:
        # makedirs so ../reduction itself is created on a first run
        os.makedirs(dolphot_dir, exist_ok=True)
        global_logger.info(f'{dolphot_dir} created.')

    #Create log for dolphot run for this target
    dolphot_logger = make_logger(f"dolphot:{dolphot_dir}", filename=os.path.join(dolphot_dir, f"{target}_dolphot.log"),
                                 console=False)

    #Find all raw files that were downloaded: exposures of the kind used (FLT or FLC),
    #and of the other kind, to check that none is missing
    exp_kind, other_kind = ('FLT', 'FLC') if CTE else ('FLC', 'FLT')
    raw_expfilelist = glob.glob(os.path.join(target_dir, f'*{exp_kind.lower()}.fits'))
    raw_otherfilelist = glob.glob(os.path.join(target_dir, f'*{other_kind.lower()}.fits'))
    raw_drizfilelist = glob.glob(os.path.join(target_dir,'*drc.fits'))

    # Determine instrument and available filters from the raw DRC files, then
    # pick the two filters dolphot will process (see RED_FILTER /
    # BLUE_FILTER_PREFERENCE above).
    instrument = None
    available_filters = set()
    for imgpath in raw_drizfilelist:
        hdu = fits.open(imgpath)
        header = hdu[0].header
        if 'ACS' in header['INSTRUME']:
            instrument = 'ACS'
        elif 'WFC3' in header['INSTRUME']:
            instrument = 'WFC3'
        else:
            global_logger.warning(f'Instrument not set for {target}. Dolphot prep failed for {target}.')
            hdu.close()
            return None
        hdu.close()
        available_filters.add(_header_filter(imgpath, instrument))

    blue_filter = next((f for f in BLUE_FILTER_PREFERENCE if f in available_filters), None)
    if RED_FILTER not in available_filters or blue_filter is None:
        global_logger.warning(
            f'{target}: need {RED_FILTER} plus one of {BLUE_FILTER_PREFERENCE} '
            f'(found {sorted(available_filters)}). Skipping dolphot prep.')
        return None
    selected_filters = {RED_FILTER, blue_filter}
    global_logger.info(f'{target}: selected filters for dolphot: {sorted(selected_filters)}.')

    # Prep (copying, phot_pars, masking, splitgroups, calcsky) is one unit, marked
    # complete by prep.done. Its steps work in place on the copied images, so if it
    # was interrupted its partial products are removed and it starts again from
    # fresh copies; otherwise a half-copied or half-masked image could be reused.
    prep_done_path = os.path.join(dolphot_dir, 'prep.done')
    old_step_markers = [f"{instrument.lower()}mask.done", "splitgroups.done", "calcsky.done"]
    if not os.path.isfile(prep_done_path):
        if (all(os.path.isfile(os.path.join(dolphot_dir, m)) for m in old_step_markers)
                and os.path.isfile(os.path.join(dolphot_dir, 'phot_pars'))):
            # Prepared by an earlier version of this script, which marked each step separately.
            subprocess.run(["touch", "prep.done"], cwd=dolphot_dir)
        else:
            n_removed = _clear_partial_prep(dolphot_dir)
            if n_removed:
                global_logger.warning(f'{target}: an earlier prep did not finish; removed {n_removed} partial '
                                      f'file(s) and starting prep again.')
    prep_needed = not os.path.isfile(prep_done_path)

    # Images of the two selected filters, and their copies in the dolphot dir
    selected_exp = [p for p in raw_expfilelist if _header_filter(p, instrument) in selected_filters]
    selected_drz = [p for p in raw_drizfilelist if _header_filter(p, instrument) in selected_filters]
    expfilelist = [os.path.join(dolphot_dir, os.path.basename(p)) for p in selected_exp]
    drizfilelist = [os.path.join(dolphot_dir, os.path.basename(p)) for p in selected_drz]

    if prep_needed:
        # Every exposure of the selected filters must exist as the kind of file used, so
        # CTE treatments are never mixed within a target.
        selected_other = [p for p in raw_otherfilelist if _header_filter(p, instrument) in selected_filters]
        exp_root = lambda p: os.path.basename(p).rsplit('_', 1)[0]
        missing = sorted({exp_root(p) for p in selected_other} - {exp_root(p) for p in selected_exp})
        if not selected_exp or missing:
            if not selected_exp:
                problem = f'no {exp_kind} exposures in {sorted(selected_filters)}'
            else:
                problem = f'{exp_kind} files missing for {", ".join(missing)} (only {other_kind} files found)'
            alternative = ', or run with --flt to use the FLT exposures' if exp_kind == 'FLC' else ''
            global_logger.error(f'{target}: {problem}; skipping dolphot prep. Download the {exp_kind} '
                                f'files{alternative}.')
            close_logger(dolphot_logger)
            return None
        # Make sure the downloaded files are complete before using them.
        bad = [(p, problem) for p in selected_exp + selected_drz if (problem := _fits_problem(p))]
        if bad:
            for p, problem in bad:
                global_logger.error(f'{target}: {p} is incomplete or corrupt ({problem}); re-download it.')
            global_logger.error(f'{target}: skipping dolphot prep until the data are fixed.')
            close_logger(dolphot_logger)
            return None
        #Copy files to dolphot dir
        for src, dst in zip(selected_exp + selected_drz, expfilelist + drizfilelist):
            global_logger.info(f'Copying {os.path.basename(src)} to {dst}')
            _copy_atomic(src, dst)

    #Extract info from files headers
    filters = []
    instrument = None
    for imgpath in drizfilelist:
        hdu = fits.open(imgpath)
        header = hdu[0].header
        if 'ACS' in header['INSTRUME']:
            instrument = 'ACS'
        elif 'WFC3' in header['INSTRUME']:
            instrument = 'WFC3'
        else:
            global_logger.warning(f'Instrument not set for {target}. Dolphot prep failed for {target}.')
            return None
        match instrument:
            case 'WFC3':
                filtername = header['FILTER']
            case 'ACS':
                if 'CLEAR' not in header['FILTER1']:
                    filtername = header['FILTER1']
                elif 'CLEAR' not in header['FILTER2']:
                    filtername = header['FILTER2']
                else:
                    global_logger.error('No filter identified.')
        filters.append(filtername)
    filters = list(set(filters))
    filters.sort()
    if len(filters) < 2:
        global_logger.warning(f'{target} has data in fewer than 2 filters ({len(filters)} found). Skipping dolphot prep.')
        return None
    if verbose:
        global_logger.info(f'Filters found for {target}: {", ".join(filters)}')

    filterdrizimg = []
    filterexposures = []
    filterexptimes = []

    for i,filtername in enumerate(filters):
        filterexposures.append([])
        filterexptimes.append([])
        for imgpath in drizfilelist:
            imgfile = os.path.split(imgpath)[1]
            inx = imgfile.find('.fits')
            rootname = imgfile[:inx]
            hdu = fits.open(imgpath)
            header = hdu[0].header
            match instrument:
                case 'WFC3':
                    if filtername in header['FILTER']:
                        filterdrizimg.append(rootname)
                case 'ACS':
                    if filtername in header['FILTER1']:
                        filterdrizimg.append(rootname)
                    elif filtername in header['FILTER2']:
                        filterdrizimg.append(rootname)
        for imgpath in expfilelist:
            imgfile = os.path.split(imgpath)[1]
            inx = imgfile.find('.fits')
            rootname = imgfile[:inx]
            hdu = fits.open(imgpath)
            header = hdu[0].header
            match instrument:
                case 'WFC3':
                    if filtername in header['FILTER']:
                        filterexposures[i].append(rootname)
                        filterexptimes[i].append(header['EXPTIME'])
                case 'ACS':
                    if filtername in header['FILTER1']:
                        filterexposures[i].append(rootname)
                        filterexptimes[i].append(header['EXPTIME'])
                    elif filtername in header['FILTER2']:
                        filterexposures[i].append(rootname)
                        filterexptimes[i].append(header['EXPTIME'])

    # Central wavelength in nm from the filter name, e.g. "F814W" -> 814. The
    # longest-wavelength DRC is the reference image; the last alignment attempt
    # switches to the shortest-wavelength one.
    filterwavelengths = [int(filtername[1:4]) for filtername in filters]
    ref_longest = filterdrizimg[filterwavelengths.index(max(filterwavelengths))]
    ref_shortest = filterdrizimg[filterwavelengths.index(min(filterwavelengths))]

    if prep_needed:
        #Make photometry parameters file
        exposures = [filename for exps in filterexposures for filename in exps]
        text = [f"Nimg={2*len(exposures)}\n", f"img0_file={ref_longest}.chip1\n"]
        # Each FLC/FLT exposure occupies two consecutive image slots (chip1 and chip2),
        # so exposure i maps to img{2i+1} (chip1) and img{2i+2} (chip2).
        for i, filename in enumerate(exposures):
            text.append("img{0}_file={1}.chip1\nimg{0}_shift= 0 0\nimg{0}_xform= 1 0 0\n".format(2*i+1, filename))
            text.append("img{0}_file={1}.chip2\nimg{0}_shift= 0 0\nimg{0}_xform= 1 0 0\n".format(2*i+2, filename))
        with open(f'phot_pars_{instrument.upper()}_template') as f:
            text.append(f.read())
        text.append('\n')
        text.append(f"{instrument.upper()}useCTE = {1 if CTE else 0}\n")
        text.append(f"AlignIter={align_iter}\n")
        text.append("Align = 2\nRotate = 1\nUseWCS = 1\nAlignOnly = 1")
        _write_atomic(os.path.join(dolphot_dir, 'phot_pars'), ''.join(text))
        global_logger.info(f'Created photpars file for {target}.')

        #Run masking, split groups and calc sky. A failed command stops prep
        #without writing prep.done, so the next run starts it again.
        commands = []
        for i, filtername in enumerate(filters):
            commands.append(('masking', [f"{instrument.lower()}mask", f"-exptime={numpy.sum(filterexptimes[i])}",
                                         f"-ncombine={len(filterexptimes[i])}", f"{filterdrizimg[i]}.fits"]))
            commands += [('masking', [f"{instrument.lower()}mask", f"{filename}.fits"]) for filename in filterexposures[i]]
        for i, filtername in enumerate(filters):
            commands.append(('splitgroups', ["splitgroups", f"{filterdrizimg[i]}.fits"]))
            commands += [('splitgroups', ["splitgroups", f"{filename}.fits"]) for filename in filterexposures[i]]
        for i, filtername in enumerate(filters):
            commands.append(('calcsky', ["calcsky", f"{filterdrizimg[i]}.chip1", "15", "35", "-128", "2.25", "2.00"]))
            for filename in filterexposures[i]:
                for chip in range(1,3):
                    commands.append(('calcsky', ["calcsky", f"{filename}.chip{chip}", "15", "35", "-128", "2.25", "2.00"]))
        stage = None
        for step, command in commands:
            if step != stage:
                dolphot_logger.info(f'Running {step} for {target}.')
                stage = step
            rc = execute_command(command, dolphot_dir, dolphot_logger)
            if rc != 0:
                global_logger.error(f'{target}: {" ".join(command)} failed (return code {rc}); '
                                    f'prep will start again on the next run.')
                close_logger(dolphot_logger)
                return None
        subprocess.run(["touch", "prep.done"], cwd=dolphot_dir)
        global_logger.info(f'Prep completed for {target}.')

    #Run alignment
    align_success = os.path.isfile(os.path.join(dolphot_dir, "align.done"))
    if (not os.path.isfile(os.path.join(dolphot_dir, "align.done"))) and (not os.path.isfile(os.path.join(dolphot_dir, "align.failed"))):
        dolphot_logger.info(f'Running alignment for {target}.')
        # Escalation: Align = 2, 3 and 4 with the longest-wavelength reference, then
        # Align = 2 with the shortest-wavelength reference. phot_pars is set for
        # every attempt, including the first, so a restarted alignment doesn't carry
        # on from an interrupted run's settings.
        attempts = [(2, ref_longest), (3, ref_longest), (4, ref_longest), (2, ref_shortest)]
        for attempt, (align_level, ref_rootname) in enumerate(attempts, start=1):
            _set_alignment(dolphot_dir, ref_rootname, align_level)
            if attempt > 1:
                dolphot_logger.info(f'Re-running alignment (attempt {attempt}: Align = {align_level}, '
                                    f'reference {ref_rootname}).')
            align_success = align_dolphot(target, reduct_dir, dolphot_logger, instrument=instrument)
            if align_success:
                break
            dolphot_logger.info(f'Alignment attempt {attempt} failed.')

        if not align_success:
            # Last resort: the first attempt's settings again, judged by the precision
            # of each image's alignment instead (see ALIGN_MAX_PRECISION).
            align_level, ref_rootname = attempts[0]
            attempt = len(attempts) + 1
            _set_alignment(dolphot_dir, ref_rootname, align_level)
            dolphot_logger.info(f'Re-running alignment (attempt {attempt}: Align = {align_level}, '
                                f'reference {ref_rootname}), judged by its precision.')
            align_success = align_dolphot(target, reduct_dir, dolphot_logger, instrument=instrument,
                                          by_precision=True)
            if align_success:
                global_logger.info(f'{target}: alignment passed only the precision check '
                                   f'(attempt {attempt}).')
            else:
                dolphot_logger.info(f'Alignment attempt {attempt} failed.')

        if align_success:
            subprocess.run(["touch", "align.done"], cwd=dolphot_dir)
            dolphot_logger.info(f'Alignment completed successfully for {target}.')
            global_logger.info(f'Alignment completed successfully for {target}.')
        else:
            subprocess.run(["touch", "align.failed"], cwd=dolphot_dir)
            dolphot_logger.warning(f'Alignment checks failed for {target}. Manual alignment may be needed.')
            global_logger.warning(f'Alignment checks failed for {target}. Manual alignment may be needed.')

    #Close logger
    handlers = dolphot_logger.handlers[:] 
    for handler in handlers:
        handler.close()  
        dolphot_logger.removeHandler(handler)

    return align_success

def generate_fake_stars(target, reduct_dir, dolphot_logger, Nfake=200000,
                        filt_min=20, filt_max=30.5, col_min=-1.0, col_max=2.5):
    """Generate a fake-star input list for artificial star tests (ASTs).

    Calls the ``fakelist`` utility to write ``fakelist.dat`` in the dolphot
    reduction directory.  Requires at least two filters so that a meaningful
    input colour can be defined; uses the shortest and longest wavelength
    filters available.

    Parameters
    ----------
    target : str
        Target identifier.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    dolphot_logger : logging.Logger
        Logger for status messages.
    Nfake : int, optional
        Number of fake stars to inject.  Default is ``200000``.
    filt_min : float, optional
        Bright magnitude limit for the fake-star distribution.  Default is ``20``.
    filt_max : float, optional
        Faint magnitude limit for the fake-star distribution.  Default is ``30.5``.
    col_min : float, optional
        Blue colour limit (short minus long wavelength filter).  Default is ``-1.0``.
    col_max : float, optional
        Red colour limit.  Default is ``2.5``.
    """
    dolphot_logger.info(f'Generating fake stars for {target}.')

    dolphot_dir = os.path.join(reduct_dir,target)

    drizfilelist = glob.glob(os.path.join(dolphot_dir,'*drc.fits'))

    #Extract info from files headers
    filters = []
    instrument = None
    for imgpath in drizfilelist:
        hdu = fits.open(imgpath)
        header = hdu[0].header
        if 'ACS' in header['INSTRUME']:
            instrument = 'ACS'
        elif 'WFC3' in header['INSTRUME']:
            instrument = 'WFC3'
        else:
            global_logger.warning(f'Instrument not set. Fake stars failed for {target}.')
            return None
        match instrument:
            case 'WFC3':
                filtername = header['FILTER']
            case 'ACS':
                if 'CLEAR' not in header['FILTER1']:
                    filtername = header['FILTER1']
                elif 'CLEAR' not in header['FILTER2']:
                    filtername = header['FILTER2']
                else:
                    global_logger.error('No filter identified.')
        filters.append(filtername)
    filters = list(set(filters))
    filters.sort()

    if len(filters) > 1:
        global_logger.info(f'Fake stars will be generated for filters: {filters[0]} and {filters[-1]}.')
        command = ['fakelist', f'{target}_{instrument.lower()}', f'{instrument.upper()}_{filters[0]}', f'{instrument.upper()}_{filters[-1]}',
                   f'{filt_min}', f'{filt_max}', f'{col_min}', f'{col_max}', f'-nstar={Nfake}']
        fakelist_path = os.path.join(dolphot_dir, 'fakelist.dat')
        with open(fakelist_path + '.tmp', "w") as f:
            subprocess.run(command, cwd=dolphot_dir, stdout=f)
        os.replace(fakelist_path + '.tmp', fakelist_path)
    else:
        global_logger.error(f'There are not enough filters to generate fake stars.')

    return None

def run_dolphot(target, reduct_dir, fake_stars=False, verbose=False, iteration=None):
    """Execute dolphot photometry on an already-prepped target directory.

    Removes the ``AlignOnly`` parameter from ``phot_pars`` before running.
    When ``fake_stars=True``, writes a separate ``phot_pars_fake`` file that
    adds fake-star injection parameters, and calls ``generate_fake_stars`` to
    create the input list.

    Parameters
    ----------
    target : str
        Target identifier.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    fake_stars : bool, optional
        If ``True``, run dolphot with artificial star injection for ASTs.
        Default is ``False``.
    verbose : bool, optional
        Unused; reserved for future use.  Default is ``False``.
    iteration : int or None, optional
        When not ``None``, renames the ``.fake`` output file with a two-digit
        suffix (e.g. ``_01``) and touches ``fakestars_NN.done`` instead of
        ``fakestars.done``.  Used by ``--ast`` mode.  Default is ``None``.
    """
    dolphot_dir = os.path.join(reduct_dir,target)

    #Open log for dolphot run for this target
    dolphot_logger = make_logger(f"dolphot:{dolphot_dir}", filename=os.path.join(dolphot_dir, f"{target}_dolphot.log"),
                                 console=False)

    #Remove align only parameter
    with open(os.path.join(dolphot_dir,'phot_pars'), 'r') as file:
        lines = file.readlines()
    _write_atomic(os.path.join(dolphot_dir,'phot_pars'), ''.join(line for line in lines if "AlignOnly" not in line))

    if fake_stars:
        with open(os.path.join(dolphot_dir,'phot_pars'), 'r') as file:
            phot_pars_text = file.read()
        _write_atomic(os.path.join(dolphot_dir,'phot_pars_fake'), phot_pars_text + 'FakeStars = fakelist.dat\nRandomFake=1')

        generate_fake_stars(target, reduct_dir, dolphot_logger)

    #Set instrument
    instrument = None
    drizfilelist = glob.glob(os.path.join(dolphot_dir,'*drc.fits'))
    for imgpath in drizfilelist:
        hdu = fits.open(imgpath)
        header = hdu[0].header
        if 'ACS' in header['INSTRUME']:
            instrument = 'ACS'
        elif 'WFC3' in header['INSTRUME']:
            instrument = 'WFC3'
        else:
            global_logger.warning(f'Instrument not set. Dolphot failed for {target}.')
            return None

    #Run dolphot
    dolphot_logger.info(f'Running dolphot for {target}.')
    # For extra iterations, rename the original .fake to _00.fake before
    # dolphot runs so it is not overwritten.
    fake_base = os.path.join(dolphot_dir, f"{target}_{instrument.lower()}.fake")
    if fake_stars and iteration is not None:
        zero_fake = os.path.join(dolphot_dir, f"{target}_{instrument.lower()}_00.fake")
        if not os.path.isfile(zero_fake) and os.path.isfile(fake_base):
            os.rename(fake_base, zero_fake)

    if not fake_stars:
        command = ["dolphot", f"{target}_{instrument.lower()}", "-pphot_pars"]
    else:
        command = ["dolphot", f"{target}_{instrument.lower()}", "-pphot_pars_fake"]
    rc = execute_command(command, dolphot_dir, dolphot_logger)
    if rc != 0:
        dolphot_logger.error(
            f'Dolphot exited with return code {rc} for {target}. '
            f'No .done file written.')
        global_logger.error(f'Dolphot exited with return code {rc} for {target}.')
        return None
    dolphot_logger.info(f'Dolphot completed for {target}.')
    global_logger.info(f'Dolphot completed for {target}.')
    if not fake_stars:
        subprocess.run(["touch", "dolphot.done"], cwd=dolphot_dir)
    elif iteration is None:
        subprocess.run(["touch", "fakestars.done"], cwd=dolphot_dir)
    else:
        os.rename(fake_base,
                  os.path.join(dolphot_dir, f"{target}_{instrument.lower()}_{iteration:02d}.fake"))
        subprocess.run(["touch", f"fakestars_{iteration:02d}.done"], cwd=dolphot_dir)

    #Close logger
    handlers = dolphot_logger.handlers[:] 
    for handler in handlers:
        handler.close()  
        dolphot_logger.removeHandler(handler)

    return None
    


# Every target (HCNS and archival) whose data are newer than its photometry; rewritten on every run.
STALE_LIST = os.path.join(code_dir, 'HCNS_dolphot_stale.txt')


def _newer_data(path, dolphot_dir):
    """The data files (``*.fits`` in ``path``) modified after the target's photometry
    finished (``dolphot.done``), as ``(dolphot.done mtime, [(mtime, name), ...])``,
    newest first; ``None`` if the photometry hasn't finished or no file is newer."""
    done_file = os.path.join(dolphot_dir, 'dolphot.done')
    if not os.path.isfile(done_file):
        return None
    done_mtime = os.path.getmtime(done_file)
    newer = sorted(((os.path.getmtime(f), os.path.basename(f)) for f in glob.glob(os.path.join(path, '*.fits'))
                    if os.path.getmtime(f) > done_mtime), reverse=True)
    return (done_mtime, newer) if newer else None


def _check_stale(path, reduct_dir):
    """Log a warning if any input data file is newer than dolphot.done."""
    target = os.path.basename(path)
    if _newer_data(path, os.path.join(reduct_dir, target)):
        global_logger.warning(f'{target}: input data files are newer than dolphot.done. '
                              f'Run with --redo-stale to re-reduce it with the new data.')


def _write_stale_list():
    """Rewrite ``STALE_LIST`` with every target, HCNS and archival, whose data files
    are newer than its photometry, whichever kind of run this is. A target drops off
    once its photometry has been re-run. Returns the number of targets listed."""
    data_root = os.path.abspath(os.path.join(code_dir, '..', 'data'))
    targets = [p for p in sorted(glob.glob(os.path.join(data_root, '*')))
               if os.path.isdir(p) and os.path.basename(p) != 'archival']
    targets += [p for p in sorted(glob.glob(os.path.join(data_root, 'archival', '*', '*'))) if os.path.isdir(p)]
    stamp = lambda t: time.strftime('%Y-%m-%d %H:%M', time.localtime(t))
    rows = []
    for path in targets:
        rel = os.path.relpath(path, data_root)   # <target>, or archival/<prog>/<target>
        stale = _newer_data(path, os.path.join(reduction_root, rel))
        if stale:
            done_mtime, newer = stale
            files = ', '.join(name for _, name in newer[:3]) + (f' and {len(newer) - 3} more' if len(newer) > 3 else '')
            rows.append((rel, stamp(done_mtime), stamp(newer[0][0]), str(len(newer)), files))
    lines = ['# Targets whose data files are newer than their dolphot photometry (dolphot.done).',
             f'# Updated {time.strftime("%Y-%m-%d %H:%M")}. HCNS_dolphot.py rewrites this list on every run;',
             '# a target drops off once its photometry has been re-run.']
    hint = ('To re-reduce them with their new data, run HCNS_dolphot.py with --redo-stale (and with '
            '--archival --redo-stale for archival targets); their old reductions are moved to '
            '../reduction/stale_superseded/.')
    lines += ['# ' + line for line in textwrap.wrap(hint, 86)] + ['']
    if rows:
        header = ('target', 'photometry run', 'newest data', 'newer files', 'names')
        widths = [max(len(r[k]) for r in rows + [header]) for k in range(4)]
        for r in [header] + rows:
            lines.append('  '.join(v.ljust(w) for v, w in zip(r, widths)) + '  ' + r[4])
    else:
        lines.append('None: every target with photometry is up to date with its data.')
    tmp = f'{STALE_LIST}.{os.getpid()}.tmp'   # unique, as HCNS and archival runs may overlap
    with open(tmp, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    os.replace(tmp, STALE_LIST)
    return len(rows)


def _redo_stale(path, reduct_dir):
    """``--redo-stale``: if the target's data files are newer than its photometry,
    set its reduction aside with ``_supersede`` so it is reduced again from the
    start with the new data. Deleting only the step markers would not do: the
    images copied by the earlier prep would be reused. The reduction is kept, with
    a warning, if any exposure it used lacks the kind of file this run uses (FLT
    or FLC), as it could not be redone."""
    target = os.path.basename(path)
    dolphot_dir = os.path.join(reduct_dir, target)
    if not _newer_data(path, dolphot_dir):
        return
    kind = 'FLT' if CTE else 'FLC'
    missing = sorted(r for r in _exposures_used(dolphot_dir)
                     if not os.path.isfile(os.path.join(path, f'{r}_{kind.lower()}.fits')))
    if missing:
        global_logger.warning(f'{target}: data newer than its photometry, but {kind} files missing for '
                              f'{", ".join(missing)}; reduction kept.')
        return
    moved = _supersede(dolphot_dir, 'stale')
    global_logger.warning(f'{target}: data newer than its photometry; reduction moved to {" and ".join(moved)}, '
                          f'reducing it again with {kind} exposures.')


def _held(path):
    """``--hold-recent``: True (and logged) if the target's newest exposure ended
    less than ``args.hold_recent`` days ago, from the EXPEND keyword (MJD) of its
    FLC/FLT files, so its calibration is probably not final yet."""
    ends = []
    for f in glob.glob(os.path.join(path, '*_fl[ct].fits')):
        try:
            ends.append(float(fits.getval(f, 'EXPEND', 0)))
        except Exception:
            pass
    if not ends:
        return False
    newest = max(ends)
    age = time.time()/86400 + 40587 - newest   # days; MJD 40587 is the Unix epoch
    if age >= args.hold_recent:
        return False
    day = lambda mjd: time.strftime('%Y-%m-%d', time.gmtime((mjd - 40587)*86400))
    global_logger.info(f'{os.path.basename(path)}: held, as its newest exposure ({day(newest)}) is {age:.0f} '
                       f'days old; it will be processed from {day(newest + args.hold_recent)}.')
    return True


def _has(path, reduct_dir, marker):
    """True if ``marker`` (e.g. ``dolphot.done``) exists in the target's reduction directory."""
    return os.path.isfile(os.path.join(reduct_dir, os.path.basename(path), marker))


# What each step needs, used both by the workers and for the progress-bar totals.
def _needs_prep(path, reduct_dir):
    return not _has(path, reduct_dir, 'align.done') and not _has(path, reduct_dir, 'align.failed')

def _needs_photometry(path, reduct_dir):
    return _has(path, reduct_dir, 'align.done') and not _has(path, reduct_dir, 'dolphot.done')

def _needs_ast(path, reduct_dir):
    return _has(path, reduct_dir, 'dolphot.done') and not _has(path, reduct_dir, 'fakestars.done')

def _needs_extra_ast(path, reduct_dir, iteration):
    return _has(path, reduct_dir, 'dolphot.done') and not _has(path, reduct_dir, f'fakestars_{iteration:02d}.done')


def _prep_dolphot(path, data_dir, reduct_dir):
    """Joblib worker: prep dolphot for a single target if not already done.

    Skips if ``align.done`` or ``align.failed`` already exists in the target's
    reduction directory. Returns True if prep was run (for the progress bar).

    Parameters
    ----------
    path : str
        Full path to the target's raw data directory.
    data_dir : str
        Root data directory containing per-target raw-data subdirectories.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    """
    target = str(os.path.split(path)[1])

    if _has(path, reduct_dir, 'align.failed'):
        global_logger.warning(f'Dolphot prep for {target} already ran, but alignment failed. Skipping.')
    if not _needs_prep(path, reduct_dir):
        return False
    try:
        prep_dolphot(target, data_dir, reduct_dir, CTE=CTE)
    except Exception:
        global_logger.exception(f'Dolphot prep failed for {target}.')
    return True


def _run_dolphot_if_ready(path, reduct_dir, fake_stars=False):
    """Joblib worker: run dolphot on a target only if prerequisites are met.

    For a standard photometry run, requires ``align.done``.  For an AST run
    (``fake_stars=True``), requires ``dolphot.done`` and the absence of
    ``fakestars.done``. Returns True if dolphot was run (for the progress bar).

    Parameters
    ----------
    path : str
        Full path to the target's raw data directory.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    fake_stars : bool, optional
        If ``True``, run artificial star tests instead of normal photometry.
        Default is ``False``.
    """
    target = str(os.path.split(path)[1])

    if fake_stars:
        if not _needs_ast(path, reduct_dir):
            return False
        run_dolphot(target, reduct_dir, fake_stars=True)
        return True
    if not _has(path, reduct_dir, 'align.done'):
        global_logger.warning(f'Alignment incomplete for {target}. Skipping.')
    if not _needs_photometry(path, reduct_dir):
        return False
    run_dolphot(target, reduct_dir)
    return True


def _run_extra_ast_if_ready(path, reduct_dir, iteration):
    """Joblib worker: run one additional AST iteration if prerequisites are met.

    Requires ``dolphot.done``.  If the standard AST (``fakestars.done``) has
    not yet run, it is run first before proceeding with the extra iteration.
    Skips if ``fakestars_{iteration:02d}.done`` already exists. Returns True if
    the iteration was run (for the progress bar).

    Parameters
    ----------
    path : str
        Full path to the target's raw data directory.
    reduct_dir : str
        Root reduction directory containing per-target subdirectories.
    iteration : int
        Iteration number (1--9); controls the output ``.fake`` filename suffix
        and the ``fakestars_NN.done`` marker written on completion.
    """
    if not _needs_extra_ast(path, reduct_dir, iteration):
        return False   # photometry not finished, or this iteration already done
    target = os.path.basename(path)
    if _needs_ast(path, reduct_dir):
        run_dolphot(target, reduct_dir, fake_stars=True)
    run_dolphot(target, reduct_dir, fake_stars=True, iteration=iteration)
    return True


def _progress(desc, total, unit='target'):
    """A progress bar over ``total`` jobs. It is only shown when the output is a
    terminal (``disable=None``), so redirected output and the logs are unchanged,
    and not at all when there is nothing to do."""
    return tqdm(total=total, desc=desc, unit=unit, file=sys.stdout, disable=None if total else True,
                dynamic_ncols=True,
                bar_format='{desc}: {n_fmt}/{total_fmt} {unit}s |{bar}| {elapsed} elapsed, ETA {remaining}')


def _run_all(func, jobs, bar):
    """Run ``func(*job)`` for every job, up to ``N_CPU`` at a time in threads (the
    work is done by dolphot subprocesses), and advance ``bar`` each time a job that
    had work to do finishes (``func`` returns True). Each target appears at most
    once in ``jobs``, so no two threads share a target's log."""
    for did_work in Parallel(n_jobs=N_CPU, prefer='threads', return_as='generator_unordered')(
            delayed(func)(*job) for job in jobs):
        if did_work:
            bar.update(1)


# The dolphot tools this script runs. They are called by name, so the versions used
# are whichever come first on the PATH.
DOLPHOT_TOOLS = ['dolphot', 'acsmask', 'wfc3mask', 'splitgroups', 'calcsky', 'fakelist']


def _log_dolphot_tools():
    """Log the full path of each dolphot tool on the PATH (and where it links to),
    with a warning if any is missing or they come from different directories."""
    tool_dirs = set()
    for name in DOLPHOT_TOOLS:
        path = shutil.which(name)
        if path is None:
            global_logger.warning(f'{name} not found on the PATH.')
            continue
        real = os.path.realpath(path)
        tool_dirs.add(os.path.dirname(real))
        global_logger.info(f'Using {name}: {path}' + (f' (links to {real})' if real != path else ''))
    if len(tool_dirs) > 1:
        global_logger.warning(f'The dolphot tools come from different directories: {", ".join(sorted(tool_dirs))}.')


#Execute functions
if args.archival:
    _log_filename = "HCNS_dolphot_archival.log"
elif args.ast:
    _log_filename = "HCNS_dolphot_ast.log"
else:
    _log_filename = "HCNS_dolphot.log"
global_logger = make_logger("global", filename=_log_filename)

N_CPU = args.ncpu
# FLC exposures (CTE-corrected by the STScI pipeline, useCTE = 0) by default;
# FLT exposures with dolphot's own CTE correction (useCTE = 1) with --flt.
CTE = args.flt
if args.ast:
    global_logger.info("Extra ASTs use each target's existing parameter file (FLT or FLC as it was reduced).")
    if args.hold_recent is not None:
        global_logger.info('--hold-recent is not used with --ast.')
else:
    global_logger.info('Using FLT exposures with dolphot\'s CTE correction (--flt).' if CTE else
                       'Using FLC exposures (CTE-corrected by the STScI pipeline).')
    if args.hold_recent is not None:
        global_logger.info(f'Holding targets observed less than {args.hold_recent:g} days ago (--hold-recent).')
_log_dolphot_tools()

# The list of targets with data newer than their photometry, here and again at the end of the run.
_write_stale_list()

if args.archival:
    prog_dirs =sorted(d for d in glob.glob(os.path.join(data_dir, '*')) if os.path.isdir(d))
    # Flatten (path, reduct_dir) across all archival projects so dolphot can
    # run simultaneously across projects, not just within a single one --
    # most archival programs have only 1-2 targets, which previously left
    # most CPUs idle while that program's single job ran alone before moving
    # on to the next project.
    all_path_reduct = []
    for prog_dir in prog_dirs:
        prog_id = os.path.basename(prog_dir)
        this_reduct_dir = os.path.abspath(os.path.join(code_dir, '..', 'reduction', 'archival', prog_id))
        os.makedirs(this_reduct_dir, exist_ok=True)
        for path in glob.glob(os.path.join(prog_dir, '*')):
            all_path_reduct.append((path, this_reduct_dir))

    if args.ast:
        total = sum(_needs_extra_ast(path, rdir, it) for it in range(1, 10) for path, rdir in all_path_reduct)
        with _progress('Extra ASTs', total, unit='run') as bar:
            for iteration in range(1, 10):
                global_logger.info(f'Running extra AST iteration {iteration:02d} across all archival programs.')
                bar.set_description_str(f'Extra ASTs (iteration {iteration}/9)')
                _run_all(_run_extra_ast_if_ready, [(path, rdir, iteration) for path, rdir in all_path_reduct], bar)
    else:
        if args.hold_recent is not None:
            all_path_reduct = [(path, rdir) for path, rdir in all_path_reduct if not _held(path)]
        for path, rdir in all_path_reduct:
            if args.redo_stale:
                _redo_stale(path, rdir)
            _check_image_type(path, rdir)
        global_logger.info('Running dolphot prep across all archival programs.')
        with _progress('Prep', sum(_needs_prep(path, rdir) for path, rdir in all_path_reduct)) as bar:
            _run_all(_prep_dolphot, [(path, os.path.dirname(path), rdir) for path, rdir in all_path_reduct], bar)
        global_logger.info('Running dolphot across all archival programs.')
        for path, rdir in all_path_reduct:
            _check_stale(path, rdir)
        with _progress('Photometry', sum(_needs_photometry(path, rdir) for path, rdir in all_path_reduct)) as bar:
            _run_all(_run_dolphot_if_ready, [(path, rdir, False) for path, rdir in all_path_reduct], bar)
        global_logger.info('Running ASTs across all archival programs.')
        with _progress('ASTs', sum(_needs_ast(path, rdir) for path, rdir in all_path_reduct)) as bar:
            _run_all(_run_dolphot_if_ready, [(path, rdir, True) for path, rdir in all_path_reduct], bar)

elif args.ast:
    paths = [p for p in glob.glob(os.path.join(data_dir, "*"))
             if os.path.isdir(p) and os.path.basename(p) != 'archival']
    total = sum(_needs_extra_ast(path, reduct_dir, it) for it in range(1, 10) for path in paths)
    with _progress('Extra ASTs', total, unit='run') as bar:
        for iteration in range(1, 10):
            global_logger.info(f'Running extra AST iteration {iteration:02d}.')
            bar.set_description_str(f'Extra ASTs (iteration {iteration}/9)')
            _run_all(_run_extra_ast_if_ready, [(path, reduct_dir, iteration) for path in paths], bar)

else:
    #Prep dolphot
    global_logger.info(f'Running dolphot prep for all downloaded targets.')
    paths = [p for p in glob.glob(os.path.join(data_dir, "*"))
             if os.path.isdir(p) and os.path.basename(p) != 'archival']
    if args.hold_recent is not None:
        paths = [p for p in paths if not _held(p)]

    for path in paths:
        if args.redo_stale:
            _redo_stale(path, reduct_dir)
        _check_image_type(path, reduct_dir)
    with _progress('Prep', sum(_needs_prep(path, reduct_dir) for path in paths)) as bar:
        _run_all(_prep_dolphot, [(path, data_dir, reduct_dir) for path in paths], bar)

    #Run dolphot
    global_logger.info(f'Running dolphot for all downloaded targets.')

    for path in paths:
        _check_stale(path, reduct_dir)
    with _progress('Photometry', sum(_needs_photometry(path, reduct_dir) for path in paths)) as bar:
        _run_all(_run_dolphot_if_ready, [(path, reduct_dir, False) for path in paths], bar)

    #Run ASTs
    global_logger.info(f'Running ASTs for all available targets.')

    with _progress('ASTs', sum(_needs_ast(path, reduct_dir) for path in paths)) as bar:
        _run_all(_run_dolphot_if_ready, [(path, reduct_dir, True) for path in paths], bar)

n_stale = _write_stale_list()
global_logger.info(f'{n_stale} target(s) with data newer than their photometry, listed in {STALE_LIST}.')