"""aifs_lens: attention-head diagnostics of the AIFS mappers (encoder and decoder).

    models/     load each model (one adapter for each: single, ens), checkpoint versions
    steps/      the analysis steps: capture, encoder, decoder, forecast, and their helpers
    plotting/   the figures, and the replot of figures from saved plot data
    run/        the command line, the step runner, and the HTML report
    utils/      the spherical-harmonic transform (for the spectra)
    data.py     the download of the ECMWF analyses

Run the pipeline with ``python run_diagnostics.py run --dates ...``; see README.md.
"""
