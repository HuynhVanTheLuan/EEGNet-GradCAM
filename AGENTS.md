# EEGNet + Grad-CAM Research Project

## Core rule for repository language

- Never use timeline task codes, milestone numbers, or other schedule-specific shorthand in repository files, including code, comments, filenames, paths, configuration, tests, documentation, and commit messages.
- Use clear, descriptive names for the actual functionality so readers can understand it without the external timeline. Keep timeline-to-code mapping in the timeline or conversation only. Technical identifiers with established meanings are allowed.

## Tools and datasets

- Use Python, PyTorch, MNE-Python, scikit-learn and pandas.
- Use CHB-MIT as the main dataset and Siena for external validation on unseen patients.
- Preserve the EEGNet architecture unless I explicitly approve changes.

## Data and preprocessing

- Document preprocessing, including the planned 0.5–40 Hz bandpass filter and 4-second windows with 0.5-second stride at 256 Hz.
- Prevent patient-level data leakage between training, validation and testing. Siena external validation must use patients unseen during development.
- Ask for approval before changing preprocessing or data splits.

## Experiments and evaluation

- Record random seeds, configurations and experiment results for reproducibility.
- Evaluate sensitivity, specificity, F1-score and accuracy. Do not rely on accuracy alone.
- Treat sensitivity >= 80%, CHB-MIT F1 >= 0.75 and Siena F1 >= 0.65 as research targets, not achieved results.
- Never fabricate experimental results.
- Ask for approval before changing loss functions, thresholds or evaluation protocols.

## Safety and data handling

- Follow dataset licenses, access conditions and applicable privacy requirements; use only authorized CHB-MIT and Siena data.
- Keep patient identifiers and sensitive data out of source control, reports, logs and externally shared outputs. Use pseudonymous patient IDs for split tracking.
- Do not upload EEG recordings or patient-level data to external services unless explicitly authorized.
- Check recordings and annotations for missing, malformed or inconsistent data; document exclusions and reasons.
- Treat model outputs and Grad-CAM visualizations as research artifacts, not clinical diagnoses or validated explanations for individual care.

## Reproducibility details

- Record Python and dependency versions, hardware, code revision, dataset version/source, full configuration and random seeds for each run.
- Save pseudonymous patient-level split assignments and preprocessing parameters with each experiment.
- Record the selected model checkpoint, decision threshold and metric calculation details for each reported result; include sample/patient counts and metric aggregation method.
- Enable deterministic execution where practical, and document operations or hardware limitations that prevent bit-for-bit reproducibility.
- Label failed and incomplete runs clearly; distinguish them from completed experiments and never present targets as measured results.
