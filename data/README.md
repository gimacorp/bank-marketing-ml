# Dataset provenance

**Bank Marketing**, UCI Machine Learning Repository. Creators: Sérgio Moro,
Paulo Cortez and Paulo Rita. Dataset citation:
[Moro, Rita & Cortez (2014), DOI 10.24432/C5K306](https://doi.org/10.24432/C5K306).

- Repository: <https://archive.ics.uci.edu/dataset/222/bank+marketing>
- Source download: <https://archive.ics.uci.edu/static/public/222/bank+marketing.zip>
- Selected nested release: `bank-additional.zip`.
- Included files: the unmodified `bank-additional-full.csv` and
  `bank-additional-names.txt` supplied by that release.
- License: [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
  Attribution is retained here, in the main README and in the notebook.
- The project MIT license applies to original code and documentation; the dataset
  retains its separate CC BY 4.0 license.

## Release identity

The **full additional** file contains 41,188 contacts and 20 predictors plus `y`.
UCI documents row ordering from May 2008 to November 2010. The dataset landing
page also describes other Bank Marketing variants with different dimensions;
this repository consistently uses the full additional release.

CSV SHA-256:

```text
74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8
```

`python -m bank_marketing verify` verifies the CSV and recorded-reference checksums.
The raw files remain unchanged. Feature construction happens in the pipeline.

## Prediction point and caveats

Subscription is predicted immediately before the recorded call. `duration` is
excluded. Planned channel, calendar and attempt count are treated as available.
The released macro indicators are assumed available; historical publication lags
and revisions require additional verification before deployment.

Complete per-contact dates and customer identifiers are absent. The study is
conditional on the bank's observed contact-selection policy.

The dictionary describes `pdays=999` as a no-previous-contact sentinel. Observed
rows can combine that value with `previous > 0`. The project therefore names the
indicator `pdays_recorded`, reports exact interval conditions, and audits the
count-based history group separately. The release leaves the recording mechanism
unresolved.

Associated article: Moro, Cortez & Rita (2014), *A data-driven approach to predict
the success of bank telemarketing*, Decision Support Systems 62, 22–31.
<https://doi.org/10.1016/j.dss.2014.03.001>
