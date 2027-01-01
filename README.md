# Flu, COVID and RSV forecasts for Canada

Weekly forecasts for the two challenges of the [AI4Casting Hub](https://4castinghub.uoguelph.ca/challenge-guidelines) at the University of Guelph.
Sister project of [flusight-locale-models](https://github.com/kawrydav/flusight-locale-models) and
[covid-locale-models](https://github.com/kawrydav/covid-locale-models), which forecast for the US.

**Status:** both challenges are ready, first forecasts planned for January 2, 2027.

| | `ontario-beds` | `canada-labs` |
|---|---|---|
| Predicts | Hospital beds occupied | Percent of lab tests that are positive |
| Places | Ontario and its 6 health regions | Canada, 10 provinces, 3 territories |
| Hub | [hospitalization-forecast](https://github.com/ai4castinghub/hospitalization-forecast) | [rvdss-forecast](https://github.com/ai4castinghub/rvdss-forecast) |

Both cover flu, COVID and RSV, for the current week and the next three, as 7 quantiles. Forecasts are due on Saturdays at 11:30 PM Toronto time,
until May 29, 2027. New data comes out on Friday mornings and runs through the Saturday before.

## No ready-made forecasting models

We decided on December 29, 2026 not to use pretrained, general-purpose forecasting models such as Amazon's Chronos. Anyone can run those as they
are. These forecasts are meant to come from our own choice and combination of data, clues, corrections and models, all trained here on data about
respiratory viruses. Standard building blocks such as regression, LightGBM and PyTorch are used, but nothing that arrives already trained. In tests
of the Ontario beds in December 2026, mixing in Chronos-2 or Chronos-3 also made the forecast worse over the past two years; for the lab tests, Chronos-2
made no clear difference, and the test of Chronos-3 was not finished.

## Files

| File | What it does |
|---|---|
| `challenges.toml` | Settings of both challenges: places, targets, quantiles, season, shares of the five models |
| `localecanada/data.py` | Downloads and reads the target data |
| `localecanada/cleaning.py`, `known-errors.csv` | Replaces missing or clearly wrong numbers with the previous week's |
| `localecanada/clues.py` | What the models see: beds, admissions and lab positivity |
| `localecanada/models/blend.py` | The blend of five models, ported from the US flu model |
| `localecanada/ontario.py`, `labs.py` | Download and prepare the inputs of each challenge |
| `localecanada/projection.py` | Our own estimate for Ontario numbers that are not out yet |
| `us-positivity.csv` | US lab positivity by region, extra places for the labs model to learn from |
| `localecanada/download.py` | Downloads files, trying again after network trouble |
| `past-labs.csv` | Lab positivity in Canada in past seasons, a fixed copy |
| `localecanada/training.py` | Trains the blend; for COVID, two versions that are averaged |
| `localecanada/europe.py`, `europe-covid-positivity.csv` | COVID lab positivity in 22 European countries, extra places for the labs model |
| `localecanada/network.py`, `us-admissions.csv` | Neural networks, half of the forecast in both challenges; also learn from beds and admissions in the US states and Scotland, and from labs in the US and Europe |
| `localecanada/us_beds.py`, `us-beds.csv` | Hospital beds in the US states, extra places for the beds model to learn from |
| `localecanada/scotland.py`, `scotland.csv` | Hospital beds, admissions and lab positivity in Scotland's health boards, more extra places for the beds model |
| `localecanada/weekly.py`, `hub_pr.py` | The weekly job: make the forecast, send it to the hub as a pull request |
| `localecanada/submission.py` | Writes and checks a file in the hubs' format |
| `localecanada/scoring.py` | The hubs' score |
| `hub/` | Our model descriptions for the hubs |
| `forecasts/` | Forecasts we sent, one folder per challenge |

## Use

Needs Python 3.11 or newer.

    pip install -e ".[dev]"
    python -m localecanada update      # download the latest data
    pytest                             # run the tests

## Weekly forecasts

On Fridays and Saturdays GitHub runs `python -m localecanada weekly` many times (`.github/workflows/weekly.yml`). Once a
challenge's numbers for the past week are out, it saves one forecast in `forecasts/`, which is never changed afterwards, and sends it to that hub as a pull
request from the fork named in `challenges.toml`. If the update has not come by Saturday 4 PM Toronto time (holidays), it forecasts from the newest numbers there are.
The newest week comes from each hub's target data, which is updated on Fridays. The hub's files with all seasons follow only on Monday. Ontario's total number of beds for flu and COVID usually rises by about 1% after
its first Friday, so the newest week is raised by that much. The regions, RSV and the lab tests show no steady change.
Sending needs a GitHub token with `public_repo` access, saved as the repository secret `CANADA_PR_TOKEN`.

    python -m localecanada weekly --practice practice   # rehearse, sends nothing

**How each forecast was made** is kept in `forecasts/records/`, one file per forecast (`localecanada/record.py`, since December 29, 2026): the version of the code,
all settings, the software versions, fingerprints (SHA-256) of the forecast and of the downloaded inputs, and what the job printed, such as whether
the neural network was used. The inputs themselves are not copied there.

## Data

The data belongs to Public Health Ontario and the Public Health Agency of Canada. It is downloaded from the hubs when needed and not stored here, except for past seasons of
lab positivity: `past-labs.csv` is a copy of numbers from the *Respiratory Virus Detections in Canada* reports of the Public Health Agency of Canada
([source](https://www.canada.ca/en/public-health/services/surveillance/respiratory-virus-detections-canada.html)), as collected by the
[AI4Casting Hub](https://github.com/ai4castinghub/rvdss-forecast) (MIT License). It is an unofficial copy, for non-commercial use, not made with or endorsed
by the Agency. Changes: only percent positive is kept, for 2023-25 worked out from the counts of tests, and a few mistyped dates are left out.
`us-positivity.csv` (NREVSS and FluView) and `us-beds.csv` and `us-admissions.csv` (NHSN) come from the CDC, US federal data in the public domain.
`europe-covid-positivity.csv`: dataset provided by ECDC based on data provided by public health authorities, scientific institutes or health care
providers in the relevant reporting countries and/or by WHO ([source](https://github.com/EU-ECDC/Respiratory_viruses_weekly_data)). Changes made: see `localecanada/europe.py`.
`scotland.csv`: source Public Health Scotland, [Viral Respiratory Diseases (Including Influenza and COVID-19) Data in Scotland](https://www.opendata.nhs.scot/dataset/viral-respiratory-diseases-including-influenza-and-covid-19-data-in-scotland),
licensed under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). Changes made: see `localecanada/scotland.py`.

### Corrections

`known-errors.csv` lists every number in the sources that we replaced by hand: which one, what the source says, what we use instead (the week before),
why, and since when. The downloaded files and `past-labs.csv` keep the source's number; the correction is made each time the data is read
(`localecanada/cleaning.py`), so deleting a line undoes it. The git history of the file shows every change. A number is only listed if it
cannot be right; odd but possible ones, such as jumps in places with few tests, stay as they are.

## License

The code is released under the [MIT License](LICENSE).
