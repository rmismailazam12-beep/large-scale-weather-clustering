# Publish the weather clustering portfolio — Windows

1. Extract the ZIP and open the extracted `large-scale-weather-clustering` folder in VS Code (README and requirements should be visible in the root).
2. Open Terminal > New Terminal. In PowerShell, run one command at a time:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

3. To rerun the full study, extract your original assignment archive, copy **one** original `minute_weather.csv` into this project's `data` folder, and run:

    .\.venv\Scripts\python.exe -m weather_clustering.experiment --output runs/reproduction

The default full study tests K=1–100, so allow it to finish. A quicker trial is:

    .\.venv\Scripts\python.exe -m weather_clustering.experiment --max-k 20 --search-size 3000 --main-size 10000 --score-size 1000 --ward-size 1000 --output runs/quick

These commands use a different output folder so the verified portfolio figures are preserved. The quick trial uses different sample sizes and will give different results. Both `data/` and `runs/` are ignored by Git. You can publish the verified results without rerunning the full dataset locally, but run the tests.

4. Visit https://github.com/new. Create an empty repository named `large-scale-weather-clustering` (public if you have permission to share the coursework). Do not initialize with a README, .gitignore or license. Add a license only after choosing one you have the right to grant.

5. Confirm your project folder with `Get-Location`. Git can reveal your configured email; if desired, configure your GitHub noreply email locally before committing. Run:

    git init
    git branch -M main
    git add .
    git diff --cached --stat

Review the staged filenames. The raw and processed datasets, virtual environment and ZIP files must not be staged. Then:

    git commit -m "Publish large-scale weather clustering project"
    git remote add origin https://github.com/rmismailazam12-beep/large-scale-weather-clustering.git
    git push -u origin main

If the remote already exists or has a conflicting history, do not force-push. Ask for help instead.

6. Verify the repository page: https://github.com/rmismailazam12-beep/large-scale-weather-clustering. Check the Actions tab for actual CI status.

7. Add the repository to LinkedIn Featured using the title **Large-Scale Weather Data Clustering | Unsupervised ML**.

Suggested description: "An educational unsupervised-learning study using 1.59 million weather records. The pipeline cleans and standardizes full-dataset features, then uses bounded samples to compare K-Means initialization, search K=1–100, evaluate silhouette scores and compare Ward hierarchical clustering with K-Means++. Includes reproducible results, visualizations and automated tests. Portfolio refactoring was AI-assisted."
