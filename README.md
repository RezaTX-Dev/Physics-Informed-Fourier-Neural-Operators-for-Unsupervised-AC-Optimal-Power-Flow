# Physics-Informed Fourier Neural Operators for Unsupervised AC Optimal Power Flow with Augmented Lagrangian Training

By R. M. Yousefi and A. S. Dobakhshari, Faculty of Engineering, University of Guilan. This static site presents the article overview, methodology figure, manuscript-reported benchmark results, and an in-browser view/download of the accompanying simulation code. It uses HTML, CSS, and a small script to display Python as text; it does not run simulations.

## GitHub Pages setup

1. Put `index.html`, `code.html`, `styles.css`, `assets/`, and `code/` at the root of your GitHub repository.
2. In the repository, open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, select the `main` branch and `/(root)`, then save.
4. Wait for Pages to finish deploying; GitHub will show the published URL in the Pages settings.

The page uses relative links, so it works at a GitHub Pages project URL. GitHub Pages only serves the Python file; it does not execute it. The paper reports one training seed and 6,000 held-out scenarios per system. The uploaded script's defaults differ from the paper protocol, so do not assume they reproduce the reported tables without aligning data and settings.
