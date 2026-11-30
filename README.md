# PI-FNO Methodology

A small, responsive, static website that explains the PI-FNO workflow and displays the methodology figure. It uses plain HTML and CSS, has no build step, and needs no backend or database.

## GitHub Pages setup

1. Put `index.html`, `styles.css`, and the `assets/` folder at the root of a GitHub repository.
2. In the repository, open **Settings → Pages**.
3. Under **Build and deployment**, choose **Deploy from a branch**, select the `main` branch and `/(root)`, then save.
4. Wait for Pages to finish deploying; GitHub will show the published URL in the Pages settings.

The package's image reference is relative (`assets/pi-fno-methodology.png`), so it works both at a GitHub Pages project URL and at a custom root.
