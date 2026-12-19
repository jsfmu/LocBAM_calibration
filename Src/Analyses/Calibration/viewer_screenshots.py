"""Screenshots of the 3D calibration viewer, raw vs calibrated, with headless Google Chrome.

The viewer (build_3d_viewer.py) is a static page; this script writes a temporary copy of its index.html
that sets the viewer state (layers, Raw/Calibrated, shell threshold, camera) from the URL, opens it in
headless Chrome, saves a screenshot, crops it to the 3D scene, and deletes the temporary copy.

For each case it writes to --out:
  viewer_<case>_<layer>_<raw|cal>.png      single cropped screenshot
  viewer_<case>_raw_vs_cal.png             2 x 2 panel: rows = layer, columns = raw | calibrated

Layers:
  conf   "Confidence on true organ": the true organ's surface coloured by p(true class) just inside it
         (magma, 0 = missed / unsure, 1 = confident). Shows where calibration lowers confidence.
  shell  "Probability shell p >= t" at t = --level: the region the model would call each class at that
         cut-off. Shows the tradeoff: at a fixed cut-off the calibrated tumor shell is smaller.

  python Src/Analyses/Calibration/viewer_screenshots.py --viewer Data/cache/851c43ca5339/viewer3d \
      --cases case_00281 case_00531 --out Doc/results/calibrated_vs_raw/screenshots
"""
import argparse
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--viewer", required=True, help="folder holding the built viewer's index.html")
ap.add_argument("--cases", nargs="+", required=True)
ap.add_argument("--layers", nargs="+", default=["conf", "shell"], choices=["conf", "shell"])
ap.add_argument("--level", default="0.5", choices=["0.1", "0.25", "0.5", "0.75", "0.9"])
ap.add_argument("--chrome", default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
ap.add_argument("--size", default="1600,1000")
ap.add_argument("--out", required=True)
a = ap.parse_args()
viewer, out = Path(a.viewer).resolve(), Path(a.out)
out.mkdir(parents=True, exist_ok=True)
W, H = (int(v) for v in a.size.split(","))
SIDE = 300  # width of the viewer's side panel in px

# Runs after the viewer's own script and before the case data (loaded asynchronously) arrives.
STATE = """<script>
(function () {
  const q = new URLSearchParams(location.search);
  if (q.get("layers")) S.layers = new Set(q.get("layers").split(","));
  if (q.get("probs")) S.probs = q.get("probs");
  if (q.get("level")) S.level = q.get("level");
  if (q.get("noplanes")) S.planes.axial.on = false;
  buildPanel();
})();
</script>
"""
src = (viewer / "index.html").read_text()
tmp = viewer / "_screenshot_state.html"
tmp.write_text(src.replace("</body>", STATE + "</body>"))

LABEL = {"conf": "Confidence on true organ", "shell": f"Probability shell p ≥ {a.level}"}
try:
    with tempfile.TemporaryDirectory() as prof:
        for cid in a.cases:
            for layer in a.layers:
                for probs in ("raw", "cal"):
                    png = out / f"viewer_{cid}_{layer}_{probs}.png"
                    url = f"{tmp.as_uri()}?layers={layer}&probs={probs}&level={a.level}#{cid}"
                    subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--use-angle=swiftshader",
                                    "--enable-unsafe-swiftshader", "--allow-file-access-from-files",
                                    "--hide-scrollbars", f"--window-size={W},{H}", "--virtual-time-budget=30000",
                                    f"--user-data-dir={prof}", f"--screenshot={png}", url],
                                   check=True, capture_output=True)
                    im = Image.open(png)
                    im.crop((SIDE + 30, int(H * 0.24), W, int(H * 0.83))).save(png)
                    print("wrote", png)

            fig, axs = plt.subplots(len(a.layers), 2, figsize=(10, 2.6 * len(a.layers)), squeeze=False)
            for r, layer in enumerate(a.layers):
                for c, (probs, name) in enumerate([("raw", "Raw (T = 1)"), ("cal", "Calibrated (per-class T)")]):
                    ax = axs[r, c]
                    ax.imshow(Image.open(out / f"viewer_{cid}_{layer}_{probs}.png"))
                    ax.set_title(f"{name}: {LABEL[layer]}", fontsize=9)
                    ax.axis("off")
            fig.suptitle(f"{cid}", fontsize=10)
            if "conf" in a.layers:
                fig.text(0.5, 0.005, "Confidence colour (magma): dark = unsure / missed, light = confident.  "
                         "Shell colours: kidney orange, tumor blue, cyst purple.", ha="center", fontsize=7.5)
            plt.tight_layout(rect=(0, 0.02, 1, 0.97))
            fig.subplots_adjust(hspace=0.22)
            fig.savefig(out / f"viewer_{cid}_raw_vs_cal.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
            print("wrote", out / f"viewer_{cid}_raw_vs_cal.png")
finally:
    tmp.unlink(missing_ok=True)
