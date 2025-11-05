# Segmentation Annotator — README

A desktop GUI for fast polygon-based instance annotation with optional SAM-assisted selection, progress tracking, and deterministic workload splitting across multiple annotators.

---

## 1) Overview

This app lets you:

* Open a folder of images and navigate them quickly.
* Draw polygon masks (click-to-vertex or “freehand”) with full vertex editing, multi-selection, undo/redo, and deletion.
* Use **Segment Anything (SAM)** prompts (box and positive/negative dots) to auto-segment, then convert results into polygons.
* Save **instance masks** (`*_inst.png`, 16-bit IDs) and corresponding **binary masks** (`*_mask.png`) per image.
* Create **sessions (“settings”)** that sample images by groups, shard work across N annotators deterministically, and track progress. 

---

## 2) Installation

### 2.1. Python & packages

* Python 3.10+ recommended.
* Install dependencies:

  ```bash
  pip install PyQt6 opencv-python numpy
  ```
* (Optional, for SAM) Install PyTorch (CUDA or CPU) per your system, then:

  ```bash
  pip install git+https://github.com/facebookresearch/segment-anything.git
  ```

  You will also need a SAM checkpoint (`.pth`, e.g., `sam_vit_b.pth`). The app loads it from the toolbar.

### 2.2. Project layout

folder tree:

```
.
├─ main.py
├─ ui/
│  ├─ main_window.py
│  ├─ main_window_media.py
│  ├─ main_window_annot_sam.py
│  ├─ image_view.py
│  └─ app.py        # creates QApplication and shows MainWindow (not shown here)
├─ utils/
│  ├─ annot_core.py
│  ├─ session_settings.py
│  ├─ GroupPickerDialog.py
│  └─ _CheckableCombo.py
└─ sam/
   └─ backend.py    # SAM wrapper (class SamEngine)
```

> Notes
> • `main.py` imports and runs `ui.app.main()` which should create the Qt application and show the `MainWindow`.
> • The code references `annotation/polygon_item.py` and `annotation/vertices.py` helper classes for polygon items and vertex handles. Ensure these exist in your project; they provide the editable polygon item and small vertex-markers used by the UI. 

---

## 3) Launching

From the project root:

```bash
python -m main
```

`main.py` calls `ui.app.main()`, which should instantiate `MainWindow`.

---

## 4) Supported image formats & default input

Supported extensions: `.png, .jpg, .jpeg, .bmp, .tif, .tiff`. The app contains a list-caching utility and a **default input directory** that you may override in the GUI (“Input” browse).

---

## 5) The Main Window — What’s where

* **Top toolbars**:

  * **Main**: choose **Input** & **Output** folders; `Random Image`, `Open…`, `Save Mask`, `Clear Anns`, `Fit`, `Reset Zoom`.
  * **Groups/Settings**: open the **Groups…** dialog; view current **Setting** badge; **Progress bar**; **Masks: x/y** coverage for your shard.
  * **Navigation**: `◀ Prev` / `Next ▶`, and the **editable i/N** (jump to index). Also shows per-image **Mask: ✓/✗**.
  * **SAM**: select SAM checkpoint, choose prompt mode (`Box`, `+Dot`, `−Dot`), **Clear Prompts**, plus drawing/selection tools (`Select`, `Annotate`, `Freehand`, `Pan`, `Delete Selected`, `Undo`, `Redo`, `Edit Vertices`).

* **Central canvas**: the image, a semi-transparent **SAM overlay** (red), your **polygons**, and **vertex handles** when editing. 

---

## 6) Basic workflow

1. **Pick folders**

   * Click **Input** to select your image directory.
   * Click **Output** to select where masks should be saved.

2. **Open an image**

   * Use `Random Image` or `Open…`.
   * The app displays the image; a blank SAM overlay item is prepared. If SAM is loaded, the RGB is bound for predictions.

3. **Annotate** (two ways)
   **A. Manual polygons**

   * Toggle **Annotate**. Click to add vertices.
   * Close the polygon by clicking near the first vertex (or double-click; see below).
   * Use **Freehand** for draw-as-you-move; click to start/stop.

   **B. SAM-assisted selections**

   * Load a SAM checkpoint (`.pth`) via **Browse…** in the SAM toolbar.
   * Choose **Box**, draw a rectangle; or place **+Dot / −Dot** prompts. The app predicts and overlays a red mask.
   * Each prediction is converted to one or more polygons (contours), **all sharing a single new instance ID** for that selection, so multiple selections can coexist while preserving identity.

4. **Save**

   * Click **Save Mask** to write:

     * `*_inst.png` (16-bit instance ID per pixel)
     * `*_mask.png` (8-bit binary mask)
   * If a **Setting** is active, the image is marked **done**, progress updates, and it disappears from the “remaining” list.

---

## 7) Tools & behavior in detail

### 7.1 Manual polygons

* **Create**: Toggle **Annotate**; click to add points.

  * If you click near the first vertex (within tolerance), the polygon closes automatically.
  * In **Freehand**, click to start tracing; move the mouse; click again to finish — the path is converted to a polygon.

* **Edit vertices**:

  * Select exactly one polygon and press **E** (or toggle **Edit Vertices**), then drag cyan dots to move vertices.
  * **Ctrl+Click** on the canvas to **insert** a vertex at the clicked position.
  * **Delete** to remove the currently selected vertex; **Backspace** removes the last point when still drawing. 

* **Selection & deletion**:

  * Toggle **Select** to select polygons (use Ctrl for multi-select).
  * Click **Delete Selected** or press **Delete** to remove selected polygon(s).

* **Undo/Redo**:

  * **Undo** removes last point while drawing, or removes last-added polygon.
  * **Redo** re-adds the last undone polygon.

* **Pan/Zoom**:

  * Hold **Space** (or toggle **Pan**) to drag the view; scroll wheel to zoom. **Fit** and **Reset Zoom** are in the toolbar. 

### 7.2 SAM-assisted selections

* **Checkpoint & device**: The **SAM engine** auto-selects `cuda` if available, else `cpu`. You must supply a valid `.pth` checkpoint (ViT-B/L/H).

* **Prompts**:

  * **Box**: draw a rectangle; the temporary box is removed immediately after prediction.
  * **+Dot / −Dot**: left-click to place; dots are movable and selectable (you can delete selected dots). Moving a dot triggers a re-prediction.

* **Overlay & conversion to polygons**:

  * The red overlay updates after each prompt change.
  * The current mask is converted into contours; each part above area threshold (`min_area=30`) becomes a polygon, **all tagged with the same instance ID** for that selection.

* **Multiple selections & identity**:

  * New SAM selections no longer clear older ones—previous polygons remain selected so you can keep building up a multi-object selection without losing prior instance IDs.

---

## 8) Saving outputs

Click **Save Mask**:

* **Instance mask** (`*_inst.png`): 16-bit, where each polygon’s pixels have its **instance ID** (1..65535). The app persists each polygon’s ID both as a Qt item datum and attribute to ensure stable saving.

* **Binary mask** (`*_mask.png`): 8-bit (`255` where instance>0, else `0`).

The status bar confirms save and the per-image **Mask: ✓/✗** badge updates.

---

## 9) Sessions (“Settings”), grouping, & workload split

### 9.1 Grouping by name

Use **Groups…** to scan the input folder and form **groups** using an `A_B_C_…` naming heuristic (e.g., `A1_1_1_…`). It builds keys like `A1_1_1` (from positions 0,2,3) and sorts groups/files sensibly.

### 9.2 Picking images per group

Within **Groups…** you can:

* Select multiple groups via a **checkable combo** (shows “N selected”).
* Choose **Images per group** (evenly sampled; e.g., `k=1 → middle`, `k=2 → first/last`, `k≥3 → linspace`).
* Optionally **limit #groups** to use (even selection across groups). 

### 9.3 Create or load a setting

* **New setting name** (optional; auto-named if blank).
* Or **Load existing setting** from a dropdown.
* Define **Total users (N)** and **Your user # (1..N)** to shard the assigned images. The app uses a deterministic hash (`sha1 % N`) on **relative paths** to produce stable, cross-machine splits. 

### 9.4 What gets saved

Settings are stored as JSON under **`.annotsessions/`**:

```json
{
  "name": "...",
  "input_dir": "...",
  "selected_groups": [...],
  "images_per_group": 5,
  "groups_to_use": 0,
  "assigned_rel": ["sub/dir/img1.png", ...],
  "total_users": 2,
  "user_no": 1,
  "shard_rel": ["sub/dir/img1.png", ...],   // this user's images
  "done_rel": ["sub/dir/img1.png", ...]     // auto-updates on Save
}
```

Relative paths are normalized (lowercase, forward slashes) for consistency across machines.

### 9.5 Progress & coverage

* The **progress bar** shows **done / total** for your shard.
* The **Setting** badge shows name and `user u/N`.
* **Masks: x/y** counts how many images in your shard already have a saved mask in the output folder (useful when collaborating).

> Tip: With an active setting, the image list shows **remaining** images (shard minus `done_rel`). Use the editable **i/N** to jump within the **full shard (including done)**. 

---

## 10) Navigation & the editable i/N

* `◀ Prev` / `Next ▶` move within the **remaining** list by default.
* The **i/N** field (in the Navigation toolbar) is **editable**; press **Enter** to jump to absolute index **within the full basis**:

  * With a setting → **full shard (including done)**
  * Without a setting → **all images in the input folder**.

The validator updates dynamically to the current `N`, and going out of range will prompt you with the allowed interval.

---

## 11) Keyboard & mouse cheatsheet

* **Annotate**: Click to add vertices; click near first vertex to close; **Double-click** also finishes. **Backspace** removes last vertex while drawing. **Esc** cancels current drawing.
* **Freehand**: Click to start, move to trace, click to stop.
* **Select**: Click to select; **Ctrl+Click** toggles multi-select. **Delete** removes selected polygons.
* **Edit vertices**: Press **E** to toggle; **Ctrl+Click** inserts a vertex. Drag cyan dots to move. **Delete** removes selected vertex. 
* **Pan/Zoom**: **Space** to pan; mouse wheel to zoom; **Fit** and **Reset Zoom** in toolbar. 
* **Undo/Redo**: standard shortcuts supported.

---

## 12) Troubleshooting

* **SAM not available / ImportError**: install `segment-anything` and PyTorch; provide a valid checkpoint (`.pth`). Device auto-selects `cuda` if available.
* **No images found**: ensure the Input folder is correct; supported formats are listed above. The app uses a simple directory listing with a small cache (`.listcache`). 
* **Groups… shows 0 groups**: your filenames may not match the `A_B_C_...` pattern; either rename or select all images without using groups.
* **Masks not counting toward coverage**: the coverage badge checks for presence of `*_mask.png` or `*_inst.png` in the Output folder for images in your shard.

---

## 13) Developer notes

* **SAM backend**: `sam/backend.py` wraps Facebook’s `segment-anything` predictor, unions predictions over prompts, and returns a boolean mask. The app picks the highest-score mask on multi-mask output or the first mask otherwise.
* **SAM items**: `SamRectItem` (rubber-band box, auto-removed post-prediction) and `SamDotItem` (positive/negative, draggable; re-predicts on release).
* **ImageView**: central view handling pan/zoom, mode switching, vertex-insert on **Ctrl+Click**, SAM prompt placement, rubber-band box, and prompt deletion.
* **MainWindow**: toolbars, actions, status, i/N wiring, badges, and integration of Media + Annot/SAM mixins. Saves both instance and binary masks; updates session progress.
* **MediaMixin**: input/output browsing, image list building (respecting session shard & done), image loading (QPixmap fallback), RGB prep for SAM, and overlay slot.
* **AnnotSamMixin**: polygon logic, freehand mode, selection, undo/redo, vertex editing, SAM prompt flows, panel toggles, and **mask→contours→polygons** conversion with per-selection instance IDs (and preservation of previous selections).
* **annot\_core.py**: grouping logic, even sampling helpers, list-cache, geometry (segment intersection, near-point), path builders, and rasterization utilities.
* **session\_settings.py**: durable JSON store under `.annotsessions/`; **deterministic sharding** via `sha1 % total_users`; normalize relpaths; mark done on save.
* **GroupPickerDialog** + **\_CheckableCombo**: multi-select groups (checkable combo with live “N selected”), sampling parameters, load/create setting, and workload split controls. 

---

## 14) Typical multi-annotator flow

1. Place all images in a shared **Input** directory accessible by all annotators (same relative paths).
2. One person defines a **Setting** in **Groups…** (select groups, images per group).
3. Each annotator chooses the same Setting **name**, sets **Total users = N**, and picks their own **User #**.
4. Everyone points to the **same Output** folder (or separate outputs, if preferred).
5. As each person saves masks, the **progress** and **Masks: x/y** update per shard.
6. If someone reopens the app elsewhere (different PC), the shard remains identical thanks to hash-based splitting on normalized relative paths. 

---

## 15) Versioning Detail

The previous git version in .git has app without group sectioning part
---

If there is any problem contact abdullatauqir@gmail.com