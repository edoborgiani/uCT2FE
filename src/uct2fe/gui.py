"""Tkinter GUI: fill in parameters, press Run."""

from __future__ import annotations

import queue
import sys
import threading
import traceback
from pathlib import Path
from tkinter import BooleanVar, StringVar, Text, Tk, filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from . import __version__
from .config import AXES, OUTPUT_UNITS, Config


def templates_dir() -> Path:
    """Folder holding the bundled Abaqus header/footer templates."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    return base / "templates" if (base / "templates").is_dir() else Path(__file__).parent / "templates"


# (key, label, kind, options, tooltip)
TABS = {
    "Input / Output": [
        ("input_nrrd", "µCT volume (.nrrd)", "open", "NRRD|*.nrrd", "Required input volume."),
        ("mask_nrrd", "Segmentation mask (optional)", "open", "NRRD|*.nrrd",
         "Leave empty to segment with the iso value."),
        ("output_dir", "Output folder", "dir", None, "Relative = inside the input's folder. Empty = input folder."),
        ("output_name", "Output base name (optional)", "str", None, "Empty = input file name."),
    ],
    "Segmentation": [
        ("iso_value", "Iso value (threshold)", "float", None, "Used only without a mask file."),
        ("downsample_factor", "Downsample factor", "int", None, "Integer >= 1; higher = coarser, faster."),
        ("island_min_voxels", "Min island size (voxels)", "int", None,
         "Disconnected parts smaller than this are removed."),
        ("roi", "ROI [x0 x1 y0 y1 z0 z1]", "roi", None, "All zeros = full volume; 0 upper bound = to the end."),
    ],
    "Alignment & supports": [
        ("rotation", "Align specimen by end centroids", "bool", None, ""),
        ("align_axis", "Alignment axis", "choice", AXES, ""),
        ("align_fraction", "End fraction for centroids", "float", None, "e.g. 0.1 = 10 % of slices at each end."),
        ("size_blocks", "Support block thickness (voxels)", "int", None, "0 = no support blocks."),
    ],
    "Meshing": [
        ("smoothing_iterations", "Surface smoothing iterations", "int", None, "Laplacian smoothing."),
        ("tetgen_options", "TetGen options", "str", None, "e.g. pq1.2a1.0"),
    ],
    "Material law": [
        ("density_a", "Density coefficient a", "float", None, "ρ = a·HU² + b·HU"),
        ("density_b", "Density coefficient b", "float", None, ""),
        ("modulus_c", "Modulus coefficient c", "float", None, "E = c·ρⁿ"),
        ("modulus_exp", "Modulus exponent n", "float", None, ""),
        ("poisson_ratio", "Poisson's ratio", "float", None, ""),
        ("support_hu", "Support block HU", "float", None, ""),
        ("support_density", "Support block density (g/cm³)", "float", None, ""),
        ("support_modulus", "Support block E (MPa)", "float", None, ""),
    ],
    "Export": [
        ("binning_tolerance", "Material binning tolerance", "float", None, "0.01 = elements within 1 % share a material."),
        ("output_units", "Node coordinate units", "choice", OUTPUT_UNITS,
         "voxel = downsampled voxel indices (as the notebook); mm = physical size."),
        ("inp_header", "Abaqus header template (optional)", "open", "Text|*.txt;*.inp", ""),
        ("inp_footer", "Abaqus footer template (optional)", "open", "Text|*.txt;*.inp", ""),
        ("save_stl", "Save surface STL", "bool", None, ""),
        ("save_vtk", "Save VTK with element properties", "bool", None, ""),
    ],
}


class App:
    def __init__(self, root: Tk):
        self.root = root
        root.title(f"uCT2FE {__version__} – µCT to finite element model")
        root.geometry("820x720")
        root.minsize(700, 560)
        self.vars: dict[str, object] = {}
        self.msgs: "queue.Queue[tuple[str, object]]" = queue.Queue()
        self.worker: threading.Thread | None = None

        top = ttk.Frame(root, padding=8)
        top.pack(fill="both", expand=True)

        nb = ttk.Notebook(top)
        nb.pack(fill="x")
        for tab, items in TABS.items():
            frame = ttk.Frame(nb, padding=10)
            frame.columnconfigure(1, weight=1)
            nb.add(frame, text=tab)
            for row, item in enumerate(items):
                self._add_field(frame, row, *item)
            if tab == "Material law":
                self._add_formula_panel(frame, len(items))

        bar = ttk.Frame(top, padding=(0, 8))
        bar.pack(fill="x")
        ttk.Button(bar, text="Load config…", command=self.load_config).pack(side="left")
        ttk.Button(bar, text="Save config…", command=self.save_config).pack(side="left", padx=4)
        ttk.Button(bar, text="Use default Abaqus templates", command=self.use_templates).pack(side="left")
        ttk.Button(bar, text="Reset defaults", command=lambda: self.set_config(Config())).pack(side="left", padx=4)
        self.run_btn = ttk.Button(bar, text="▶  Run", command=self.start)
        self.run_btn.pack(side="right")

        self.progress = ttk.Progressbar(top, maximum=1.0)
        self.progress.pack(fill="x")
        self.log_box = ScrolledText(top, height=16, font=("Consolas", 9), state="disabled")
        self.log_box.pack(fill="both", expand=True, pady=(6, 0))

        self.set_config(Config())
        self._update_formula()
        root.after(100, self._poll)

    # ---------------------------------------------------------------- fields
    def _add_field(self, parent, row, key, label, kind, opts, tip):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=3, padx=(0, 10))
        if kind == "bool":
            var = BooleanVar()
            ttk.Checkbutton(parent, variable=var).grid(row=row, column=1, sticky="w")
        else:
            var = StringVar()
            if kind == "choice":
                ttk.Combobox(parent, textvariable=var, values=list(opts), state="readonly", width=10).grid(
                    row=row, column=1, sticky="w")
            else:
                ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew")
            if kind in ("open", "dir"):
                ttk.Button(parent, text="Browse…", command=lambda v=var, k=kind, o=opts: self._browse(v, k, o)).grid(
                    row=row, column=2, padx=(4, 0))
        if tip:
            ttk.Label(parent, text=tip, foreground="gray").grid(row=row, column=3, sticky="w", padx=(8, 0))
        self.vars[key] = (var, kind)

    # ------------------------------------------------------- formula panel
    def _add_formula_panel(self, parent, row):
        """Typeset material law with the current coefficients, plus a worked example."""
        box = ttk.LabelFrame(parent, text="Material law with current values", padding=8)
        box.grid(row=row, column=0, columnspan=4, sticky="ew", pady=(12, 0))
        bg = ttk.Style().lookup("TFrame", "background") or "SystemButtonFace"
        self.formula = Text(box, height=3, width=60, relief="flat", bg=bg, font=("Cambria", 13),
                            wrap="none", cursor="arrow")
        self.formula.tag_configure("var", font=("Cambria", 13, "italic"))
        self.formula.tag_configure("sup", font=("Cambria", 9), offset=7)
        self.formula.tag_configure("unit", font=("Cambria", 11), foreground="gray")
        self.formula.pack(fill="x")

        ex = ttk.Frame(box)
        ex.pack(fill="x", pady=(6, 0))
        ttk.Label(ex, text="Example: HU =").pack(side="left")
        self.example_hu = StringVar(value="23103")
        ttk.Entry(ex, textvariable=self.example_hu, width=10).pack(side="left", padx=4)
        self.example_out = ttk.Label(ex, text="")
        self.example_out.pack(side="left", padx=(6, 0))

        self.example_hu.trace_add("write", lambda *_: self._update_formula())
        for key in ("density_a", "density_b", "modulus_c", "modulus_exp", "poisson_ratio"):
            self.vars[key][0].trace_add("write", lambda *_: self._update_formula())

    @staticmethod
    def _num(x: float):
        """Number as text segments, using a·10ⁿ notation for very large/small values."""
        if x == 0 or 1e-3 <= abs(x) < 1e5:
            return [(f"{x:g}", "")]
        mant, exp = f"{x:.3e}".split("e")
        mant = mant.rstrip("0").rstrip(".")
        sup = (str(int(exp)).replace("-", "−"), "sup")
        return [("10", ""), sup] if mant == "1" else [(f"{mant}·10", ""), sup]

    def _term(self, coef: float, first: bool):
        """Signed coefficient segments: '−3·10⁻⁶' / ' + 2' / '2' when first."""
        segs = self._num(abs(coef))
        if coef < 0:
            return [(" − " if not first else "−", "")] + segs
        return ([] if first else [(" + ", "")]) + segs

    def _update_formula(self):
        if not hasattr(self, "formula"):
            return
        try:
            a, b, c, n, nu = (float(self.vars[k][0].get()) for k in
                              ("density_a", "density_b", "modulus_c", "modulus_exp", "poisson_ratio"))
        except ValueError:
            a = None
        lines = []
        if a is None:
            lines.append([("Enter numeric coefficients to see the law.", "unit")])
        else:
            hu = [("HU", "var")]
            lines.append([("ρ", "var"), (" = ", "")] + self._term(a, True) + [(" · ", "")] + hu
                         + [("2", "sup")] + self._term(b, False) + [(" · ", "")] + hu
                         + [("      [g/cm³]", "unit")])
            lines.append([("E", "var"), (" = ", "")] + self._num(c) + [(" · ", ""), ("ρ", "var"),
                         (f"{n:g}", "sup"), ("      [MPa]", "unit")])
            lines.append([("ν", "var"), (" = ", ""), (f"{nu:g}", "")])
        self.formula.configure(state="normal")
        self.formula.delete("1.0", "end")
        for i, segs in enumerate(lines):
            for text, tag in segs:
                self.formula.insert("end", text, tag or ())
            if i < len(lines) - 1:
                self.formula.insert("end", "\n")
        self.formula.configure(state="disabled")

        try:
            x = float(self.example_hu.get())
            rho = a * x * x + b * x
            e = c * rho ** n if rho > 0 else 0.0
            self.example_out.configure(text=f"→   ρ = {rho:.4g} g/cm³,   E = {e:.4g} MPa")
        except (TypeError, ValueError, OverflowError):
            self.example_out.configure(text="")

    def _browse(self, var, kind, opts):
        if kind == "dir":
            path = filedialog.askdirectory()
        else:
            name, pattern = opts.split("|")
            path = filedialog.askopenfilename(filetypes=[(name, pattern), ("All files", "*.*")])
        if path:
            var.set(path)

    # --------------------------------------------------------------- config
    def set_config(self, cfg: Config):
        for key, value in cfg.to_dict().items():
            var, kind = self.vars[key]
            if kind == "bool":
                var.set(bool(value))
            elif kind == "roi":
                var.set(" ".join(str(int(v)) for v in value))
            else:
                var.set("" if value is None else str(value))

    def get_config(self) -> Config:
        data = {}
        for key, (var, kind) in self.vars.items():
            raw = var.get()
            try:
                if kind == "bool":
                    data[key] = bool(raw)
                elif kind == "int":
                    data[key] = int(float(raw))
                elif kind == "float":
                    data[key] = float(raw)
                elif kind == "roi":
                    data[key] = [int(v) for v in raw.replace(",", " ").split()]
                else:
                    data[key] = raw.strip() or None
            except ValueError:
                raise ValueError(f"Invalid value for '{key}': {raw!r}") from None
        data["tetgen_options"] = data["tetgen_options"] or ""
        return Config.from_dict(data)

    def load_config(self):
        path = filedialog.askopenfilename(filetypes=[("Config", "*.json")])
        if path:
            try:
                self.set_config(Config.load(path))
                self.log(f"Loaded config {path}")
            except Exception as exc:  # noqa: BLE001
                messagebox.showerror("Load config", str(exc))

    def save_config(self):
        try:
            cfg = self.get_config()
        except ValueError as exc:
            messagebox.showerror("Save config", str(exc))
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Config", "*.json")])
        if path:
            cfg.save(path)
            self.log(f"Saved config {path}")

    def use_templates(self):
        d = templates_dir()
        self.vars["inp_header"][0].set(str(d / "inp_header.txt"))
        self.vars["inp_footer"][0].set(str(d / "inp_footer.txt"))

    # ------------------------------------------------------------------ run
    def log(self, text: str):
        self.log_box.configure(state="normal")
        self.log_box.insert("end", text + "\n")
        self.log_box.see("end")
        self.log_box.configure(state="disabled")

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            cfg = self.get_config()
            cfg.validate()
        except ValueError as exc:
            messagebox.showerror("Invalid parameters", str(exc))
            return
        self.run_btn.configure(state="disabled")
        self.progress["value"] = 0
        self.log("=" * 70)
        self.worker = threading.Thread(target=self._work, args=(cfg,), daemon=True)
        self.worker.start()

    def _work(self, cfg: Config):
        try:
            from .pipeline import run

            res = run(cfg, log=lambda m: self.msgs.put(("log", m)), progress=lambda p: self.msgs.put(("progress", p)))
            self.msgs.put(("done", res))
        except Exception as exc:  # noqa: BLE001
            self.msgs.put(("log", traceback.format_exc()))
            self.msgs.put(("error", exc))

    def _poll(self):
        try:
            while True:
                kind, payload = self.msgs.get_nowait()
                if kind == "log":
                    self.log(str(payload))
                elif kind == "progress":
                    self.progress["value"] = payload
                elif kind == "done":
                    self.run_btn.configure(state="normal")
                    messagebox.showinfo(
                        "Finished",
                        f"{payload.n_elements} elements, {payload.n_materials} materials.\n\n"
                        + "\n".join(str(p) for p in payload.outputs.values()),
                    )
                elif kind == "error":
                    self.run_btn.configure(state="normal")
                    messagebox.showerror("Pipeline failed", str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self._poll)


def main():
    root = Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
