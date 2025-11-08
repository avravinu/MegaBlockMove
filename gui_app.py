"""gui_app.py

Minimal Tkinter GUI for interactive OCR:
- Select multiple image files
- Choose output directory
- Configure language and deskew option
- Convert with a single click

Notes:
- PaddleOCR is initialized on the first conversion to avoid slow startup on
  app launch; subsequent conversions reuse the same model instance.

 UX and design considerations:
 - Simplicity first: a single window, minimal controls, sensible defaults.
 - Responsiveness: the UI updates a status label between steps; for very
   large batches, a progress bar/threading could be added later.
 - Safety: outputs are written under the chosen folder with a fixed suffix
   to avoid overwriting existing files.
 - Validation: basic checks ensure files are selected and output directory
   exists; errors per-file are reported via dialogs without aborting others.
 - Language: the language field is a free text entry that passes directly to
   PaddleOCR; "en" is the default. Invalid codes will surface as init errors.
"""
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

from ocr_engine import init_ocr, process_one


def launch_gui(default_lang: str = "en"):
    """Launch the Tkinter GUI application.

    Parameters
    ----------
    default_lang : str, optional
        Default PaddleOCR language code prefilled in the language field.

    Behavior
    --------
    - Lets users pick one or more image files and an output directory.
    - Initializes the OCR engine on first conversion and reuses it.
    - Processes files sequentially, updating a status message per file.

    Limitations
    -----------
    - Long-running conversions block the UI thread; consider threading or
      asyncio for heavier workloads or showing a determinate progress bar.
    - No persistence of last-used folders; easy to add with a small config.
    """
    root = tk.Tk()
    root.title("Image to Code OCR (PaddleOCR)")
    root.geometry("640x360")

    selected_files = []
    out_dir_var = tk.StringVar(value=str(Path.cwd() / "out"))
    lang_var = tk.StringVar(value=default_lang)
    deskew_var = tk.BooleanVar(value=False)

    def choose_files():
        """Open a file dialog to add image files to the session list."""
        files = filedialog.askopenfilenames(
            title="Select image files",
            filetypes=[
                ("Images", ".png .jpg .jpeg .bmp .tif .tiff .webp"),
                ("All files", "*.*"),
            ],
        )
        if files:
            selected_files.clear()
            selected_files.extend([Path(f) for f in files])
            lst.delete(0, tk.END)
            for f in selected_files:
                lst.insert(tk.END, str(f))

    def choose_out_dir():
        """Choose where the .txt outputs will be written."""
        d = filedialog.askdirectory(title="Choose output folder")
        if d:
            out_dir_var.set(d)

    def convert():
        """Run OCR on the selected files and write outputs.

        Errors are shown per-file without aborting the entire batch.
        The status label gives a lightweight sense of progress.
        """
        if not selected_files:
            messagebox.showwarning("No files", "Please select image files first.")
            return
        out_dir = Path(out_dir_var.get())
        out_dir.mkdir(parents=True, exist_ok=True)

        class Args:
            pass

        args = Args()
        args.lang = lang_var.get()
        args.deskew = deskew_var.get()
        args.suffix = "_ocr"
        try:
            status_label.config(text="Initializing OCR...", fg="blue")
            root.update_idletasks()
            ocr = init_ocr(args.lang)
        except Exception as e:
            messagebox.showerror("OCR Error", f"Failed to initialize OCR: {e}")
            return
        ok = 0
        for p in selected_files:
            status_label.config(text=f"Processing: {p.name}", fg="blue")
            root.update_idletasks()
            try:
                process_one(p, out_dir, args, ocr)
                ok += 1
            except Exception as e:
                messagebox.showerror("Process Error", f"{p}: {e}")
        status_label.config(text=f"Done. Converted {ok}/{len(selected_files)} file(s).", fg="green")

    frm = tk.Frame(root, padx=12, pady=12)
    frm.pack(fill=tk.BOTH, expand=True)

    tk.Button(frm, text="Select Images", command=choose_files).grid(row=0, column=0, sticky="w")
    tk.Button(frm, text="Choose Output", command=choose_out_dir).grid(row=0, column=1, sticky="w", padx=6)
    tk.Label(frm, text="Output:").grid(row=1, column=0, sticky="e", pady=(8, 2))
    tk.Entry(frm, textvariable=out_dir_var, width=60).grid(row=1, column=1, columnspan=2, sticky="we", pady=(8, 2))

    tk.Label(frm, text="Language:").grid(row=2, column=0, sticky="e")
    tk.Entry(frm, textvariable=lang_var, width=10).grid(row=2, column=1, sticky="w")
    tk.Checkbutton(frm, text="Deskew", variable=deskew_var).grid(row=2, column=2, sticky="w")

    lst = tk.Listbox(frm, height=10)
    lst.grid(row=3, column=0, columnspan=3, sticky="nsew", pady=(8, 2))
    frm.grid_columnconfigure(1, weight=1)
    frm.grid_rowconfigure(3, weight=1)

    tk.Button(frm, text="Convert", command=convert).grid(row=4, column=0, sticky="w", pady=(8, 0))
    status_label = tk.Label(frm, text="", anchor="w")
    status_label.grid(row=4, column=1, columnspan=2, sticky="we", pady=(8, 0))

    root.mainloop()

