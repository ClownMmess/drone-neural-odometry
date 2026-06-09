import os
import sys
import math
import threading
import logging
from io import BytesIO
from typing import Tuple

import cv2
import requests
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import onnxruntime as ort

# ==========================================
# Logging Configuration
# ==========================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("GroundStation")

def get_resource_path(relative_path: str) -> str:
    """Gets absolute path to resource, works for dev and for PyInstaller."""
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)

# ==========================================
# Core Math & Geospatial Utilities
# ==========================================
def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[int, int]:
    """Converts GPS coordinates to Map Tile coordinates (Web Mercator)."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    x = int((lon_deg + 180.0) / 360.0 * n)
    y = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return x, y

def num2deg(xtile: int, ytile: int, zoom: int) -> Tuple[float, float]:
    """Converts Map Tile coordinates back to GPS coordinates."""
    n = 2.0 ** zoom
    lon_deg = xtile / n * 360.0 - 180.0
    lat_rad = math.atan(math.sinh(math.pi * (1 - 2 * ytile / n)))
    lat_deg = math.degrees(lat_rad)
    return lat_deg, lon_deg

def pixel_to_gps(px_x: int, px_y: int, img_w: int, img_h: int, tl_lat: float, tl_lon: float, br_lat: float, br_lon: float) -> Tuple[float, float]:
    """Linearly interpolates pixel coordinates into GPS coordinates based on bounding box."""
    lon = tl_lon + (px_x / img_w) * (br_lon - tl_lon)
    lat = tl_lat - (px_y / img_h) * (tl_lat - br_lat)
    return lat, lon

# ==========================================
# GUI Application Main Class
# ==========================================
class GroundStationApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("UAV Ground Station: Offline AI-Map Generator")
        self.root.geometry("1100x750")
        
        self.stitched_image: Image.Image = None
        self.zoom_level = 17
        self.map_scale = 1.0
        
        # Bounding box cache
        self.real_tl_lat = 0.0
        self.real_tl_lon = 0.0
        self.real_br_lat = 0.0
        self.real_br_lon = 0.0

        self._build_ui()

    def _add_clipboard_support(self, entry: tk.Entry) -> None:
        """Adds right-click context menu for Copy/Paste operations."""
        menu = tk.Menu(entry, tearoff=0)
        menu.add_command(label="Cut", command=lambda: entry.event_generate("<<Cut>>"))
        menu.add_command(label="Copy", command=lambda: entry.event_generate("<<Copy>>"))
        menu.add_command(label="Paste", command=lambda: entry.event_generate("<<Paste>>"))

        def show_context_menu(event):
            menu.tk_popup(event.x_root, event.y_root)

        entry.bind("<Button-3>", show_context_menu)

    def _build_ui(self) -> None:
        """Constructs the sidebar controls and the main map canvas."""
        # --- Sidebar Panel ---
        left_frame = tk.Frame(self.root, width=300, padx=15, pady=15, bg="#f5f5f5")
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        tk.Label(left_frame, text="Flight Zone Bounding Box", font=("Helvetica", 12, "bold"), bg="#f5f5f5").pack(pady=10)

        # Coordinates Inputs
        labels_defaults = [
            ("Top Latitude (North):", "55.7558"),
            ("Left Longitude (West):", "37.6173"),
            ("Bottom Latitude (South):", "55.7500"),
            ("Right Longitude (East):", "37.6250")
        ]
        
        self.entries = {}
        for text, default in labels_defaults:
            tk.Label(left_frame, text=text, bg="#f5f5f5").pack(anchor="w")
            entry = tk.Entry(left_frame, font=("Helvetica", 10))
            entry.insert(0, default)
            entry.pack(fill=tk.X, pady=4)
            self._add_clipboard_support(entry)
            self.entries[text] = entry

        # Grid Density Selector
        tk.Label(left_frame, text="Extraction Grid Density:", font=("Helvetica", 10, "bold"), bg="#f5f5f5").pack(anchor="w", pady=(15, 2))
        self.combo_density = ttk.Combobox(left_frame, values=[
            "Low (Fastest, 448px step)",
            "Medium (Balanced, 224px step)",
            "High (Dense, 112px step)",
            "Maximum (Slowest, 56px step)"
        ], state="readonly", font=("Helvetica", 9))
        self.combo_density.current(1)
        self.combo_density.pack(fill=tk.X, pady=5)

        # Action Buttons
        self.btn_preview = tk.Button(left_frame, text="1. Fetch Satellite Map", bg="#007acc", fg="white", font=("Helvetica", 10, "bold"), command=self.start_preview)
        self.btn_preview.pack(fill=tk.X, pady=20, ipady=6)
        
        self.btn_generate = tk.Button(left_frame, text="2. Generate VNS Database", bg="#28a745", fg="white", font=("Helvetica", 10, "bold"), state=tk.DISABLED, command=self.start_generation)
        self.btn_generate.pack(fill=tk.X, pady=5, ipady=6)
        
        self.progress = ttk.Progressbar(left_frame, orient="horizontal", mode="determinate")
        self.progress.pack(fill=tk.X, pady=15)
        
        self.status_label = tk.Label(left_frame, text="Awaiting input...", fg="#666666", bg="#f5f5f5")
        self.status_label.pack()

        # Author Signature
        self.author_label = tk.Label(left_frame, text="© Pavel Krivoshapkin | KubGU", font=("Helvetica", 10, "italic"), fg="#8c8c8c", bg="#f5f5f5")
        self.author_label.pack(side=tk.BOTTOM, pady=20)

        # --- Main Map Canvas ---
        right_frame = tk.Frame(self.root, bg="#1e1e1e")
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self.canvas = tk.Canvas(right_frame, bg="#1e1e1e", cursor="hand2", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.canvas.bind("<MouseWheel>", self._zoom_map)
        self.canvas.bind("<ButtonPress-1>", self._start_pan)
        self.canvas.bind("<B1-Motion>", self._do_pan)
        self.canvas.bind("<Configure>", self._on_resize)

    # --- Canvas Interactions ---
    def _start_pan(self, event):
        self.canvas.scan_mark(event.x, event.y)

    def _do_pan(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def _zoom_map(self, event):
        if not self.stitched_image: return
        if event.delta > 0 and self.map_scale < 5.0:
            self.map_scale *= 1.2
        elif event.delta < 0 and self.map_scale > 0.1:
            self.map_scale /= 1.2
        self._display_image()

    def _on_resize(self, event):
        if self.stitched_image and self.map_scale == 1.0: 
            self._fit_to_screen()

    def _fit_to_screen(self):
        c_w, c_h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.map_scale = min(c_w / self.stitched_image.width, c_h / self.stitched_image.height) * 0.95
        self._display_image()

    def _display_image(self):
        if not self.stitched_image: return
        nw, nh = int(self.stitched_image.width * self.map_scale), int(self.stitched_image.height * self.map_scale)
        resized = self.stitched_image.resize((nw, nh), Image.BILINEAR)
        self.tk_img = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_img)
        self.canvas.config(scrollregion=self.canvas.bbox(tk.ALL))

    def _set_status(self, text: str):
        self.status_label.config(text=text)
        self.root.update_idletasks()

    # --- Async Operations ---
    def start_preview(self):
        self.btn_preview.config(state=tk.DISABLED)
        threading.Thread(target=self._download_map_worker, daemon=True).start()

    def _download_map_worker(self):
        try:
            self._set_status("Fetching ESRI tiles...")
            tl_lat = float(self.entries["Top Latitude (North):"].get().strip())
            tl_lon = float(self.entries["Left Longitude (West):"].get().strip())
            br_lat = float(self.entries["Bottom Latitude (South):"].get().strip())
            br_lon = float(self.entries["Right Longitude (East):"].get().strip())

            x_min, y_min = deg2num(tl_lat, tl_lon, self.zoom_level)
            x_max, y_max = deg2num(br_lat, br_lon, self.zoom_level)
            
            w_px, h_px = (x_max - x_min + 1) * 256, (y_max - y_min + 1) * 256
            self.stitched_image = Image.new('RGB', (w_px, h_px))
            headers = {'User-Agent': 'UAV-VNS-Client/1.0'}
            
            total_tiles = (x_max - x_min + 1) * (y_max - y_min + 1)
            self.progress['maximum'] = total_tiles
            self.progress['value'] = 0
            count = 0

            for x in range(x_min, x_max + 1):
                for y in range(y_min, y_max + 1):
                    url = f"https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{self.zoom_level}/{y}/{x}"
                    res = requests.get(url, headers=headers)
                    if res.status_code == 200:
                        self.stitched_image.paste(
                            Image.open(BytesIO(res.content)),
                            ((x - x_min) * 256, (y - y_min) * 256)
                        )
                    count += 1
                    self.progress['value'] = count
                    self.root.update_idletasks()

            self.real_tl_lat, self.real_tl_lon = num2deg(x_min, y_min, self.zoom_level)
            self.real_br_lat, self.real_br_lon = num2deg(x_max + 1, y_max + 1, self.zoom_level)
            
            self._fit_to_screen()
            self._set_status("Map loaded successfully.")
            self.btn_generate.config(state=tk.NORMAL)
            
        except Exception as e:
            logger.error(f"Tile download failed: {e}")
            messagebox.showerror("Network Error", f"Failed to download map tiles:\n{e}")
        finally:
            self.btn_preview.config(state=tk.NORMAL)

    def start_generation(self):
        self.btn_generate.config(state=tk.DISABLED)
        threading.Thread(target=self._generate_db_worker, daemon=True).start()

    def _generate_db_worker(self):
        try:
            self._set_status("Loading Neural Engine...")
            
            # Pointing directly to the exported ONNX model
            model_path = get_resource_path("drone_model_v2_best.onnx")
            
            if not os.path.exists(model_path):
                raise FileNotFoundError(f"ONNX model not found at: {model_path}. Please run export_onnx.py first.")

            # Load ONNX model directly
            session = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
            input_name = session.get_inputs()[0].name

            img_cv = cv2.cvtColor(np.array(self.stitched_image), cv2.COLOR_RGB2BGR)
            h, w, _ = img_cv.shape

            # Parse sliding window step size
            density_choice = self.combo_density.get()
            if "Low" in density_choice: step = 448
            elif "High" in density_choice: step = 112
            elif "Maximum" in density_choice: step = 56
            else: step = 224 # Medium default

            embeddings, gps_coords = [], []
            y_s = list(range(0, h - 448 + 1, step))
            x_s = list(range(0, w - 448 + 1, step))

            self.progress['maximum'] = len(y_s) * len(x_s)
            self.progress['value'] = 0
            count = 0

            self._set_status(f"Extracting embeddings (Step: {step}px)...")
            
            for y in y_s:
                for x in x_s:
                    tile = img_cv[y:y + 448, x:x + 448]
                    img = cv2.cvtColor(tile, cv2.COLOR_BGR2RGB)
                    
                    # Normalization matching the PyTorch transform pipeline
                    img_data = (np.array(img).astype(np.float32) / 255.0 - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array([0.229, 0.224, 0.225], dtype=np.float32)
                    input_t = np.expand_dims(np.transpose(img_data, (2, 0, 1)), 0).astype(np.float32)
                    
                    # Inference
                    vec = session.run(None, {input_name: input_t})[0][0]

                    # Map center of the 448x448 window (+224 px offset) to GPS coordinates
                    lat, lon = pixel_to_gps(
                        x + 224, y + 224, w, h, 
                        self.real_tl_lat, self.real_tl_lon, 
                        self.real_br_lat, self.real_br_lon
                    )
                    
                    embeddings.append(vec)
                    gps_coords.append([lat, lon])

                    count += 1
                    if count % 10 == 0:
                        self.progress['value'] = count
                        self.root.update_idletasks()

            self.progress['value'] = self.progress['maximum']
            
            # Save artifacts
            np.save("map_db.npy", np.array(embeddings))
            np.save("map_gps.npy", np.array(gps_coords))
            
            logger.info(f"Database generated successfully. Total vectors: {len(embeddings)}")
            messagebox.showinfo("Operation Complete", f"Offline Navigation Database Generated!\nTotal Waypoints: {len(embeddings)}")
            self._set_status("Ready")
            
        except Exception as e:
            logger.error(f"Generation failed: {e}")
            messagebox.showerror("Processing Error", str(e))
        finally:
            self.btn_generate.config(state=tk.NORMAL)

if __name__ == "__main__":
    root = tk.Tk()
    app = GroundStationApp(root)
    root.mainloop()