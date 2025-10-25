"""
Face Mask Processor - Comprehensive Image Processing GUI Application

This application combines image resizing, greyscale conversion, contrast normalization,
oval masking, and statistical analysis into a single, user-friendly interface.

Author: Micah Amd
Date: October 25, 2025
"""

import os
import csv
import json
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageDraw, ImageFilter, ImageStat, ImageTk
import numpy as np
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from pathlib import Path
import threading
from datetime import datetime
import cv2


class ImageProcessor:
    """Handles all image processing operations in a modular pipeline."""
    
    def __init__(self, image_path):
        """
        Initialize the processor with an image.
        
        Args:
            image_path (str): Path to the image file
        """
        self.original = Image.open(image_path).convert('RGBA')
        self.current = self.original.copy()
        self.stats = {}
        self.original_size = self.original.size
        
    def resize(self, width, height):
        """
        Resize the current image to specified dimensions.
        
        Args:
            width (int): Target width in pixels
            height (int): Target height in pixels
        """
        self.current = self.current.resize((width, height), Image.Resampling.LANCZOS)
        
    def apply_greyscale(self):
        """Convert the current image to greyscale (LA mode)."""
        if self.current.mode != 'LA':
            self.current = self.current.convert('LA')
    
    def normalize_contrast(self, target_contrast):
        """
        Adjust the contrast of the image to match a target RMS contrast.
        Must be in greyscale (LA mode) before calling this.
        
        Args:
            target_contrast (float): Target RMS contrast value
        """
        # Ensure image is in LA mode
        if self.current.mode != 'LA':
            raise ValueError("Image must be in greyscale (LA) mode before normalizing contrast")
            
        l_channel, a_channel = self.current.split()
        l_arr = np.array(l_channel, dtype=np.float32)
        
        # Create mask from alpha channel
        mask = np.array(a_channel) > 0
        masked_pixels = l_arr[mask]
        
        if masked_pixels.size == 0:
            return  # No pixels to process
            
        mean = masked_pixels.mean()
        current_rms = np.sqrt(np.mean((masked_pixels - mean) ** 2))
        
        if current_rms > 0:
            scale = target_contrast / current_rms
            new_l_arr = (l_arr - mean) * scale + mean
            new_l_arr = np.clip(new_l_arr, 0, 255).astype(np.uint8)
        else:
            new_l_arr = l_arr.astype(np.uint8)
            
        new_l_channel = Image.fromarray(new_l_arr)
        self.current = Image.merge('LA', (new_l_channel, a_channel))
    
    def normalize_luminance(self, target_luminance):
        """
        Adjust the mean luminance of the image to match a target value.
        Must be in greyscale (LA mode) before calling this.
        
        Args:
            target_luminance (float): Target mean luminance value (0-255)
        """
        # Ensure image is in LA mode
        if self.current.mode != 'LA':
            raise ValueError("Image must be in greyscale (LA) mode before normalizing luminance")
        
        l_channel, a_channel = self.current.split()
        l_arr = np.array(l_channel, dtype=np.float32)
        
        # Create mask from alpha channel
        mask = np.array(a_channel) > 0
        masked_pixels = l_arr[mask]
        
        if masked_pixels.size == 0:
            return  # No pixels to process
        
        # Calculate current mean
        current_mean = masked_pixels.mean()
        
        # Shift luminance to match target
        shift = target_luminance - current_mean
        new_l_arr = l_arr + shift
        new_l_arr = np.clip(new_l_arr, 0, 255).astype(np.uint8)
        
        new_l_channel = Image.fromarray(new_l_arr)
        self.current = Image.merge('LA', (new_l_channel, a_channel))
    
    def apply_histogram_equalization(self, method='standard', clip_limit=2.0, tile_size=8):
        """
        Apply histogram equalization to enhance contrast.
        Must be in greyscale (LA mode) before calling this.
        
        Args:
            method (str): 'standard' or 'clahe'
            clip_limit (float): Clip limit for CLAHE (default: 2.0)
            tile_size (int): Tile grid size for CLAHE (default: 8)
        """
        # Ensure image is in LA mode
        if self.current.mode != 'LA':
            raise ValueError("Image must be in greyscale (LA) mode before applying histogram equalization")
        
        l_channel, a_channel = self.current.split()
        l_arr = np.array(l_channel, dtype=np.uint8)
        
        if method == 'standard':
            # Standard histogram equalization
            equalized = cv2.equalizeHist(l_arr)
        elif method == 'clahe':
            # CLAHE (Contrast Limited Adaptive Histogram Equalization)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
            equalized = clahe.apply(l_arr)
        else:
            raise ValueError(f"Unknown histogram equalization method: {method}")
        
        new_l_channel = Image.fromarray(equalized)
        self.current = Image.merge('LA', (new_l_channel, a_channel))
    
    def apply_frequency_filter(self, filter_type, cutoff_low, cutoff_high=None):
        """
        Apply spatial frequency filtering to the image using FFT.
        Must be in greyscale (LA mode) before calling this.
        
        Args:
            filter_type (str): 'lowpass', 'highpass', or 'bandpass'
            cutoff_low (float): Low frequency cutoff (cycles per image)
            cutoff_high (float): High frequency cutoff for bandpass (cycles per image)
        """
        # Ensure image is in LA mode
        if self.current.mode != 'LA':
            raise ValueError("Image must be in greyscale (LA) mode before applying frequency filter")
        
        l_channel, a_channel = self.current.split()
        l_arr = np.array(l_channel, dtype=np.float32)
        
        # Perform 2D FFT
        f_transform = fft2(l_arr)
        f_transform_shifted = fftshift(f_transform)
        
        # Create frequency filter mask
        rows, cols = l_arr.shape
        crow, ccol = rows // 2, cols // 2
        
        # Create coordinate grids
        y, x = np.ogrid[-crow:rows-crow, -ccol:cols-ccol]
        distance = np.sqrt(x*x + y*y)
        
        # Create filter based on type
        if filter_type == 'lowpass':
            # Low-pass: keep frequencies below cutoff
            mask = (distance <= cutoff_low).astype(float)
        elif filter_type == 'highpass':
            # High-pass: keep frequencies above cutoff
            mask = (distance >= cutoff_low).astype(float)
        elif filter_type == 'bandpass':
            # Band-pass: keep frequencies between low and high cutoffs
            if cutoff_high is None:
                raise ValueError("Band-pass filter requires both cutoff_low and cutoff_high")
            mask = ((distance >= cutoff_low) & (distance <= cutoff_high)).astype(float)
        else:
            raise ValueError(f"Unknown filter type: {filter_type}")
        
        # Apply filter mask
        f_transform_shifted_filtered = f_transform_shifted * mask
        
        # Inverse FFT
        f_transform_filtered = ifftshift(f_transform_shifted_filtered)
        img_filtered = np.real(ifft2(f_transform_filtered))
        
        # Clip and convert back to uint8
        img_filtered = np.clip(img_filtered, 0, 255).astype(np.uint8)
        
        # Create new image with filtered luminance channel
        new_l_channel = Image.fromarray(img_filtered)
        self.current = Image.merge('LA', (new_l_channel, a_channel))
        
    def apply_oval_mask(self, mask_width, mask_height, blur_radius):
        """
        Apply an oval mask with blurred edges to the image.
        
        Args:
            mask_width (int): Width of the oval mask
            mask_height (int): Height of the oval mask
            blur_radius (int): Radius for Gaussian blur on mask edges
        """
        # Ensure image is in RGBA mode for masking
        if self.current.mode == 'LA':
            # Convert LA to RGBA for masking
            self.current = self.current.convert('RGBA')
            
        img_width, img_height = self.current.size
        
        # Center the oval mask
        x0 = (img_width - mask_width) // 2
        y0 = (img_height - mask_height) // 2
        x1 = x0 + mask_width
        y1 = y0 + mask_height
        
        oval_bbox = (x0, y0, x1, y1)
        
        # Create oval mask
        mask = Image.new("L", self.current.size, 0)
        draw = ImageDraw.Draw(mask)
        draw.ellipse(oval_bbox, fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        
        # Apply mask to alpha channel
        self.current.putalpha(mask)
        
    def calculate_stats(self):
        """
        Calculate luminance and contrast statistics for the current image.
        
        Returns:
            dict: Dictionary with 'mean_luminance' and 'rms_contrast' keys
        """
        # Convert to LA if not already
        if self.current.mode == 'RGBA':
            temp_img = self.current.convert('LA')
        elif self.current.mode == 'LA':
            temp_img = self.current
        else:
            temp_img = self.current.convert('LA')
            
        l_channel, a_channel = temp_img.split()
        
        # Create mask from alpha channel (only consider non-transparent pixels)
        mask = Image.eval(a_channel, lambda a: 255 if a > 0 else 0)
        stat = ImageStat.Stat(l_channel, mask=mask)
        
        if stat.count[0] > 0:
            return {
                'mean_luminance': stat.mean[0],
                'rms_contrast': stat.stddev[0]
            }
        else:
            return {
                'mean_luminance': 0,
                'rms_contrast': 0
            }
    
    def get_current(self):
        """
        Get the current processed image.
        
        Returns:
            PIL.Image.Image: Current image state
        """
        return self.current.copy()
    
    def save(self, output_path):
        """
        Save the current image to disk.
        
        Args:
            output_path (str): Path where image will be saved
        """
        self.current.save(output_path)


class FaceMaskProcessorGUI:
    """Main GUI application for face mask processing."""
    
    def __init__(self, root):
        """
        Initialize the GUI application.
        
        Args:
            root (tk.Tk): Root tkinter window
        """
        self.root = root
        self.root.title("Face Mask Processor")
        self.root.geometry("1000x850")
        self.root.resizable(True, True)
        self.root.minsize(900, 750)
        
        # Config file for persistent settings
        self.config_file = os.path.join(os.path.dirname(__file__), 'face_mask_processor_config.json')
        
        # Application state
        self.source_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.image_files = []
        self.current_image_index = 0
        self.preview_image = None
        self.display_photo = None
        
        # Processing options
        self.enable_resize = tk.BooleanVar(value=True)
        self.resize_width = tk.StringVar(value="256")
        self.resize_height = tk.StringVar(value="439")
        
        self.enable_greyscale = tk.BooleanVar(value=True)
        self.enable_contrast = tk.BooleanVar(value=True)
        
        self.enable_luminance = tk.BooleanVar(value=False)
        self.luminance_mode = tk.StringVar(value="auto")
        self.target_luminance = tk.StringVar(value="128")
        
        self.enable_histogram = tk.BooleanVar(value=False)
        self.histogram_method = tk.StringVar(value="clahe")
        self.clahe_clip_limit = tk.StringVar(value="2.0")
        self.clahe_tile_size = tk.StringVar(value="8")
        
        self.enable_frequency = tk.BooleanVar(value=False)
        self.frequency_type = tk.StringVar(value="lowpass")
        self.cutoff_low = tk.StringVar(value="30")
        self.cutoff_high = tk.StringVar(value="60")
        
        self.enable_mask = tk.BooleanVar(value=True)
        self.mask_width = tk.StringVar(value="200")
        self.mask_height = tk.StringVar(value="380")
        self.blur_radius = tk.StringVar(value="30")
        
        self.enable_csv = tk.BooleanVar(value=True)
        
        # Track view state
        self.is_preview_mode = False
        self.last_load_time = None
        self.last_preview_time = None
        
        # Build GUI
        self.create_widgets()
        
        # Load saved settings
        self.load_settings()
        
        # Set up callbacks for checkbox state changes
        self.enable_resize.trace('w', self.on_checkbox_change)
        self.enable_greyscale.trace('w', self.on_checkbox_change)
        self.enable_contrast.trace('w', self.on_checkbox_change)
        self.enable_luminance.trace('w', self.on_checkbox_change)
        self.enable_histogram.trace('w', self.on_checkbox_change)
        self.enable_frequency.trace('w', self.on_checkbox_change)
        self.enable_mask.trace('w', self.on_checkbox_change)
        
        # Set up callbacks for text field changes (StringVars)
        self.resize_width.trace('w', lambda *args: self.save_settings())
        self.resize_height.trace('w', lambda *args: self.save_settings())
        self.luminance_mode.trace('w', lambda *args: self.save_settings())
        self.target_luminance.trace('w', lambda *args: self.save_settings())
        self.histogram_method.trace('w', lambda *args: self.save_settings())
        self.clahe_clip_limit.trace('w', lambda *args: self.save_settings())
        self.clahe_tile_size.trace('w', lambda *args: self.save_settings())
        self.frequency_type.trace('w', lambda *args: self.save_settings())
        self.cutoff_low.trace('w', lambda *args: self.save_settings())
        self.cutoff_high.trace('w', lambda *args: self.save_settings())
        self.mask_width.trace('w', lambda *args: self.save_settings())
        self.mask_height.trace('w', lambda *args: self.save_settings())
        self.blur_radius.trace('w', lambda *args: self.save_settings())
        
        # Save settings when the window is closed
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
    def create_widgets(self):
        """Create all GUI widgets."""
        
        # Directory selection frame
        dir_frame = ttk.LabelFrame(self.root, text="Directories", padding=10)
        dir_frame.pack(fill=tk.X, padx=10, pady=5)
        
        ttk.Label(dir_frame, text="Source Directory:").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Entry(dir_frame, textvariable=self.source_dir, width=50).grid(row=0, column=1, padx=5, pady=2)
        ttk.Button(dir_frame, text="Browse...", command=self.browse_source).grid(row=0, column=2, pady=2)
        
        ttk.Label(dir_frame, text="Output Directory:").grid(row=1, column=0, sticky=tk.W, pady=2)
        ttk.Entry(dir_frame, textvariable=self.output_dir, width=50).grid(row=1, column=1, padx=5, pady=2)
        ttk.Button(dir_frame, text="Browse...", command=self.browse_output).grid(row=1, column=2, pady=2)
        
        # Main content frame (preview + options)
        content_frame = ttk.Frame(self.root)
        content_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left side - Image preview
        preview_frame = ttk.LabelFrame(content_frame, text="Image Preview", padding=10)
        preview_frame.grid(row=0, column=0, sticky=tk.NSEW, padx=(0, 5))
        
        # Canvas for image display
        self.canvas = tk.Canvas(preview_frame, width=350, height=500, bg='gray85', relief=tk.SUNKEN)
        self.canvas.pack()
        
        # Image info label
        self.image_info_label = ttk.Label(preview_frame, text="No image loaded", anchor=tk.CENTER)
        self.image_info_label.pack(pady=5)
        
        # Navigation buttons
        nav_frame = ttk.Frame(preview_frame)
        nav_frame.pack(pady=5)
        self.prev_button = ttk.Button(nav_frame, text="< Previous", command=self.previous_image, state=tk.DISABLED)
        self.prev_button.pack(side=tk.LEFT, padx=5)
        self.next_button = ttk.Button(nav_frame, text="Next >", command=self.next_image, state=tk.DISABLED)
        self.next_button.pack(side=tk.LEFT, padx=5)
        
        # Right side - Processing options with scrollbar
        options_container = ttk.LabelFrame(content_frame, text="Processing Options", padding=10)
        options_container.grid(row=0, column=1, sticky=tk.NSEW)
        
        # Create canvas and scrollbar for options
        options_canvas = tk.Canvas(options_container, highlightthickness=0)
        options_scrollbar = ttk.Scrollbar(options_container, orient="vertical", command=options_canvas.yview)
        options_canvas.configure(yscrollcommand=options_scrollbar.set)
        
        options_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        options_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Create frame inside canvas for actual options
        options_frame = ttk.Frame(options_canvas)
        canvas_window = options_canvas.create_window((0, 0), window=options_frame, anchor=tk.NW)
        
        # Configure canvas scrolling
        def configure_scroll_region(event):
            options_canvas.configure(scrollregion=options_canvas.bbox("all"))
        options_frame.bind("<Configure>", configure_scroll_region)
        
        # Bind mousewheel to scroll
        def on_mousewheel(event):
            options_canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        options_canvas.bind_all("<MouseWheel>", on_mousewheel)
        
        content_frame.columnconfigure(0, weight=1)
        content_frame.columnconfigure(1, weight=0)
        
        # Option 1: Resize
        self.resize_check = ttk.Checkbutton(options_frame, text="Resize Image", 
                                           variable=self.enable_resize, command=self.update_resize_state)
        self.resize_check.grid(row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  Width:").grid(row=1, column=0, sticky=tk.W, padx=(20, 0))
        self.width_entry = ttk.Entry(options_frame, textvariable=self.resize_width, width=10)
        self.width_entry.grid(row=1, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="px").grid(row=1, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  Height:").grid(row=2, column=0, sticky=tk.W, padx=(20, 0))
        self.height_entry = ttk.Entry(options_frame, textvariable=self.resize_height, width=10)
        self.height_entry.grid(row=2, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="px").grid(row=2, column=2, sticky=tk.W)
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=3, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 2: Greyscale
        self.greyscale_check = ttk.Checkbutton(options_frame, text="Convert to Greyscale", 
                                              variable=self.enable_greyscale)
        self.greyscale_check.grid(row=4, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  (Converts image to luminance/alpha)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=5, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=6, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 3: Contrast Normalization
        self.contrast_check = ttk.Checkbutton(options_frame, text="Normalize Contrast", 
                                             variable=self.enable_contrast)
        self.contrast_check.grid(row=7, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  (Matches RMS contrast across all images)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=8, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=9, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 4: Luminance Normalization
        self.luminance_check = ttk.Checkbutton(options_frame, text="Normalize Luminance", 
                                              variable=self.enable_luminance,
                                              command=self.update_luminance_state)
        self.luminance_check.grid(row=10, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  Mode:").grid(row=11, column=0, sticky=tk.W, padx=(20, 0))
        self.luminance_mode_frame = ttk.Frame(options_frame)
        self.luminance_mode_frame.grid(row=11, column=1, columnspan=2, sticky=tk.W, pady=2)
        self.luminance_auto_radio = ttk.Radiobutton(self.luminance_mode_frame, text="Auto (mean)", 
                                                     variable=self.luminance_mode, value="auto",
                                                     command=self.update_luminance_state)
        self.luminance_auto_radio.pack(side=tk.LEFT)
        self.luminance_manual_radio = ttk.Radiobutton(self.luminance_mode_frame, text="Manual", 
                                                       variable=self.luminance_mode, value="manual",
                                                       command=self.update_luminance_state)
        self.luminance_manual_radio.pack(side=tk.LEFT, padx=(10, 0))
        
        ttk.Label(options_frame, text="  Target:").grid(row=12, column=0, sticky=tk.W, padx=(20, 0))
        self.luminance_entry = ttk.Entry(options_frame, textvariable=self.target_luminance, width=10)
        self.luminance_entry.grid(row=12, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="(0-255)").grid(row=12, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  (Matches mean luminance across images)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=13, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=14, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 5: Histogram Equalization
        self.histogram_check = ttk.Checkbutton(options_frame, text="Histogram Equalization", 
                                              variable=self.enable_histogram,
                                              command=self.update_histogram_state)
        self.histogram_check.grid(row=15, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  Method:").grid(row=16, column=0, sticky=tk.W, padx=(20, 0))
        self.histogram_method_combo = ttk.Combobox(options_frame, textvariable=self.histogram_method, 
                                                   width=12, state='readonly')
        self.histogram_method_combo['values'] = ('standard', 'clahe')
        self.histogram_method_combo.grid(row=16, column=1, sticky=tk.W, pady=2)
        self.histogram_method_combo.bind('<<ComboboxSelected>>', self.on_histogram_method_change)
        
        ttk.Label(options_frame, text="  Clip Limit:").grid(row=17, column=0, sticky=tk.W, padx=(20, 0))
        self.clahe_clip_entry = ttk.Entry(options_frame, textvariable=self.clahe_clip_limit, width=10)
        self.clahe_clip_entry.grid(row=17, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="(CLAHE)").grid(row=17, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  Tile Size:").grid(row=18, column=0, sticky=tk.W, padx=(20, 0))
        self.clahe_tile_entry = ttk.Entry(options_frame, textvariable=self.clahe_tile_size, width=10)
        self.clahe_tile_entry.grid(row=18, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="(CLAHE)").grid(row=18, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  (Alternative to contrast normalization)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=19, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=20, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 6: Spatial Frequency Filter
        self.frequency_check = ttk.Checkbutton(options_frame, text="Apply Frequency Filter", 
                                              variable=self.enable_frequency, 
                                              command=self.update_frequency_state)
        self.frequency_check.grid(row=21, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  Filter Type:").grid(row=22, column=0, sticky=tk.W, padx=(20, 0))
        self.frequency_type_combo = ttk.Combobox(options_frame, textvariable=self.frequency_type, 
                                                 width=12, state='readonly')
        self.frequency_type_combo['values'] = ('lowpass', 'highpass', 'bandpass')
        self.frequency_type_combo.grid(row=22, column=1, sticky=tk.W, pady=2)
        self.frequency_type_combo.bind('<<ComboboxSelected>>', self.on_frequency_type_change)
        
        ttk.Label(options_frame, text="  Low Cutoff:").grid(row=23, column=0, sticky=tk.W, padx=(20, 0))
        self.cutoff_low_entry = ttk.Entry(options_frame, textvariable=self.cutoff_low, width=10)
        self.cutoff_low_entry.grid(row=23, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="cycles/img").grid(row=23, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  High Cutoff:").grid(row=24, column=0, sticky=tk.W, padx=(20, 0))
        self.cutoff_high_entry = ttk.Entry(options_frame, textvariable=self.cutoff_high, width=10)
        self.cutoff_high_entry.grid(row=24, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="cycles/img").grid(row=24, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  (Requires greyscale mode)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=25, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=26, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 7: Oval Mask
        self.mask_check = ttk.Checkbutton(options_frame, text="Apply Oval Mask", 
                                         variable=self.enable_mask, command=self.update_mask_state)
        self.mask_check.grid(row=27, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  Mask Width:").grid(row=28, column=0, sticky=tk.W, padx=(20, 0))
        self.mask_width_entry = ttk.Entry(options_frame, textvariable=self.mask_width, width=10)
        self.mask_width_entry.grid(row=28, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="px").grid(row=28, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  Mask Height:").grid(row=29, column=0, sticky=tk.W, padx=(20, 0))
        self.mask_height_entry = ttk.Entry(options_frame, textvariable=self.mask_height, width=10)
        self.mask_height_entry.grid(row=29, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="px").grid(row=29, column=2, sticky=tk.W)
        
        ttk.Label(options_frame, text="  Blur Radius:").grid(row=30, column=0, sticky=tk.W, padx=(20, 0))
        self.blur_entry = ttk.Entry(options_frame, textvariable=self.blur_radius, width=10)
        self.blur_entry.grid(row=30, column=1, sticky=tk.W, pady=2)
        ttk.Label(options_frame, text="px").grid(row=30, column=2, sticky=tk.W)
        
        ttk.Separator(options_frame, orient=tk.HORIZONTAL).grid(row=31, column=0, columnspan=3, 
                                                                sticky=tk.EW, pady=10)
        
        # Option 8: CSV Output
        self.csv_check = ttk.Checkbutton(options_frame, text="Output Luminance & Contrast CSV", 
                                        variable=self.enable_csv)
        self.csv_check.grid(row=32, column=0, columnspan=2, sticky=tk.W, pady=(0, 5))
        
        ttk.Label(options_frame, text="  (Saves face_stats.csv in output directory)", 
                 font=('TkDefaultFont', 8, 'italic')).grid(row=33, column=0, columnspan=3, 
                                                           sticky=tk.W, padx=(20, 0))
        
        # Action buttons frame
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.preview_button = ttk.Button(button_frame, text="Preview Changes", 
                                        command=self.preview_changes, state=tk.DISABLED)
        self.preview_button.pack(side=tk.LEFT, padx=5)
        
        self.process_button = ttk.Button(button_frame, text="Process All Images", 
                                        command=self.process_all_images, state=tk.DISABLED)
        self.process_button.pack(side=tk.RIGHT, padx=5)
        
        # Status bar
        self.status_label = ttk.Label(self.root, text="Status: Ready", relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(fill=tk.X, side=tk.BOTTOM)
        
        # Progress bar (initially hidden)
        self.progress = ttk.Progressbar(self.root, mode='determinate')
        
        # Initialize control states
        self.update_resize_state()
        self.update_mask_state()
        self.update_luminance_state()
        self.update_histogram_state()
        self.update_frequency_state()
        
    def browse_source(self):
        """Open dialog to select source directory."""
        directory = filedialog.askdirectory(title="Select Source Directory")
        if directory:
            self.source_dir.set(directory)
            self.load_images()
            
    def browse_output(self):
        """Open dialog to select output directory."""
        directory = filedialog.askdirectory(title="Select Output Directory")
        if directory:
            self.output_dir.set(directory)
            
    def load_images(self):
        """Load all PNG images from the source directory."""
        source = self.source_dir.get()
        if not source or not os.path.isdir(source):
            messagebox.showerror("Error", "Please select a valid source directory.")
            return
            
        # Find all PNG files
        self.image_files = sorted([f for f in os.listdir(source) 
                                  if f.lower().endswith('.png')])
        
        if not self.image_files:
            messagebox.showwarning("Warning", "No PNG images found in the selected directory.")
            self.status_label.config(text="Status: No images found")
            return
            
        # Load first image
        self.current_image_index = 0
        self.display_current_image()
        
        # Enable buttons
        self.preview_button.config(state=tk.NORMAL)
        self.process_button.config(state=tk.NORMAL)
        self.update_navigation_buttons()
        
        self.status_label.config(text=f"Status: Loaded {len(self.image_files)} images")
        
    def display_current_image(self):
        """Display the current image in the preview canvas."""
        if not self.image_files:
            return
            
        filename = self.image_files[self.current_image_index]
        filepath = os.path.join(self.source_dir.get(), filename)
        
        try:
            # Load and display original image
            img = Image.open(filepath)
            self.preview_image = img.copy()
            
            # Update resize dimensions with current image size
            if self.enable_resize.get():
                self.resize_width.set(str(img.size[0]))
                self.resize_height.set(str(img.size[1]))
            
            # Scale image to fit canvas while maintaining aspect ratio
            self.update_canvas_image(img)
            
            # Update timestamp and mode
            self.is_preview_mode = False
            self.last_load_time = self.get_timestamp_str()
            
            # Update info label
            info_text = f"{filename} ({self.current_image_index + 1} of {len(self.image_files)})\n"
            info_text += f"Original: {img.size[0]} × {img.size[1]} px\n"
            info_text += f"Loaded: {self.last_load_time}"
            self.image_info_label.config(text=info_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {e}")
            
    def update_canvas_image(self, img):
        """
        Update the canvas with a scaled version of the image.
        
        Args:
            img (PIL.Image.Image): Image to display
        """
        canvas_width = 350
        canvas_height = 500
        
        # Calculate scaling to fit canvas
        img_ratio = img.size[0] / img.size[1]
        canvas_ratio = canvas_width / canvas_height
        
        if img_ratio > canvas_ratio:
            # Image is wider
            new_width = canvas_width
            new_height = int(canvas_width / img_ratio)
        else:
            # Image is taller
            new_height = canvas_height
            new_width = int(canvas_height * img_ratio)
            
        # Resize for display
        display_img = img.copy()
        display_img.thumbnail((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Convert to PhotoImage
        self.display_photo = ImageTk.PhotoImage(display_img)
        
        # Clear canvas and display image centered
        self.canvas.delete("all")
        x = (canvas_width - new_width) // 2
        y = (canvas_height - new_height) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.display_photo)
        
    def previous_image(self):
        """Navigate to the previous image."""
        if self.current_image_index > 0:
            self.current_image_index -= 1
            self.display_current_image()
            self.update_navigation_buttons()
            
    def next_image(self):
        """Navigate to the next image."""
        if self.current_image_index < len(self.image_files) - 1:
            self.current_image_index += 1
            self.display_current_image()
            self.update_navigation_buttons()
            
    def update_navigation_buttons(self):
        """Enable/disable navigation buttons based on current position."""
        self.prev_button.config(state=tk.NORMAL if self.current_image_index > 0 else tk.DISABLED)
        self.next_button.config(state=tk.NORMAL if self.current_image_index < len(self.image_files) - 1 
                               else tk.DISABLED)
    
    def save_settings(self):
        """Save current settings to config file."""
        settings = {
            'source_dir': self.source_dir.get(),
            'output_dir': self.output_dir.get(),
            'enable_resize': self.enable_resize.get(),
            'resize_width': self.resize_width.get(),
            'resize_height': self.resize_height.get(),
            'enable_greyscale': self.enable_greyscale.get(),
            'enable_contrast': self.enable_contrast.get(),
            'enable_luminance': self.enable_luminance.get(),
            'luminance_mode': self.luminance_mode.get(),
            'target_luminance': self.target_luminance.get(),
            'enable_histogram': self.enable_histogram.get(),
            'histogram_method': self.histogram_method.get(),
            'clahe_clip_limit': self.clahe_clip_limit.get(),
            'clahe_tile_size': self.clahe_tile_size.get(),
            'enable_frequency': self.enable_frequency.get(),
            'frequency_type': self.frequency_type.get(),
            'cutoff_low': self.cutoff_low.get(),
            'cutoff_high': self.cutoff_high.get(),
            'enable_mask': self.enable_mask.get(),
            'mask_width': self.mask_width.get(),
            'mask_height': self.mask_height.get(),
            'blur_radius': self.blur_radius.get(),
            'enable_csv': self.enable_csv.get()
        }
        
        try:
            with open(self.config_file, 'w') as f:
                json.dump(settings, f, indent=2)
        except Exception as e:
            # Silently fail if we can't save settings
            print(f"Could not save settings: {e}")
    
    def load_settings(self):
        """Load settings from config file if it exists."""
        if not os.path.exists(self.config_file):
            return
        
        try:
            with open(self.config_file, 'r') as f:
                settings = json.load(f)
            
            # Restore directory paths
            if 'source_dir' in settings:
                self.source_dir.set(settings['source_dir'])
            if 'output_dir' in settings:
                self.output_dir.set(settings['output_dir'])
            
            # Restore processing options
            if 'enable_resize' in settings:
                self.enable_resize.set(settings['enable_resize'])
            if 'resize_width' in settings:
                self.resize_width.set(settings['resize_width'])
            if 'resize_height' in settings:
                self.resize_height.set(settings['resize_height'])
            
            if 'enable_greyscale' in settings:
                self.enable_greyscale.set(settings['enable_greyscale'])
            if 'enable_contrast' in settings:
                self.enable_contrast.set(settings['enable_contrast'])
            
            if 'enable_luminance' in settings:
                self.enable_luminance.set(settings['enable_luminance'])
            if 'luminance_mode' in settings:
                self.luminance_mode.set(settings['luminance_mode'])
            if 'target_luminance' in settings:
                self.target_luminance.set(settings['target_luminance'])
            
            if 'enable_histogram' in settings:
                self.enable_histogram.set(settings['enable_histogram'])
            if 'histogram_method' in settings:
                self.histogram_method.set(settings['histogram_method'])
            if 'clahe_clip_limit' in settings:
                self.clahe_clip_limit.set(settings['clahe_clip_limit'])
            if 'clahe_tile_size' in settings:
                self.clahe_tile_size.set(settings['clahe_tile_size'])
            
            if 'enable_frequency' in settings:
                self.enable_frequency.set(settings['enable_frequency'])
            if 'frequency_type' in settings:
                self.frequency_type.set(settings['frequency_type'])
            if 'cutoff_low' in settings:
                self.cutoff_low.set(settings['cutoff_low'])
            if 'cutoff_high' in settings:
                self.cutoff_high.set(settings['cutoff_high'])
            
            if 'enable_mask' in settings:
                self.enable_mask.set(settings['enable_mask'])
            if 'mask_width' in settings:
                self.mask_width.set(settings['mask_width'])
            if 'mask_height' in settings:
                self.mask_height.set(settings['mask_height'])
            if 'blur_radius' in settings:
                self.blur_radius.set(settings['blur_radius'])
            
            if 'enable_csv' in settings:
                self.enable_csv.set(settings['enable_csv'])
            
            # Load images if source directory exists
            if self.source_dir.get() and os.path.exists(self.source_dir.get()):
                self.load_images_from_directory(self.source_dir.get())
                
        except Exception as e:
            # Silently fail if we can't load settings
            print(f"Could not load settings: {e}")
    
    def on_closing(self):
        """Called when the window is being closed."""
        self.save_settings()
        self.root.destroy()
        
    def update_resize_state(self):
        """Enable/disable resize input fields based on checkbox state."""
        state = tk.NORMAL if self.enable_resize.get() else tk.DISABLED
        self.width_entry.config(state=state)
        self.height_entry.config(state=state)
        
        # Update dimensions when checkbox is enabled
        if self.enable_resize.get() and self.preview_image:
            self.resize_width.set(str(self.preview_image.size[0]))
            self.resize_height.set(str(self.preview_image.size[1]))
            
    def update_mask_state(self):
        """Enable/disable mask input fields based on checkbox state."""
        state = tk.NORMAL if self.enable_mask.get() else tk.DISABLED
        self.mask_width_entry.config(state=state)
        self.mask_height_entry.config(state=state)
        self.blur_entry.config(state=state)
    
    def update_luminance_state(self):
        """Enable/disable luminance normalization fields based on checkbox state."""
        enabled = self.enable_luminance.get()
        radio_state = tk.NORMAL if enabled else tk.DISABLED
        self.luminance_auto_radio.config(state=radio_state)
        self.luminance_manual_radio.config(state=radio_state)
        
        # Manual entry only enabled if manual mode is selected and checkbox is enabled
        if enabled and self.luminance_mode.get() == 'manual':
            self.luminance_entry.config(state=tk.NORMAL)
        else:
            self.luminance_entry.config(state=tk.DISABLED)
    
    def update_histogram_state(self):
        """Enable/disable histogram equalization fields based on checkbox state."""
        enabled = self.enable_histogram.get()
        self.histogram_method_combo.config(state='readonly' if enabled else tk.DISABLED)
        
        # CLAHE parameters only enabled for CLAHE method
        if enabled and self.histogram_method.get() == 'clahe':
            self.clahe_clip_entry.config(state=tk.NORMAL)
            self.clahe_tile_entry.config(state=tk.NORMAL)
        else:
            self.clahe_clip_entry.config(state=tk.DISABLED)
            self.clahe_tile_entry.config(state=tk.DISABLED)
        
        # Warn if both contrast and histogram are enabled
        if enabled and self.enable_contrast.get():
            self.enable_contrast.set(False)
            messagebox.showinfo("Info", "Contrast Normalization has been disabled.\n\n"
                              "Histogram Equalization and Contrast Normalization are alternative methods "
                              "and should not be used together.")
    
    def on_histogram_method_change(self, event=None):
        """Called when histogram method changes."""
        self.update_histogram_state()
        self.save_settings()
    
    def update_frequency_state(self):
        """Enable/disable frequency filter input fields based on checkbox state."""
        state = tk.NORMAL if self.enable_frequency.get() else tk.DISABLED
        self.frequency_type_combo.config(state='readonly' if self.enable_frequency.get() else tk.DISABLED)
        self.cutoff_low_entry.config(state=state)
        # High cutoff only enabled for bandpass
        if self.enable_frequency.get() and self.frequency_type.get() == 'bandpass':
            self.cutoff_high_entry.config(state=tk.NORMAL)
        else:
            self.cutoff_high_entry.config(state=tk.DISABLED)
    
    def on_frequency_type_change(self, event=None):
        """Called when frequency filter type changes."""
        self.update_frequency_state()
        self.save_settings()
        
    def on_checkbox_change(self, *args):
        """Called when any checkbox state changes."""
        # Save settings whenever any setting changes
        self.save_settings()
    
    def get_timestamp_str(self):
        """Get current timestamp as formatted string."""
        return datetime.now().strftime("%H:%M:%S")
        
    def validate_inputs(self):
        """
        Validate all user inputs.
        
        Returns:
            tuple: (bool, str) - (is_valid, error_message)
        """
        # Check directories
        if not self.source_dir.get():
            return False, "Please select a source directory."
        if not self.output_dir.get():
            return False, "Please select an output directory."
            
        # Validate resize dimensions
        if self.enable_resize.get():
            try:
                width = int(self.resize_width.get())
                height = int(self.resize_height.get())
                if width <= 0 or height <= 0:
                    return False, "Resize dimensions must be positive integers."
            except ValueError:
                return False, "Resize dimensions must be valid integers."
                
        # Validate mask dimensions
        if self.enable_mask.get():
            try:
                mask_w = int(self.mask_width.get())
                mask_h = int(self.mask_height.get())
                blur = int(self.blur_radius.get())
                if mask_w <= 0 or mask_h <= 0 or blur < 0:
                    return False, "Mask dimensions must be positive and blur radius non-negative."
            except ValueError:
                return False, "Mask parameters must be valid integers."
        
        # Validate frequency filter parameters
        if self.enable_frequency.get():
            try:
                cutoff_l = float(self.cutoff_low.get())
                if cutoff_l <= 0:
                    return False, "Frequency cutoffs must be positive."
                if self.frequency_type.get() == 'bandpass':
                    cutoff_h = float(self.cutoff_high.get())
                    if cutoff_h <= cutoff_l:
                        return False, "High cutoff must be greater than low cutoff for bandpass filter."
            except ValueError:
                return False, "Frequency cutoff values must be valid numbers."
        
        # Validate luminance normalization
        if self.enable_luminance.get() and self.luminance_mode.get() == 'manual':
            try:
                lum = float(self.target_luminance.get())
                if lum < 0 or lum > 255:
                    return False, "Target luminance must be between 0 and 255."
            except ValueError:
                return False, "Target luminance must be a valid number."
        
        # Validate histogram equalization parameters
        if self.enable_histogram.get() and self.histogram_method.get() == 'clahe':
            try:
                clip = float(self.clahe_clip_limit.get())
                tile = int(self.clahe_tile_size.get())
                if clip <= 0:
                    return False, "CLAHE clip limit must be positive."
                if tile <= 0:
                    return False, "CLAHE tile size must be positive."
            except ValueError:
                return False, "CLAHE parameters must be valid numbers."
                
        return True, ""
        
    def preview_changes(self):
        """Generate and display a preview of the current image with applied filters."""
        if not self.image_files:
            messagebox.showwarning("Warning", "No images loaded.")
            return
            
        # Validate inputs
        valid, error_msg = self.validate_inputs()
        if not valid:
            messagebox.showerror("Validation Error", error_msg)
            return
            
        try:
            self.status_label.config(text="Status: Generating preview...")
            self.root.update()
            
            filename = self.image_files[self.current_image_index]
            filepath = os.path.join(self.source_dir.get(), filename)
            
            # Process single image
            processor = ImageProcessor(filepath)
            
            # Apply filters in order
            if self.enable_resize.get():
                width = int(self.resize_width.get())
                height = int(self.resize_height.get())
                processor.resize(width, height)
                
            if self.enable_greyscale.get():
                processor.apply_greyscale()
            
            # Contrast normalization OR histogram equalization (not both)
            if self.enable_contrast.get():
                if processor.get_current().mode != 'LA':
                    messagebox.showwarning("Warning", "Contrast normalization requires greyscale. Enable 'Convert to Greyscale' first.")
                else:
                    # Use a default target contrast for preview (will be calculated properly in batch)
                    processor.normalize_contrast(target_contrast=30.0)
            elif self.enable_histogram.get():
                if processor.get_current().mode != 'LA':
                    messagebox.showwarning("Warning", "Histogram equalization requires greyscale. Enable 'Convert to Greyscale' first.")
                else:
                    method = self.histogram_method.get()
                    if method == 'clahe':
                        clip = float(self.clahe_clip_limit.get())
                        tile = int(self.clahe_tile_size.get())
                        processor.apply_histogram_equalization(method=method, clip_limit=clip, tile_size=tile)
                    else:
                        processor.apply_histogram_equalization(method=method)
            
            # Luminance normalization
            if self.enable_luminance.get():
                if processor.get_current().mode != 'LA':
                    messagebox.showwarning("Warning", "Luminance normalization requires greyscale. Enable 'Convert to Greyscale' first.")
                else:
                    # Use default target for preview
                    if self.luminance_mode.get() == 'manual':
                        target_lum = float(self.target_luminance.get())
                    else:
                        target_lum = 128.0  # Default for preview
                    processor.normalize_luminance(target_lum)
            
            # Frequency filter requires greyscale
            if self.enable_frequency.get():
                if processor.get_current().mode != 'LA':
                    messagebox.showwarning("Warning", "Frequency filter requires greyscale. Enable 'Convert to Greyscale' first.")
                else:
                    cutoff_l = float(self.cutoff_low.get())
                    cutoff_h = float(self.cutoff_high.get()) if self.frequency_type.get() == 'bandpass' else None
                    processor.apply_frequency_filter(self.frequency_type.get(), cutoff_l, cutoff_h)
                
            if self.enable_mask.get():
                mask_w = int(self.mask_width.get())
                mask_h = int(self.mask_height.get())
                blur = int(self.blur_radius.get())
                processor.apply_oval_mask(mask_w, mask_h, blur)
                
            # Get processed image
            preview = processor.get_current()
            
            # Update canvas
            self.update_canvas_image(preview)
            
            # Update timestamp and mode
            self.is_preview_mode = True
            self.last_preview_time = self.get_timestamp_str()
            
            # Update info label
            info_text = f"{filename} ({self.current_image_index + 1} of {len(self.image_files)})\n"
            info_text += f"Preview: {preview.size[0]} × {preview.size[1]} px\n"
            info_text += f"Generated: {self.last_preview_time}"
            self.image_info_label.config(text=info_text)
            
            self.status_label.config(text="Status: Preview updated")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to generate preview: {e}")
            self.status_label.config(text="Status: Preview failed")
            
    def process_all_images(self):
        """Process all images in the source directory with selected filters."""
        if not self.image_files:
            messagebox.showwarning("Warning", "No images loaded.")
            return
            
        # Validate inputs
        valid, error_msg = self.validate_inputs()
        if not valid:
            messagebox.showerror("Validation Error", error_msg)
            return
            
        # Confirm with user
        num_images = len(self.image_files)
        filters = []
        if self.enable_resize.get():
            filters.append("Resize")
        if self.enable_greyscale.get():
            filters.append("Greyscale")
        if self.enable_contrast.get():
            filters.append("Contrast Normalization")
        if self.enable_histogram.get():
            filters.append(f"Histogram Equalization ({self.histogram_method.get()})")
        if self.enable_luminance.get():
            filters.append("Luminance Normalization")
        if self.enable_frequency.get():
            filters.append(f"Frequency Filter ({self.frequency_type.get()})")
        if self.enable_mask.get():
            filters.append("Oval Mask")
        if self.enable_csv.get():
            filters.append("CSV Export")
            
        filter_text = ", ".join(filters) if filters else "No filters"
        
        confirm = messagebox.askyesno(
            "Confirm Processing",
            f"Process {num_images} images with the following filters?\n\n{filter_text}\n\n"
            f"Output directory: {self.output_dir.get()}"
        )
        
        if not confirm:
            return
            
        # Create output directory if it doesn't exist
        output_dir = self.output_dir.get()
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
        # Disable buttons during processing
        self.preview_button.config(state=tk.DISABLED)
        self.process_button.config(state=tk.DISABLED)
        
        # Run processing in a separate thread to keep GUI responsive
        thread = threading.Thread(target=self._process_images_thread)
        thread.daemon = True
        thread.start()
        
    def _process_images_thread(self):
        """Background thread for processing all images."""
        try:
            source_dir = self.source_dir.get()
            output_dir = self.output_dir.get()
            
            # Show progress bar
            self.root.after(0, self._show_progress_bar)
            
            # Calculate target contrast if contrast normalization is enabled
            target_contrast = None
            if self.enable_contrast.get():
                target_contrast = self._calculate_target_contrast(source_dir)
            
            # Calculate target luminance if luminance normalization is enabled (auto mode)
            target_luminance = None
            if self.enable_luminance.get():
                if self.luminance_mode.get() == 'auto':
                    target_luminance = self._calculate_target_luminance(source_dir)
                else:
                    target_luminance = float(self.target_luminance.get())
                
            # Prepare CSV data
            csv_data = []
            
            # Process each image
            total_images = len(self.image_files)
            for i, filename in enumerate(self.image_files):
                # Update progress
                progress_value = (i / total_images) * 100
                status_text = f"Status: Processing {filename} ({i + 1}/{total_images})..."
                self.root.after(0, lambda v=progress_value, t=status_text: self._update_progress(v, t))
                
                input_path = os.path.join(source_dir, filename)
                output_path = os.path.join(output_dir, filename)
                
                # Process image
                processor = ImageProcessor(input_path)
                
                # Apply filters
                if self.enable_resize.get():
                    width = int(self.resize_width.get())
                    height = int(self.resize_height.get())
                    processor.resize(width, height)
                    
                if self.enable_greyscale.get():
                    processor.apply_greyscale()
                
                # Contrast normalization OR histogram equalization (mutually exclusive)
                if self.enable_contrast.get() and target_contrast is not None:
                    processor.normalize_contrast(target_contrast)
                elif self.enable_histogram.get():
                    method = self.histogram_method.get()
                    if method == 'clahe':
                        clip = float(self.clahe_clip_limit.get())
                        tile = int(self.clahe_tile_size.get())
                        processor.apply_histogram_equalization(method=method, clip_limit=clip, tile_size=tile)
                    else:
                        processor.apply_histogram_equalization(method=method)
                
                # Luminance normalization
                if self.enable_luminance.get() and target_luminance is not None:
                    processor.normalize_luminance(target_luminance)
                
                if self.enable_frequency.get():
                    cutoff_l = float(self.cutoff_low.get())
                    cutoff_h = float(self.cutoff_high.get()) if self.frequency_type.get() == 'bandpass' else None
                    processor.apply_frequency_filter(self.frequency_type.get(), cutoff_l, cutoff_h)
                        
                if self.enable_mask.get():
                    mask_w = int(self.mask_width.get())
                    mask_h = int(self.mask_height.get())
                    blur = int(self.blur_radius.get())
                    processor.apply_oval_mask(mask_w, mask_h, blur)
                    
                # Save processed image
                processor.save(output_path)
                
                # Calculate stats for CSV
                if self.enable_csv.get():
                    stats = processor.calculate_stats()
                    csv_data.append({
                        'filename': filename,
                        'mean_luminance': stats['mean_luminance'],
                        'rms_contrast': stats['rms_contrast']
                    })
                    
            # Write CSV if enabled
            if self.enable_csv.get() and csv_data:
                csv_path = os.path.join(output_dir, 'face_stats.csv')
                with open(csv_path, 'w', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=['filename', 'mean_luminance', 'rms_contrast'])
                    writer.writeheader()
                    writer.writerows(csv_data)
                    
            # Processing complete
            self.root.after(0, self._processing_complete)
            
        except Exception as e:
            self.root.after(0, lambda: self._processing_error(str(e)))
            
    def _calculate_target_contrast(self, source_dir):
        """
        Calculate the mean RMS contrast across all images.
        
        Args:
            source_dir (str): Source directory path
            
        Returns:
            float: Mean RMS contrast value
        """
        contrasts = []
        
        for filename in self.image_files:
            filepath = os.path.join(source_dir, filename)
            try:
                # Apply resize if enabled, before calculating contrast
                img = Image.open(filepath).convert('RGBA')
                
                if self.enable_resize.get():
                    width = int(self.resize_width.get())
                    height = int(self.resize_height.get())
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
                    
                img = img.convert('LA')
                l_channel, a_channel = img.split()
                
                # Create mask from alpha channel
                mask = Image.eval(a_channel, lambda a: 255 if a > 0 else 0)
                stat = ImageStat.Stat(l_channel, mask=mask)
                
                if stat.count[0] > 0:
                    contrasts.append(stat.stddev[0])
                    
            except Exception:
                continue
                
        return sum(contrasts) / len(contrasts) if contrasts else 50.0
    
    def _calculate_target_luminance(self, source_dir):
        """
        Calculate the mean luminance across all images.
        
        Args:
            source_dir (str): Source directory path
            
        Returns:
            float: Mean luminance value
        """
        luminances = []
        
        for filename in self.image_files:
            filepath = os.path.join(source_dir, filename)
            try:
                # Apply resize if enabled, before calculating luminance
                img = Image.open(filepath).convert('RGBA')
                
                if self.enable_resize.get():
                    width = int(self.resize_width.get())
                    height = int(self.resize_height.get())
                    img = img.resize((width, height), Image.Resampling.LANCZOS)
                    
                img = img.convert('LA')
                l_channel, a_channel = img.split()
                
                # Create mask from alpha channel
                mask = Image.eval(a_channel, lambda a: 255 if a > 0 else 0)
                stat = ImageStat.Stat(l_channel, mask=mask)
                
                if stat.count[0] > 0:
                    luminances.append(stat.mean[0])
                    
            except Exception:
                continue
                
        return sum(luminances) / len(luminances) if luminances else 128.0
        
    def _show_progress_bar(self):
        """Show the progress bar."""
        self.progress.pack(fill=tk.X, side=tk.BOTTOM, before=self.status_label)
        self.progress['value'] = 0
        
    def _update_progress(self, value, status_text):
        """
        Update progress bar and status label.
        
        Args:
            value (float): Progress value (0-100)
            status_text (str): Status message
        """
        self.progress['value'] = value
        self.status_label.config(text=status_text)
        self.root.update_idletasks()
        
    def _processing_complete(self):
        """Called when processing completes successfully."""
        self.progress.pack_forget()
        self.status_label.config(text=f"Status: Processing complete! {len(self.image_files)} images processed.")
        
        # Re-enable buttons
        self.preview_button.config(state=tk.NORMAL)
        self.process_button.config(state=tk.NORMAL)
        
        messagebox.showinfo(
            "Success",
            f"Successfully processed {len(self.image_files)} images!\n\n"
            f"Output saved to:\n{self.output_dir.get()}"
        )
        
    def _processing_error(self, error_message):
        """
        Called when processing encounters an error.
        
        Args:
            error_message (str): Error description
        """
        self.progress.pack_forget()
        self.status_label.config(text="Status: Processing failed")
        
        # Re-enable buttons
        self.preview_button.config(state=tk.NORMAL)
        self.process_button.config(state=tk.NORMAL)
        
        messagebox.showerror("Processing Error", f"An error occurred during processing:\n\n{error_message}")


def main():
    """Main entry point for the application."""
    root = tk.Tk()
    app = FaceMaskProcessorGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
