from spectralmatch import *
import os

working_directory = "/mnt/d/KanoasWork/Mosaic/Mosaic_2020_TwoShadow"
input_folder = os.path.join(working_directory, "Input")
global_folder = os.path.join(working_directory, "GlobalMatch")
local_folder = os.path.join(working_directory, "LocalMatch")
aligned_folder = os.path.join(working_directory, "Aligned")
clipped_folder = os.path.join(working_directory, "Clipped")
stats_folder = os.path.join(working_directory, "Stats")

voronoi_center_seamline(
    input_images=aligned_folder,
    output_mask=os.path.join(working_directory, "ImageMasks.gpkg"),
    image_field_name="image",
    debug_logs=True,
    debug_vectors_path=os.path.join(working_directory, "DebugVectors.gpkg"),
)