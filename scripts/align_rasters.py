from pathlib import Path
import rasterio
import numpy as np
from rasterio.warp import reproject, Resampling

# Corrected land-use reference map
reference_file = Path(r"LU2000_lcm.rst")

# Folder containing socioeconomic variable rasters
input_folder = Path(r"selected_layers\selected_layers")

# Output folder
output_folder = input_folder / "Aligned"
output_folder.mkdir(exist_ok=True)

# Get reference grid
with rasterio.open(reference_file) as ref:
        width = ref.width
        height = ref.height
        transform = ref.transform
        crs = ref.crs

print("Reference raster:")
print(f"Width: {width}")
print(f"Height: {height}")
print(f"CRS: {crs}")
print(f"Transform: {transform}")

# Find all TIF and RST variable rasters
files = sorted(
    file for file in input_folder.rglob('*')
    if file.is_file()
    and file.suffix.lower() in [".tif", ".tiff", ".rst"]
)

for file in files:
        with rasterio.open(file) as src:

                output = np.full(
                        (height, width),
                        -9999,
                        dtype=np.float32
                )

                reproject(
                        source=rasterio.band(src, 1),
                        destination=output,
                        src_transform=src.transform,
                        src_crs=src.crs,
                        src_nodata=src.nodata,
                        dst_transform=transform,
                        dst_crs=crs,
                        dst_nodata=-9999,
                        resampling=Resampling.nearest
                )

                output_file = output_folder / (
                        file.stem + "_aligned.tif"
                )

                with rasterio.open(
                        output_file,
                        "w",
                        driver="GTiff",
                        height=height,
                        width=width,
                        count=1,
                        dtype="float32",
                        crs=crs,
                        transform=transform,
                        nodata=-9999
                ) as dst:
                        dst.write(output, 1)

                print(f"Aligned: {file.name}")
                print(f"Dimensions: {width} x {height}")
